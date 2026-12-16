"""The /ask agent: the configured model answers a question with the read-only tools in `toolset`."""

import logging
from functools import cache

from pydantic_ai import Agent, RunContext, TextOutput, ToolCallPart, ToolDefinition, ToolOutput, UsageLimits
from pydantic_ai.capabilities import Hooks
from pydantic_ai.exceptions import ModelAPIError, SkipToolExecution, UnexpectedModelBehavior, UsageLimitExceeded
from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel, OpenAIResponsesModelSettings
from pydantic_ai.providers.openai import OpenAIProvider

from app.agent.evidence import enrich_teams
from app.agent.presentation import plain_answer, present
from app.agent.prompt import build_prompt
from app.agent.tools import LIVE_TOOLS
from app.agent.toolset import REDIS_TOOLS, AskDeps, toolset
from app.constants import LLMApiFormat
from app.core.config import settings
from app.exceptions import ServiceUnavailableError
from app.schemas import AskResponse
from app.services.team_rankings import ranking_date

logger = logging.getLogger(__name__)

TOTAL_BUDGET_ERROR = "tool-call budget exhausted; answer with the data you have"
LIVE_BUDGET_ERROR = "live lookup budget exhausted; answer with the data you have"
STEP_LIMIT_ANSWER = "I couldn't complete that within the step limit."
NO_ANSWER = "I wasn't able to produce an answer for that."

hooks = Hooks[AskDeps]()
agent = Agent[AskDeps, AskResponse](
    deps_type=AskDeps,
    output_type=[ToolOutput(present, name=present.__name__), TextOutput(plain_answer)],
    toolsets=[toolset],
    capabilities=[hooks],
    # One rewrite for content or reference errors, with a separate tool-argument budget.
    retries={"output": 1, "tools": 2},
)


@agent.instructions
def _instructions() -> str:
    return build_prompt(ranking_date())


@hooks.on.prepare_tools
async def _offer_tools(ctx: RunContext[AskDeps], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
    # offer tools only while steps and the total tool-call budget both remain; else force an answer
    if ctx.run_step >= settings.LLM_MAX_STEPS or ctx.deps.tool_calls >= settings.LLM_MAX_TOOL_CALLS:
        return []
    live_left = ctx.deps.live_calls < settings.LLM_MAX_LIVE_TOOL_CALLS
    return [
        tool
        for tool in tool_defs
        if (ctx.deps.redis is not None or tool.name not in REDIS_TOOLS) and (live_left or tool.name not in LIVE_TOOLS)
    ]


@hooks.on.tool_execute
async def _run_tool(ctx: RunContext[AskDeps], *, call: ToolCallPart, tool_def: ToolDefinition, args, handler):
    deps = ctx.deps
    if deps.tool_calls >= settings.LLM_MAX_TOOL_CALLS:
        raise SkipToolExecution({"error": TOTAL_BUDGET_ERROR})
    if call.tool_name in LIVE_TOOLS:
        if deps.live_calls >= settings.LLM_MAX_LIVE_TOOL_CALLS:
            raise SkipToolExecution({"error": LIVE_BUDGET_ERROR})
        deps.live_calls += 1
    deps.tool_calls += 1
    try:
        result = await handler(args)
        return deps.evidence.capture(call.tool_name, args, result)
    except TypeError, ValueError:  # arguments the tool rejects, or a page or cache entry it cannot read
        logger.warning("ask tool %s rejected its arguments or data", call.tool_name, exc_info=True)
        return {"error": "invalid arguments, or this data could not be read"}
    except Exception:  # fed back to the model, not a 500; no detail, so no source name reaches the answer
        logger.warning("ask tool %s failed", call.tool_name, exc_info=True)
        return {"error": "lookup failed; this data is unavailable right now"}


@cache
def _configured_model() -> Model:
    """Build the model for the configured LLM proxy, once per process.

    :return: Model speaking the configured wire format.
    """
    provider = OpenAIProvider(api_key=settings.LLM_API_KEY, base_url=settings.LLM_BASE_URL)
    if settings.LLM_API_FORMAT == LLMApiFormat.CHAT:
        return OpenAIChatModel(settings.LLM_MODEL, provider=provider)
    return OpenAIResponsesModel(settings.LLM_MODEL, provider=provider)


async def run_ask(query: str, redis_client, model: Model | None = None) -> AskResponse:
    """Answer one question with the agent.

    :param query: The user's question.
    :param redis_client: Request Redis client, or None to run without the Redis-backed tools.
    :param model: Model to run instead of the configured one.
    :return: The answer, with the tool calls made when LLM_DEBUG is on.
    :raises ServiceUnavailableError: When the model provider fails or rejects the request.
    """
    model_settings = OpenAIResponsesModelSettings()
    # Chat Completions rejects function tools alongside reasoning effort on newer OpenAI models.
    if settings.LLM_REASONING_EFFORT and settings.LLM_API_FORMAT == LLMApiFormat.RESPONSES:
        model_settings["openai_reasoning_effort"] = settings.LLM_REASONING_EFFORT
    trace: list[dict] = []
    try:
        result = await agent.run(
            query,
            model=model or _configured_model(),
            deps=AskDeps(redis=redis_client),
            model_settings=model_settings,
            # the hooks force an answer inside the step limit; this only backstops them, plus one rewrite
            usage_limits=UsageLimits(request_limit=settings.LLM_MAX_STEPS + 1),
        )
        response = result.output
        await enrich_teams(response.data, redis_client)
        trace = [
            {"tool": part.tool_name, "args": part.args_as_dict()}
            for message in result.all_messages()
            for part in message.parts
            if isinstance(part, ToolCallPart) and part.tool_name != present.__name__
        ]
    except UsageLimitExceeded:
        response = AskResponse(answer=STEP_LIMIT_ANSWER)
    except ModelAPIError as error:
        # The provider is down, rate-limited, or rejected the request: a 503, not a 500.
        logger.warning("ask model call failed: %s", type(error).__name__)
        raise ServiceUnavailableError("Answers are unavailable right now; try again later") from error
    except UnexpectedModelBehavior:
        logger.warning("ask model gave no usable answer", exc_info=True)
        response = AskResponse(answer=NO_ANSWER)
    if settings.LLM_DEBUG:
        response.tools_used = trace
        response.model = settings.LLM_MODEL
    return response
