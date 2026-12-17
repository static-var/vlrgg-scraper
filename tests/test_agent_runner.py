import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from pydantic_ai import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from app import constants
from app.agent.guards import REJECTED_ANSWER
from app.agent.runner import run_ask
from app.exceptions import ScrapingError
from tests.eval import harness
from tests.eval.cases import CASES
from tests.eval.world import eval_world


def _tool_returns(messages: list[ModelMessage]) -> list[ToolReturnPart]:
    return [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]


def _scripted(
    calls: list[ToolCallPart], answers: list[str | dict], seen: list[list[ModelMessage]], **plan
) -> FunctionModel:
    """Build a model that issues the tool calls on its first turn and then gives the answers in order."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(messages)
        if len(seen) == 1 and calls:
            return ModelResponse(parts=list(calls))
        answer = answers[min(len(seen) - (2 if calls else 1), len(answers) - 1)]
        return ModelResponse(
            parts=[
                ToolCallPart(
                    info.output_tools[0].name,
                    {
                        "answer": answer,
                        "kind": "text",
                        "answer_contains_spoilers": False,
                        **plan,
                    },
                )
            ]
        )

    return FunctionModel(respond)


@pytest.mark.asyncio
async def test_run_ask_uses_a_tool_then_returns_an_answer(monkeypatch):
    monkeypatch.setattr("app.agent.runner.settings.LLM_DEBUG", True)
    seen: list[list[ModelMessage]] = []
    model = _scripted(
        [ToolCallPart("search", {"category": "teams", "term": "100T"})],
        ["See r1.", "100T have no match scheduled."],
        seen,
        kind="structured",
        items=[{"kind": "card", "ref": "r1"}],
        follow_ups=[{"kind": "roster", "ref": "r1"}, {"kind": "results", "ref": "r99"}],
    )
    found = SimpleNamespace(model_dump=lambda mode=None: {"id": "120", "name": "100 Thieves", "category": "teams"})

    with patch("app.services.search.get_data", new=AsyncMock(return_value=[found])):
        result = await run_ask("when does 100T play next", None, model)

    assert result.answer == "100T have no match scheduled."
    body = result.model_dump(mode="json")
    assert body["kind"] == "structured"
    assert body["data"]["r1"]["team"]["id"] == "120"
    assert body["messages"][0]["createSurface"]["catalogId"] == "urn:dev.staticvar.vlr:ask"
    components = body["messages"][1]["updateComponents"]["components"]
    # Follow-ups use the real team name. Unknown selections must not leak internal references.
    (question,) = [node["question"] for node in components if node["component"] == "FollowUp"]
    assert "100 Thieves" in question and "r1" not in question
    assert result.tools_used == [{"tool": "search", "args": {"category": "teams", "term": "100T"}}]
    assert "100 Thieves" in _tool_returns(seen[-1])[0].model_response_str()


@pytest.mark.asyncio
async def test_live_schedule_card_shows_verified_map_scores_in_listing_order(monkeypatch):
    monkeypatch.setattr("app.agent.runner.settings.ENABLE_CACHE", True)
    monkeypatch.setattr("app.agent.runner.settings.ENABLE_LIVE_PUSH", True)
    red = {"name": "Red", "id": "1", "img": "https://example.org/red"}
    blue = {"name": "Blue", "id": "2", "img": "https://example.org/blue"}
    listing = {
        "id": "42",
        "team1": blue,
        "team2": red,
        "status": "live",
        "time": "2026-03-01T12:00:00Z",
        "event": "Champions",
        "series": "Final",
    }
    details = {
        "teams": [red, blue],
        "event": {"id": "3", "series": "Champions", "stage": "Final", "img": "https://example.org/event"},
        "bans": [],
        "videos": {"streams": [], "vods": []},
        "map_count": 1,
        "data": [{"number": 1, "map": "Bind", "teams": [], "members": [], "rounds": []}],
        "previous_encounters": [],
    }
    score = {
        "status": "ok",
        "observed_at": 1,
        "map_number": 1,
        "teams": [{"name": "Red", "code": "R", "score": 5}, {"name": "Blue", "code": "B", "score": 7}],
    }
    stored = {
        "matches": json.dumps([listing]),
        constants.PUSH_DETAILS_KEY: json.dumps({"42": details}),
        constants.VIDEO_SCORE_KEY: json.dumps(score),
    }
    redis = AsyncMock()
    redis.get.side_effect = stored.get
    redis.mget.return_value = [None]
    redis.exists.side_effect = lambda key: key == constants.VIDEO_ROUNDS_KEY.format("42", 1)
    model = _scripted(
        [ToolCallPart("get_schedule", {"status": "live"})],
        ["Blue lead on Bind."],
        [],
        kind="structured",
        items=[{"kind": "card", "ref": "r1"}],
    )
    result = await run_ask("What is the live score?", redis, model)
    card = result.model_dump(mode="json")["data"]["r1"]
    assert card["team1"]["name"] == "Blue"
    assert card["current_map"] == {"name": "Bind", "left": 7, "right": 5}


@pytest.mark.asyncio
async def test_run_ask_turns_a_tool_failure_into_an_answer(monkeypatch):
    monkeypatch.setattr("app.agent.runner.settings.LLM_DEBUG", False)
    seen: list[list[ModelMessage]] = []

    # Providers can finish in plain text when a lookup fails.
    def respond(messages, info):
        seen.append(messages)
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart("get_team", {"id": "624"})])
        return ModelResponse(parts=[TextPart("I couldn't fetch that team right now.")])

    model = FunctionModel(respond)

    with patch(
        "app.services.team.get_team_data",
        new=AsyncMock(side_effect=ScrapingError(url="https://vlr.gg/team/624", upstream_status=500)),
    ):
        result = await run_ask("team info", None, model)

    assert result.answer == "I couldn't fetch that team right now."
    shown = _tool_returns(seen[-1])[0].model_response_str()
    # The model sees that the lookup failed, never which upstream failed, so no source name reaches an answer.
    assert "error" in shown and "VLR" not in shown and "ScrapingError" not in shown


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("answers", "expected"),
    [
        (["Paper Rex won, per vlr.gg.", "Paper Rex won."], "Paper Rex won."),
        # Regression: a model that keeps naming its source must not get that answer through.
        (["Paper Rex won, per vlr.gg.", "VLR says Paper Rex won."], REJECTED_ANSWER),
    ],
)
async def test_run_ask_has_an_answer_naming_its_source_rewritten_once(answers, expected):
    result = await run_ask("who won", None, _scripted([], answers, []))

    assert result.answer == expected


@pytest.mark.asyncio
async def test_run_ask_stops_loading_live_pages_at_the_cap(monkeypatch):
    # Regression: one question must not fan out into unbounded page loads.
    monkeypatch.setattr("app.agent.runner.settings.LLM_MAX_LIVE_TOOL_CALLS", 1)
    seen: list[list[ModelMessage]] = []
    calls = [ToolCallPart("get_team", {"id": team_id}, tool_call_id=team_id) for team_id in ("624", "2")]
    team_data = AsyncMock(return_value=SimpleNamespace(model_dump=lambda **_: {"name": "Paper Rex"}))

    with patch("app.services.team.get_team_data", new=team_data):
        await run_ask("compare the rosters", None, _scripted(calls, ["Only one roster is available."], seen))

    assert team_data.await_count == 1
    assert sum("budget exhausted" in part.model_response_str() for part in _tool_returns(seen[-1])) == 1


@pytest.mark.asyncio
async def test_generates_comparison_from_same_match_and_drops_unverified_pick_at_step_limit(monkeypatch):
    monkeypatch.setattr("app.agent.runner.settings.LLM_MAX_STEPS", 2)

    def respond(messages, info):
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart("match_players", {"match_id": "799377"})])
        result = _tool_returns(messages)[0].content
        assert isinstance(result, dict)
        choices = result["available_cards"]

        def pick(label):
            return next(ref for ref, description in choices.items() if description.startswith(label))

        draft = {
            "kind": "generative",
            "answer": "marteen had more kills on Abyss.",
            "answer_contains_spoilers": False,
            "items": [
                {"kind": "pair", "left": pick("player marteen"), "right": pick("player DaviH")},
                {"kind": "prose"},
                {"kind": "compare", "left": pick("player_stats marteen"), "right": pick("player_stats DaviH")},
                {"kind": "card", "ref": pick("match 799377")},
                {"kind": "card", "ref": "r999"},
            ],
        }
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, draft)])

    async with eval_world() as world:
        result = await run_ask("Compare marteen and DaviH", world.cache, FunctionModel(respond))
    assert result.answer == "marteen had more kills on Abyss."
    assert result.kind == "generative" and result.answer_contains_spoilers
    left, right, comparison = result.data.values()
    assert left.type == right.type == "player"
    assert comparison.type == "comparison" and comparison.match_id == "799377"
    assert (comparison.left.id, comparison.right.id) == ("10307", "10885")
    abyss = next(group for group in comparison.groups if group.name == "Abyss")
    kills = next(metric for metric in abyss.metrics if metric.key == "kills")
    assert (kills.left, kills.right) == (28, 25)
    components = result.model_dump(mode="json")["messages"][1]["updateComponents"]["components"]
    nodes = {node["id"]: node for node in components}
    root = next(node for node in components if node["component"] == "Answer")
    assert [nodes[key]["component"] for key in root["children"]] == ["Pair", "Prose", "Comparison"]


@pytest.mark.asyncio
async def test_filtered_team_record_allows_an_aggregate_answer_and_protects_it():
    # The event name must match the 2026 edition, and a record is not a single series score.
    call = ToolCallPart("team_record", {"team_id": "2593", "event": "Red Bull Home Ground", "date_from": "2026-01-01"})
    answer = "FNATIC went 4–1 at Red Bull Home Ground 2026."
    async with eval_world() as world:
        seen = []
        result = await run_ask("How did FNATIC do?", world.cache, _scripted([call], [answer], seen))
    record = _tool_returns(seen[-1])[0].content
    assert isinstance(record, dict) and record["result"]["series"]["played"] == 5
    assert result.answer == answer and result.answer_contains_spoilers and not result.data


@pytest.mark.asyncio
async def test_record_answers_meet_the_pinned_facts_even_with_a_one_match_sample():
    # Score what the server actually returned, including when the trailing team was looked up first.
    async with eval_world() as world:
        cases = {case.id: case for case in CASES}
        for case_id in ("prx_vs_vit", "sen_vs_loud"):
            case = cases[case_id]
            args = {**case.evidence[0].args, "limit": 1}
            args["team_id"], args["opponent_id"] = args["opponent_id"], args["team_id"]
            answer = {"kind": "head_to_head", "ref": "r1"}
            model = _scripted([ToolCallPart("team_record", args)], [answer], [])
            result = await run_ask(case.query, world.cache, model)
            run = harness.AskRun(
                answer=result.answer, tools=["team_record"], cards=[card.type for card in result.data.values()]
            )
            failures = {name: why for name, why in harness.score(case, run).items() if why}
            assert not failures, (case.id, result.answer, failures)


@pytest.mark.asyncio
async def test_recent_form_uses_the_requested_matches_instead_of_the_all_time_record():
    async with eval_world() as world:
        cases = {case.id: case for case in CASES}
        for case_id in ("tl_last_five", "ambiguous_prx"):
            case = cases[case_id]
            lookup, record = case.evidence
            count = record.args["limit"]

            def respond(messages, info, record=record, lookup=lookup):
                returned = _tool_returns(messages)
                if not returned:
                    return ModelResponse(parts=[ToolCallPart(lookup.tool, lookup.args)])
                if len(returned) == 1:
                    return ModelResponse(parts=[ToolCallPart(record.tool, record.args)])
                payload = returned[-1].content
                assert isinstance(payload, dict)
                refs = list(payload["available_cards"])
                draft = {
                    "answer": {"kind": "multiple_series", "refs": refs},
                    "kind": "structured",
                    "answer_contains_spoilers": False,
                }
                return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, draft)])

            result = await run_ask(case.query, world.cache, FunctionModel(respond))
            run = harness.AskRun(
                answer=result.answer, tools=[lookup.tool, record.tool], cards=[c.type for c in result.data.values()]
            )
            assert not any(harness.score(case, run).values()), (case.id, result.answer)
            assert run.cards == ["match"] * count


@pytest.mark.asyncio
async def test_stored_map_scores_answer_the_grand_final_question_without_a_match_page():
    case = next(case for case in CASES if case.id == "gf_map_scores")
    model = _scripted([ToolCallPart("match_details", case.evidence[0].args)], [{"kind": "map_scores", "ref": "r1"}], [])
    async with eval_world() as world:
        result = await run_ask(case.query, world.cache, model)
        # The ledger has both map scores but no series total for this group match.
        archived = await run_ask(
            "What were the FULL SENSE vs Paper Rex map scores?",
            world.cache,
            _scripted(
                [ToolCallPart("match_details", {"match_id": "29752"})], [{"kind": "map_scores", "ref": "r1"}], []
            ),
        )
    assert archived.answer.splitlines() == ["Split · FULL SENSE 13–10 Paper Rex", "Ascent · FULL SENSE 10–13 Paper Rex"]
    (game,) = archived.data.values()
    assert game.type == "match" and game.team1.score is game.team2.score is None
    assert result.answer.splitlines() == [
        "Summit · LOUD 13–11 Team Vitality",
        "Lotus · LOUD 8–13 Team Vitality",
        "Sunset · LOUD 13–5 Team Vitality",
        "Haven · LOUD 13–10 Team Vitality",
    ]
    (card,) = result.data.values()
    assert card.type == "match"
    assert card.id == "754737" and len(card.maps) == 4 and result.answer_contains_spoilers


@pytest.mark.asyncio
async def test_series_result_cannot_expose_serialized_model_output():
    call = ToolCallPart("match_details", {"match_id": "754737"})
    answer = {"kind": "series_result", "ref": "r1"}
    async with eval_world() as world:
        result = await run_ask("Who won Champions?", world.cache, _scripted([call], [json.dumps(answer)], []))
    assert result.answer.startswith("LOUD 3–1 Team Vitality")
    assert result.answer_contains_spoilers
    (card,) = result.data.values()
    assert card.type == "match" and card.id == "754737"


@pytest.mark.asyncio
async def test_pistol_rounds_use_recorded_rounds_instead_of_the_map_score():
    call = ToolCallPart("match_details", {"match_id": "799377", "rounds": True})
    answer = {"kind": "pistol_rounds", "ref": "r1", "map": "abyss"}
    async with eval_world() as world:
        seen = []
        model = _scripted([call], [answer], seen, kind="structured", items=[{"kind": "card", "ref": "r1"}])
        result = await run_ask("Who won the pistols on Abyss?", world.cache, model)
    assert len(seen) == 2
    assert result.answer == "Abyss · Pistol rounds · FNATIC 1–1 LOUD · Round 1 — FNATIC · Round 13 — LOUD"
    assert result.answer_contains_spoilers
