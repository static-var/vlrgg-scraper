"""Compile a small, validated presentation plan into native A2UI catalog messages."""

import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from pydantic_ai import ModelRetry, RunContext

from app import i18n
from app.agent.guards import REJECTED_ANSWER, answer_problem
from app.agent.results import HeadToHeadResult, PistolRounds, SeriesList, SeriesResult, requires_result, resolve_result
from app.agent.stat_cards import comparison
from app.agent.toolset import AskDeps
from app.constants import MatchStatus
from app.schemas.agent import (
    AskResponse,
    CardComponent,
    Component,
    CreateSurface,
    FollowUp,
    GroupComponent,
    Layout,
    Prose,
    UpdateComponents,
)
from app.schemas.ask_cards import Card, Event, HeadToHead, Match, Player, Team


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["card"]
    ref: str


class Duo(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["pair", "compare"]
    left: str
    right: str


class Explanation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["prose"]


class Suggestion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["roster", "schedule", "results", "stats"]
    ref: str

    def question(self, cards: dict[str, Card]) -> str | None:
        """Build a neutral follow-up without copying model prose or internal handles.

        :param cards: Evidence from this question.
        :return: Localized question for a compatible card, otherwise None.
        """
        match self.kind, cards.get(self.ref):
            case (("roster" | "schedule" | "results"), Team(team=team)):
                name = team.name
            case "schedule", Event(event=event):
                name = event.name
            case "stats", Player(player=player):
                name = player.name
            case "stats", Match() as game:
                name = f"{game.team1.name} vs {game.team2.name} ({game.event.name}, #{game.id})"
            case _:
                return None
        return i18n.label("ask", f"follow_{self.kind}").format(name=name)


class Draft(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    answer: Annotated[str, Field(min_length=1)] | SeriesResult | SeriesList | HeadToHeadResult | PistolRounds
    answer_contains_spoilers: bool
    kind: Literal["structured", "generative", "text"]
    items: list[Selection | Duo | Explanation] = Field(default_factory=list, max_length=7)
    follow_ups: list[Suggestion] = Field(default_factory=list, max_length=2)

    @field_validator("answer", mode="before")
    @classmethod
    def _decode_result(cls, value: object) -> object:
        if isinstance(value, str) and value.lstrip().startswith("{"):
            return json.loads(value)
        return value

    @field_validator("items", mode="before")
    @classmethod
    def _limit_items(cls, value: object) -> object:
        return value[:7] if isinstance(value, list) else value

    @field_validator("follow_ups", mode="before")
    @classmethod
    def _limit_questions(cls, value: object) -> object:
        return [row for row in value if isinstance(row, (dict, Suggestion))][:2] if isinstance(value, list) else []


def _identity(card: Card) -> tuple:
    match card:
        case Match():
            return card.type, card.id
        case Player():
            return card.type, card.player.id
        case Team():
            return card.type, card.team.id
        case Event():
            return card.type, card.event.id
        case _:
            return card.type, card.model_dump_json()


def _resolve(item: Selection | Duo, evidence: dict[str, Card]) -> list[Card]:
    if isinstance(item, Selection):
        return [evidence[item.ref]] if item.ref in evidence else []
    left, right = evidence.get(item.left), evidence.get(item.right)
    if not left or not right or _identity(left) == _identity(right):
        return []
    if item.kind == "pair":
        return [left, right] if isinstance(left, (Team, Player)) and type(left) is type(right) else []
    compared = comparison(left, right)
    return [compared] if compared else []


def plain_answer(ctx: RunContext[AskDeps], text: str) -> AskResponse:
    """Apply the same checks when the provider ends with prose instead of a tool call."""
    try:
        draft = Draft(answer=text, answer_contains_spoilers=False, kind="text")
    except ValidationError as exc:
        if ctx.retry < ctx.max_retries:
            raise ModelRetry("Use present with a valid answer or reply in plain text.") from exc
        return AskResponse(answer=i18n.label("ask", "unverified_result"))
    return present(ctx, draft)


def present(ctx: RunContext[AskDeps], draft: Draft) -> AskResponse:
    """Return the final answer. Use only available_cards handles from this run."""
    retry = ctx.retry < ctx.max_retries
    evidence = ctx.deps.evidence.cards
    items = draft.items
    kind = draft.kind
    results: dict[str, Match | HeadToHead] = {}
    if isinstance(draft.answer, str):
        answer = draft.answer
    else:
        try:
            answer, results = resolve_result(draft.answer, ctx.deps.evidence)
        except ModelRetry:
            if retry:
                raise
            return AskResponse(answer=i18n.label("ask", "unverified_result"))
        if results:
            items = [*(Selection(kind="card", ref=ref) for ref in results), *items]
            if kind == "text":
                kind = "structured"
    if problem := answer_problem(answer):
        if retry:
            raise ModelRetry(problem)
        return AskResponse(answer=REJECTED_ANSWER)

    data: dict[str, Card] = {}
    components: list[Component] = []
    children: list[str] = []
    completed = {
        card.id for card in evidence.values() if isinstance(card, Match) and card.status == MatchStatus.COMPLETED
    }
    seen = set()
    for item in items if kind != "text" else []:
        if isinstance(item, Explanation):
            if kind == "generative" and "prose" not in children:
                children.append("prose")
            continue
        if isinstance(item, Selection) and item.ref in results:
            chosen = [results[item.ref]]
        else:
            chosen = _resolve(item, evidence)
            if any(
                isinstance(card, Match) and card.id in completed and card.status != MatchStatus.COMPLETED
                for card in chosen
            ):
                continue
            if any(requires_result(card) for card in chosen):
                if isinstance(draft.answer, str) and retry:
                    raise ModelRetry(
                        "Use series_result for one match, map_scores for its maps, multiple_series for several "
                        "matches or head_to_head for a record. "
                        "For other answers omit these cards and choose relevant statistics instead."
                    )
                continue
        if not chosen or (len(chosen) == 2 and kind != "generative"):
            if retry:
                raise ModelRetry(
                    "Use available_cards handles only. Pair two players or teams in generative mode. "
                    "Compare two individual player_stats in the same scope or two ranked teams."
                )
            continue
        keys = [_identity(card) for card in chosen]
        if seen.intersection(keys) or len(data) + len(chosen) > 6:
            continue
        seen.update(keys)
        for card in chosen:
            if isinstance(card, HeadToHead):
                seen.update(_identity(game) for game in card.matches)
        ids = []
        for card in chosen:
            ref = f"r{len(data) + 1}"
            data[ref] = card
            name = "MatchPreview" if isinstance(card, Match) else type(card).__name__
            component = CardComponent.model_validate({"id": f"card{len(data)}", "component": name, "ref": ref})
            components.append(component)
            ids.append(component.id)
        if len(ids) > 1:
            pair = GroupComponent(id=f"pair{len(data)}", component="Pair", children=ids)
            components.append(pair)
            children.append(pair.id)
        else:
            children.extend(ids)

    spoiler = draft.answer_contains_spoilers or bool(results) or ctx.deps.evidence.contains_spoilers
    components.append(Prose())
    if "prose" not in children:
        children.append("prose")
    for question in dict.fromkeys(item.question(evidence) for item in draft.follow_ups):
        if question and len(question) <= 250 and not answer_problem(question):
            follow = FollowUp(id=f"follow{len(children)}", question=question)
            components.append(follow)
            children.append(follow.id)
    if not data and len(children) == 1:
        return AskResponse(answer=answer, answer_contains_spoilers=spoiler)
    components.append(GroupComponent(id="root", component="Answer", children=children))
    return AskResponse(
        answer=answer,
        kind="structured" if kind == "text" else kind,
        answer_contains_spoilers=spoiler,
        data=data,
        messages=[CreateSurface(), UpdateComponents(updateComponents=Layout(components=components))],
    )
