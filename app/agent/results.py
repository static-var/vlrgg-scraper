"""Resolve result selections to scores, dates and cards from the same evidence."""

from datetime import date, datetime
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import ModelRetry

from app import i18n
from app.agent.evidence import Evidence
from app.constants import MATCH_TIMEZONE, MatchStatus
from app.schemas.ask_cards import Card, HeadToHead, Match


class SeriesResult(BaseModel):
    """One completed series or its named map scores. The server supplies team names and scores."""

    model_config = ConfigDict(extra="forbid")
    kind: Literal["series_result", "map_scores"]
    ref: str


class SeriesList(BaseModel):
    """A list of completed match results in display order."""

    model_config = ConfigDict(extra="forbid")
    kind: Literal["multiple_series"]
    refs: list[str] = Field(min_length=2, max_length=6)


class HeadToHeadResult(BaseModel):
    """Aggregate series record, independent of how many recent matches are listed."""

    model_config = ConfigDict(extra="forbid")
    kind: Literal["head_to_head"]
    ref: str


class PistolRounds(BaseModel):
    """Both regulation pistol rounds of a map with recorded round winners."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    kind: Literal["pistol_rounds"]
    ref: str
    map: str = Field(min_length=1)


def _result_line(game: Match | HeadToHead, *, maps: bool) -> str:
    if isinstance(game, HeadToHead):
        left, right = game.left.name, game.right.name
        won, lost = game.won, game.lost
        if lost > won:
            left, right, won, lost = right, left, lost, won
        tally = f"{left} {won}–{lost} {right}"
        played = i18n.label("ask", "played").format(count=game.played)
        line = f"{i18n.label('ask', 'record')} · {game.scope} · {played} · {tally}"
        if game.played == 1 and game.matches and game.matches[0].event.name not in game.scope:
            line += f" · {game.matches[0].event.name}"
        if game.unscored:
            line += " · " + i18n.label("ask", "unscored").format(count=game.unscored)
        return line
    if maps:
        return "\n".join(
            f"{row.name} · {game.team1.name} {row.left}–{row.right} {game.team2.name}" for row in game.maps
        )
    first, second = game.team1, game.team2
    if first.score is not None and second.score is not None and second.score > first.score:
        first, second = second, first
    played_on = date.fromisoformat(game.date) if game.date else None
    if game.time:
        played_on = datetime.fromisoformat(game.time).astimezone(ZoneInfo(MATCH_TIMEZONE)).date()
    day = i18n.label("ask", "day").format(date=played_on) if played_on else None
    context = " · ".join(filter(None, (game.event.name, game.series, day)))
    return f"{first.name} {first.score}–{second.score} {second.name} · {context}"


def _aligned_scores(header: Match, target: Match) -> tuple[int, int] | None:
    """Return a compatible completed series score in the target's team order."""
    for left, right in ((header.team1, header.team2), (header.team2, header.team1)):
        if left.score is None or right.score is None:
            return None
        if all(
            (b.score is None or a.score == b.score)
            and (a.id == b.id if a.id and b.id else a.name.casefold() == b.name.casefold())
            for a, b in ((left, target.team1), (right, target.team2))
        ):
            return left.score, right.score
    return None


def _scored_match(ref: str, evidence: Evidence, *, maps: bool = False) -> Match | None:
    """Resolve the series header and map scores separately, regardless of the selected handle."""
    selected = evidence.cards.get(ref)
    if not isinstance(selected, Match) or selected.status != MatchStatus.COMPLETED:
        return None
    matches = {
        handle: card
        for handle, card in evidence.cards.items()
        if isinstance(card, Match) and card.id == selected.id and card.status == MatchStatus.COMPLETED
    }
    header = max(
        (card for card in matches.values() if _aligned_scores(card, selected) is not None),
        key=lambda card: bool(card.time or card.date),
        default=None,
    )
    if header is None:
        return None

    best = None
    quality = (False, 0)
    for handle, candidate in matches.items():
        complete = len(candidate.maps)
        # When both tools ran, prefer the rows with explicit team labels.
        rank = (handle in evidence.named_maps, complete)
        if not complete or rank <= quality:
            continue
        scores = _aligned_scores(header, candidate)
        if scores is None:
            continue
        best, quality = (candidate, scores), rank
    if best is None:
        return header

    page, (left, right) = best
    wins = [0, 0]
    for row in page.maps:
        if row.left != row.right:
            wins[0 if row.left > row.right else 1] += 1
    # Never join a series total to map results that disprove it.
    if wins[0] > left or wins[1] > right:
        if not maps:
            return header.model_copy(update={"maps": []})
        left = right = None
    if not page.time and not page.date:
        page = page.model_copy(update={"date": header.date, "time": header.time})
    return page.model_copy(
        update={
            "team1": page.team1.model_copy(update={"score": left}),
            "team2": page.team2.model_copy(update={"score": right}),
        }
    )


def requires_result(card: Card) -> bool:
    """Check if a card needs a server-written result line.

    :param card: Selected card.
    :return: Whether the card reports a completed match or a series record.
    """
    if isinstance(card, HeadToHead):
        return card.probability is None or bool(card.matches)
    return (
        isinstance(card, Match)
        and card.status == MatchStatus.COMPLETED
        and ((card.team1.score is not None and card.team2.score is not None) or bool(card.maps))
    )


def resolve_result(
    answer: SeriesResult | SeriesList | HeadToHeadResult | PistolRounds, evidence: Evidence
) -> tuple[str, dict[str, Match | HeadToHead]]:
    """Derive text and selected records together.

    :param answer: Request-local references chosen by the model.
    :param evidence: Records from this request.
    :return: A result summary and the cards that support it.
    :raises ModelRetry: When a reference cannot support the requested result.
    """
    results: dict[str, Match | HeadToHead] = {}
    maps = isinstance(answer, SeriesResult) and answer.kind == "map_scores"
    if isinstance(answer, PistolRounds):
        result = evidence.pistols.get((answer.ref, answer.map.casefold()))
        if not result:
            raise ModelRetry("Use match_details with rounds=true and select a map with both pistol rounds.")
        name, tally = result
        return f"{name} · {i18n.label('ask', 'pistols')} · {tally}", results
    if isinstance(answer, HeadToHeadResult):
        history = evidence.cards.get(answer.ref)
        if not isinstance(history, HeadToHead) or history.probability is not None:
            raise ModelRetry("Choose a head_to_head record from team_record.")
        results[answer.ref] = history
    elif isinstance(answer, SeriesResult) and maps:
        match = evidence.cards.get(answer.ref)
        if not isinstance(match, Match) or match.status != MatchStatus.COMPLETED or not match.maps:
            raise ModelRetry("Choose a completed match marked with maps from match_details or match_players.")
        results[answer.ref] = _scored_match(answer.ref, evidence, maps=True) or match
    else:
        refs = [answer.ref] if isinstance(answer, SeriesResult) else answer.refs
        for ref in refs:
            game = _scored_match(ref, evidence)
            if game is None or any(isinstance(prior, Match) and prior.id == game.id for prior in results.values()):
                raise ModelRetry("Choose distinct completed matches with both scores from available_cards.")
            results[ref] = game
    text = "\n".join(_result_line(game, maps=maps) for game in results.values())
    if summary := evidence.recent.get(frozenset(results)):
        text = f"{summary}\n{text}"
    return text, results
