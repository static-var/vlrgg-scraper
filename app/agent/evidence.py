"""Collect renderable results at the boundary between each tool and the model."""

import logging
from asyncio import timeout
from dataclasses import dataclass, field
from typing import Any

from pydantic_core import to_jsonable_python
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app import i18n
from app.agent.match_cards import match_cards
from app.agent.profile_cards import profile_cards
from app.agent.stat_cards import stat_cards
from app.constants import LIVE_STATUSES, AskTool, MatchStatus
from app.core.config import settings
from app.schemas import MatchWithDetails
from app.schemas.ask_cards import (
    Card,
    Event,
    HeadToHead,
    Match,
    Player,
    PlayerStats,
    Ref,
    Roster,
    Standings,
    Team,
)

logger = logging.getLogger(__name__)


def _label(card: Card) -> str:
    match card:
        case Match():
            return f"{card.id} {card.team1.name} vs {card.team2.name}" + (" with maps" if card.maps else "")
        case Player():
            return f"{card.player.name} {card.player.id}"
        case Team():
            return f"{card.team.name} {card.team.id}" + (" ranked record" if card.wins is not None else "")
        case Event():
            return f"{card.event.name} {card.event.id}"
        case Roster():
            return f"{card.team.name} {card.match_id or 'current'}"
        case HeadToHead():
            return f"{card.left.name} vs {card.right.name} {card.scope}"
        case Standings() if card.event:
            return f"{card.event.name} {card.scope}"
        case PlayerStats():
            label = f"{card.player.name} {card.scope}" if card.player else card.scope
            return f"{label} (match {card.match_id})" if card.match_id else label
        case _:
            return card.scope


def _exposes_results(tool: str, records: Any) -> bool:
    """Protect facts available to the model, including those without a usable card."""
    match tool:
        case (
            AskTool.GET_NEWS
            | AskTool.GET_MATCHES
            | AskTool.GET_RANKINGS
            | AskTool.GET_STANDINGS
            | AskTool.MATCH_DETAILS
            | AskTool.PREDICT_MATCH
        ):
            return True
        case AskTool.TEAM_RECORD:
            return bool(records.get("series", {}).get("played") or records.get("matches"))
        case AskTool.EVENT_MATCHES:
            return bool(records.get("matches"))
        case AskTool.GET_PLAYER:
            return bool(records.get("matches") or records.get("agents") or "total_winnings" in records)
        case AskTool.GET_TEAM:
            rows = records.get("upcoming", [])
            return any(
                str(row.get("eta")).strip().casefold() == MatchStatus.LIVE for row in rows if isinstance(row, dict)
            )
        case AskTool.GET_EVENT:
            return (
                bool(records.get("standings"))
                or any(
                    row.get("team") or row.get("team_id")
                    for row in records.get("placements", [])
                    if isinstance(row, dict)
                )
                or any(
                    row.get("status") in LIVE_STATUSES
                    for row in records.get("unplayed_matches", [])
                    if isinstance(row, dict)
                )
            )
        case AskTool.GET_SCHEDULE:
            return any(
                row.get("status") in LIVE_STATUSES for row in records.get("matches", []) if isinstance(row, dict)
            )
        case AskTool.MATCH_PLAYERS:
            return True
        case _:
            return False


def _pistol_tallies(match: Match, games: list[dict]) -> dict[str, str]:
    """Count only the opening round of each regulation half, by recorded team name."""
    left, right = match.team1.name, match.team2.name
    tallies = {}
    for game in games:
        if not isinstance(game, dict) or not isinstance(game.get("map"), str):
            continue
        winners = {
            row["number"]: row.get("winner")
            for row in game.get("rounds") or []
            if isinstance(row, dict) and row.get("number") in (1, 13)
        }
        if len(winners) == 2 and left != right and all(name in (left, right) for name in winners.values()):
            wins = sum(name == left for name in winners.values())
            order = i18n.label("ask", "pistol_winners").format(first=winners[1], second=winners[13])
            tallies[game["map"]] = f"{left} {wins}–{2 - wins} {right} · {order}"
    return tallies


@dataclass
class Evidence:
    cards: dict[str, Card] = field(default_factory=dict)
    named_maps: set[str] = field(default_factory=set)
    pistols: dict[tuple[str, str], tuple[str, str]] = field(default_factory=dict)
    recent: dict[frozenset[str], str] = field(default_factory=dict)
    contains_spoilers: bool = False

    def capture(self, tool: str, args: dict, result: Any) -> Any:
        """Expose request-local handles alongside the original facts.

        :param tool: Tool that returned the data.
        :param args: Validated arguments of this call.
        :param result: Tool output before adding references.
        :return: Original result, with selectable records when available.
        """
        if not result or isinstance(result, dict) and ("error" in result or result.get("found") is False):
            return result
        records = to_jsonable_python(result)
        self.contains_spoilers |= _exposes_results(tool, records)
        choices = {}
        for build in (match_cards, profile_cards, stat_cards):
            try:
                for card in build(tool, args, records):
                    handle = f"r{len(self.cards) + 1}"
                    self.cards[handle] = card
                    if isinstance(card, Match) and tool == AskTool.MATCH_PLAYERS and card.maps:
                        self.named_maps.add(handle)
                    if isinstance(card, Match) and tool == AskTool.MATCH_DETAILS:
                        games = records.get("rounds_by_map") or []
                        for name, tally in _pistol_tallies(card, games).items():
                            self.pistols[handle, name.strip().casefold()] = (name.strip(), tally)
                    self.contains_spoilers |= card.spoiler
                    choices[handle] = f"{card.type} {_label(card)}"
            except ValueError, TypeError, KeyError, AttributeError, IndexError:
                logger.warning("Cannot build %s evidence for %s", build.__name__, tool, exc_info=True)
        if tool == AskTool.TEAM_RECORD and not records.get("opponent"):
            self._team_records(records, choices)
        if not choices:
            return result
        return {"result": records, "available_cards": choices}

    def _team_records(self, records: dict, choices: dict[str, str]) -> None:
        team = (records.get("team") or {}).get("name")
        if not team:
            return
        listed = records.get("listed_series")
        if not listed or listed["played"] < 2 or listed["unscored"]:
            return
        won, lost = listed["won"], listed["lost"]
        refs = frozenset(ref for ref in choices if isinstance(self.cards[ref], Match))
        if len(refs) == listed["played"]:
            played = i18n.label("ask", "played").format(count=len(refs))
            self.recent[refs] = f"{team} · {played} · {i18n.label('ask', 'record')} {won}–{lost}"


async def _cached_sides(cards: dict[str, Card], redis: Redis) -> None:
    games = [
        game
        for game in cards.values()
        if isinstance(game, Match) and any(not team.img or not team.id for team in (game.team1, game.team2))
    ]
    if not games:
        return
    entries = await redis.mget([f"match:{game.id}" for game in games])
    for game, raw in zip(games, entries):
        if not raw:
            continue
        try:
            details = MatchWithDetails.model_validate_json(raw)
            for side in (game.team1, game.team2):
                candidates = [
                    team
                    for team in details.teams
                    if (side.id == team.id if side.id else side.name.casefold() == team.name.casefold())
                ]
                if len(candidates) == 1:
                    entity = candidates[0]
                    identity = Ref(id=entity.id, name=entity.name, img=entity.img, tag=entity.tag)
                    side.id, side.img, side.tag = identity.id, side.img or identity.img, side.tag or identity.tag
        except ValueError:
            continue


async def enrich_teams(cards: dict[str, Card], redis: Redis | None) -> None:
    """Fill missing team identities and badges without live lookups.

    :param cards: Selected cards to update.
    :param redis: Request cache, when available.
    :return: None.
    """
    if settings.ENABLE_CACHE and redis is not None:
        try:
            async with timeout(0.25):
                await _cached_sides(cards, redis)
        except RedisError, TimeoutError:
            logger.warning("Ask match metadata unavailable", exc_info=True)
