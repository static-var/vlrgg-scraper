"""Build profile and table cards from the records already returned to the Ask agent."""

from collections import defaultdict
from typing import Any

from pydantic import ValidationError

from app import i18n
from app.constants import ASK_TABLE_LIMIT, AskTool, Region, SearchCategory
from app.schemas.ask_cards import Card, Event, Player, Rankings, Ref, Roster, StandingRow, Standings, Team
from app.utils import card_rows


def _ref(row: dict, fallback_id: str | None = None) -> Ref:
    identity = row.get("id") or fallback_id
    return Ref(
        id=str(identity) if identity else None,
        name=row.get("alias") or row.get("name") or row.get("title") or row.get("tag") or "",
        img=row.get("img") or row.get("logo"),
        tag=row.get("tag") or row.get("role") or None,
    )


def _region(value: str | None) -> str | None:
    if not value:
        return None
    if value in Region:
        value = "EMEA" if value == Region.EMEA else value.title()
    return i18n.label("region", value)


def _roster_player(row: dict) -> Ref | None:
    if (row.get("role") or "").strip().casefold().endswith(("coach", "analyst", "manager")):
        return None
    return _ref(row)


def _event(row: dict) -> Event:
    return Event(
        event=_ref(row),
        subtitle=row.get("subtitle"),
        dates=row.get("dates"),
        location=row.get("location"),
        prize=row.get("prize"),
        status=row.get("status"),
    )


def _candidates(tool: str, result: list[dict]) -> list[Card]:
    def candidate(row: dict) -> Card | None:
        match tool, row.get("category"):
            case (AskTool.FIND_TEAM, _) | (AskTool.SEARCH, SearchCategory.TEAM):
                return Team(team=_ref(row), region=_region(row.get("region")))
            case AskTool.SEARCH, SearchCategory.PLAYER:
                return Player(player=_ref(row))
            case (AskTool.GET_EVENTS, _) | (AskTool.SEARCH, SearchCategory.EVENT):
                return _event(row)
        return None

    return list(card_rows(result, candidate))


def _group_standings(event: Ref, standings: list[dict]) -> list[Standings]:
    groups: dict[str, list[StandingRow]] = defaultdict(list)
    for row in standings:
        if not isinstance(row, dict):
            continue
        try:
            team = StandingRow(
                team=Ref(id=row.get("team_id"), name=row["team"], img=row.get("logo")),
                wins=row["wins"],
                losses=row["losses"],
                map_diff=row["map_difference"],
            )
        except KeyError, ValidationError:
            continue
        group = row.get("group")
        name = group.strip() if isinstance(group, str) else None
        groups[name or event.name].append(team)
    return [Standings(scope=group, event=event, rows=rows[:ASK_TABLE_LIMIT]) for group, rows in groups.items()]


def _circuit_standings(result: dict) -> list[Card]:
    def entry(row: dict) -> StandingRow:
        return StandingRow(team=_ref(row), rank=row["rank"], points=row["points"])

    def table(circuit: dict) -> Standings:
        return Standings(
            scope=f"{result['year']} · {circuit.get('region_label') or circuit['region']}",
            rows=list(card_rows(circuit["teams"], entry))[:ASK_TABLE_LIMIT],
        )

    return [*card_rows(result["circuits"], table)]


def _rankings(region: str | None, result: list[dict] | dict) -> list[Card]:
    if isinstance(result, dict):
        return [
            Team(
                team=_ref(result["team"]),
                region=_region(result.get("region")),
                world_rank=result.get("rank"),
                region_rank=result.get("region_rank"),
                wins=result["matches"]["wins"],
                losses=result["matches"]["losses"],
            )
        ]

    def entry(item: dict) -> StandingRow:
        return StandingRow(
            team=Ref(id=item.get("team_id"), name=item["team"], img=item.get("img"), tag=item.get("tag")),
            rank=item["rank"],
            rating=item["rating"],
            wins=item["series_won"],
            losses=item["series_lost"],
        )

    rows = list(card_rows(result, entry))[:ASK_TABLE_LIMIT]
    return [Rankings(scope=_region(region) or i18n.label("ask", "world"), rows=rows)] if rows else []


def profile_cards(tool: str, args: dict, result: Any) -> list[Card]:
    """Return eligible cards in tool order, preserving each table's original scope.

    :param tool: Name of the successful tool call.
    :param args: Validated call arguments.
    :param result: JSON form of the tool result.
    :return: Candidate cards for the agent to select.
    """
    if not result or isinstance(result, dict) and "error" in result:
        return []
    match tool:
        case AskTool.FIND_TEAM | AskTool.SEARCH | AskTool.GET_EVENTS:
            return _candidates(tool, result)
        case AskTool.GET_TEAM:
            team = _ref(result, args.get("id"))
            # The scraped team page uses a different ranking system from get_rankings.
            profile = Team(team=team, region=_region(result.get("region")))
            players = list(card_rows(result.get("roster") or [], _roster_player))[:10]
            return [profile, Roster(team=team, players=players)] if players else [profile]
        case AskTool.GET_PLAYER:
            current = next(card_rows([result.get("current_team")], _ref), None)
            return [
                Player(
                    player=_ref(result, args.get("id")),
                    country=result.get("country"),
                    team=current,
                )
            ]
        case AskTool.GET_EVENT:
            event = _event(result)
            return [event, *_group_standings(event.event, result.get("standings") or [])]
        case AskTool.GET_RANKINGS:
            return _rankings(args.get("region"), result)
        case AskTool.GET_STANDINGS:
            return _circuit_standings(result)
    return []
