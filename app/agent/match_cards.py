"""Build match and head-to-head views from the records returned by this question's tools."""

import re
from datetime import date, datetime
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import ValidationError

from app import i18n, utils
from app.constants import FINAL_STATUSES, LIVE_STATUSES, MAP_WIN_ROUNDS, AskTool, MatchStatus
from app.core.config import settings
from app.schemas.ask_cards import Card, HeadToHead, MapScore, Match, Ref, Side
from app.utils import card_rows


def _side(team: dict) -> Side:
    return Side(
        name=team["name"],
        id=team.get("id"),
        tag=team.get("tag"),
        img=team.get("img"),
        score=team.get("score"),
    )


def _status(value: str | None):
    if value in FINAL_STATUSES:
        return MatchStatus.COMPLETED
    if value in LIVE_STATUSES:
        return MatchStatus.LIVE
    if value in (MatchStatus.UPCOMING, MatchStatus.TBD):
        return MatchStatus.UPCOMING
    return "unknown"


def _current_map(current: dict | None) -> MapScore | None:
    if isinstance(current, dict) and isinstance(scores := current.get("scores"), list) and len(scores) == 2:
        try:
            return MapScore(name=current.get("name") or "", left=scores[0], right=scores[1])
        except ValidationError:
            return None
    return None


def _listing(row: dict) -> Match:
    start = row.get("time")
    day = None
    if row.get("status") == MatchStatus.TBD and start:
        # Listings encode an unknown start as midnight in the source timezone.
        day = datetime.fromisoformat(start).astimezone(ZoneInfo(settings.TIMEZONE)).date().isoformat()
        start = None
    return Match(
        id=row["id"],
        event=Ref(id=row.get("event_id"), name=row["event"]),
        series=row.get("series"),
        team1=_side(row["team1"]),
        team2=_side(row["team2"]),
        status=_status(row.get("status")),
        time=start,
        date=day,
        current_map=_current_map(row.get("current_map")),
    )


def _upcoming(team: Side, row: dict) -> Match:
    return Match(
        id=row["id"],
        event=Ref(name=row["event"]),
        series=row.get("stage"),
        status=MatchStatus.LIVE
        if (row.get("eta") or "").strip().casefold() == MatchStatus.LIVE
        else MatchStatus.UPCOMING,
        time=row.get("date"),
        team1=team,
        team2=Side(name=row["opponent"], tag=row.get("opponent_tag")),
    )


def _player_match(row: dict) -> Match:
    score = re.fullmatch(r"\s*([0-9]+)\s*[-:–]\s*([0-9]+)\s*", row.get("score") or "")
    return Match(
        id=row["id"],
        event=Ref(name=row["event"]),
        series=row.get("stage"),
        status=MatchStatus.COMPLETED if score else "unknown",
        time=row.get("date"),
        team1=Side(name=row["team"], score=int(score[1]) if score else None),
        team2=Side(name=row["opponent"], score=int(score[2]) if score else None),
    )


def _from_event(event: dict, row: dict) -> Match:
    left, right = row["teams"]
    clock = row.get("time")
    start = f"{row['date']}T{clock}Z" if clock and ":" in clock else None
    return Match(
        id=row["id"],
        event=Ref(id=event["id"], name=event["title"], img=event.get("img")),
        series=" · ".join(filter(None, (row.get("stage"), row.get("round")))),
        team1=_side(left),
        team2=_side(right),
        status=_status(row.get("status")),
        time=start,
        date=None if start else row["date"],
    )


def _ledger_maps(row: dict) -> list[MapScore]:
    """Validate stored maps against each available series total.

    :param row: Series and optional ordered map scores from the ledger.
    :return: Complete score list in series team order, or an empty list.
    """
    games = row.get("maps") or []
    a, b = row.get("team_a_score"), row.get("team_b_score")
    if not 1 <= len(games) <= 7:
        return []

    def score(game: dict) -> MapScore | None:
        result = MapScore(name=game["map"], left=game["team_a_score"], right=game["team_b_score"])
        if not utils.map_won(result.left, result.right):
            return None
        if max(result.left, result.right) > MAP_WIN_ROUNDS and abs(result.left - result.right) != 2:
            return None
        return result

    maps = list(card_rows(games, score))
    if len(maps) != len(games) or any(game.get("number") != i for i, game in enumerate(games, 1)):
        return []
    wins = sum(game.left > game.right for game in maps)
    if (a is not None and wins != a) or (b is not None and len(maps) - wins != b):
        return []
    if a is not None and b is not None and a != b and (maps[-1].left > maps[-1].right) != (a > b):
        return []
    return maps


def _ledger_match(row: dict, team: dict | None = None) -> Match:
    def side(prefix: str) -> Side:
        return Side(
            name=row[prefix],
            id=row.get(f"{prefix}_id"),
            tag=row.get(f"{prefix}_tag"),
            img=row.get(f"{prefix}_logo"),
            score=row.get(f"{prefix}_score"),
        )

    return Match(
        id=row["match_id"],
        event=Ref(id=row.get("event_id"), name=row["event"]),
        series=row.get("stage"),
        date=row["played_on"],
        status=MatchStatus.COMPLETED,
        team1=Side(**team, score=row["score"]) if team else side("team_a"),
        team2=side("opponent") if team else side("team_b"),
        maps=_ledger_maps(row),
    )


def _played(match_id: str, result: dict) -> Match:
    left, right = map(_side, result["teams"])
    event = result["event"]
    status = _status(event.get("status"))
    names = (left.name.casefold(), right.name.casefold())

    def map_score(game: dict) -> MapScore | None:
        if not game.get("map") or game.get("live") or not isinstance(game.get("scores"), dict):
            return None
        if status == MatchStatus.LIVE and not game.get("winner"):
            return None
        scores = {name.strip().casefold(): value for name, value in game["scores"].items() if isinstance(name, str)}
        if len(scores) == 2 and scores.keys() == set(names) and any(scores.values()):
            return MapScore(name=game["map"], left=scores[names[0]], right=scores[names[1]])
        return None

    return Match(
        id=match_id,
        event=Ref(id=event.get("id"), name=event["series"], img=event.get("img")),
        series=event.get("stage"),
        time=event.get("date"),
        status=status,
        team1=left,
        team2=right,
        maps=list(card_rows(result.get("maps", []), map_score))[:7],
        current_map=_current_map(result.get("current_map")),
    )


def _prediction(result: dict) -> HeadToHead:
    def team(row: dict) -> Ref:
        return Ref(id=row["id"], name=row["name"], img=row.get("logo"), tag=row.get("tag"))

    tally = result["head_to_head"]
    return HeadToHead(
        left=team(result["team_a"]),
        right=team(result["team_b"]),
        scope=i18n.label("ask", "rated_series_through").format(date=date.fromisoformat(result["as_of"])),
        played=tally["matches"],
        won=tally["team_a_wins"],
        lost=tally["team_b_wins"],
        unscored=tally["matches"] - tally["team_a_wins"] - tally["team_b_wins"],
        probability=result["series_win_probability"]["team_a"],
    )


def _record(args: dict, result: dict) -> list[Card]:
    team = result["team"]
    matches = list(card_rows(result["matches"], lambda row: _ledger_match(row, team)))
    opponent = result.get("opponent")
    if (
        not opponent
        or not result["series"]["played"]
        or not team["name"]
        or not opponent.get("name")
        or team["id"] == opponent["id"]
    ):
        return [*matches]
    requested = (args.get("event") or "").strip()
    events = result["events"] if requested else []
    filters = [(args.get("stage") or "").strip()]
    if start := args.get("date_from"):
        filters.append(i18n.label("ask", "from").format(date=date.fromisoformat(start)))
    if end := args.get("date_to"):
        filters.append(i18n.label("ask", "through").format(date=date.fromisoformat(end)))

    def history(tally: dict) -> HeadToHead:
        event_id = tally.get("event_id")
        if event_id:
            event = tally["event"]
            if result.get("events_truncated") or sum(row["event"].casefold() == event.casefold() for row in events) > 1:
                event = f"{event} (#{event_id})"
        elif events:
            event = i18n.label("ask", "matching_events").format(event=requested)
        else:
            event = requested
        return HeadToHead(
            left=Ref(**team),
            right=Ref(**opponent),
            scope=" · ".join(filter(None, [event, *filters])) or i18n.label("ask", "all_series"),
            matches=[game for game in matches if not event_id or game.event.id == event_id][:5],
            played=tally["played"],
            won=tally["won"],
            lost=tally["lost"],
            unscored=tally["unscored"],
        )

    tallies = events if len(events) == 1 else [*events, result["series"]]
    return [*card_rows(tallies, history), *matches]


def match_cards(tool: str, args: dict, result: Any) -> list[Card]:
    """Return independently selectable records in tool order.

    :param tool: Name of the completed tool.
    :param args: Validated tool arguments.
    :param result: JSON form of the tool result.
    :return: Match previews and any head-to-head summary.
    """
    if not result or isinstance(result, dict) and ("error" in result or result.get("found") is False):
        return []
    match tool:
        case AskTool.GET_MATCHES | AskTool.GET_SCHEDULE:
            return [*card_rows(result if isinstance(result, list) else result["matches"], _listing)]
        case AskTool.GET_PLAYER if isinstance(result.get("matches"), list):
            return [*card_rows(result["matches"][:10], _player_match)]
        case AskTool.GET_TEAM:
            team = _side(result)
            return [*card_rows(result.get("upcoming", []), lambda row: _upcoming(team, row))]
        case AskTool.GET_EVENT:
            return [*card_rows(result.get("unplayed_matches", []), lambda row: _from_event(result, row))]
        case AskTool.TEAM_RECORD:
            return _record(args, result)
        case AskTool.EVENT_MATCHES | AskTool.MATCH_DETAILS:
            return [*card_rows([result] if tool == AskTool.MATCH_DETAILS else result["matches"], _ledger_match)]
        case AskTool.MATCH_PLAYERS:
            return [_played(args["match_id"], result)]
        case AskTool.PREDICT_MATCH if result["team_a"]["id"] != result["team_b"]["id"]:
            return [_prediction(result)]
        case _:
            return []
