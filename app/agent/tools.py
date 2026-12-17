"""LLM tool registry: completed results from the match ledger, the rest from the live scraper services.

Each `_<tool>` coroutine returns JSON-serializable data (lists/dicts plus Pydantic
models); `toolset` exposes them to the model.
"""

import re
from collections import Counter, defaultdict
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import date

from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app import cache, constants, schemas
from app.agent.filters import filter_matches, guard_rows
from app.core import connections
from app.exceptions import ServiceUnavailableError
from app.services import (
    events,
    ledger_store,
    matches,
    news,
    player,
    ranking_store,
    riot,
    search,
    standings,
    team,
    team_rankings,
)

_MATCH_FILTERS = ["opponent", "event", "stage", "date_from", "date_to", "limit", "roster_core", "opponent_roster_core"]
MAX_TEAM_CANDIDATES = 8
MAX_LISTED_SERIES = 50
MAX_RECORD_EVENTS = 20
MAX_EVENT_SERIES = 80
MAX_SCHEDULED_MATCHES = 40
MAX_EVENT_UPCOMING = 30
MAX_ARTICLE_CHARS = 6000
MAX_LIST_PAGES = 3
# A player's match history pages one call may load, about 600 matches; enough for a full career.
MAX_HISTORY_PAGES = 12
HISTORY_PAGE_SIZE = 50
# Tools that load a live page; a question may call these only LLM_MAX_LIVE_TOOL_CALLS times.
LIVE_TOOLS = frozenset(
    {
        constants.AskTool.GET_TEAM,
        constants.AskTool.SEARCH,
        constants.AskTool.GET_PLAYER,
        constants.AskTool.PLAYER_TENURE,
        constants.AskTool.GET_STANDINGS,
        constants.AskTool.GET_NEWS,
        constants.AskTool.GET_EVENTS,
        constants.AskTool.GET_MATCHES,
        constants.AskTool.MATCH_PLAYERS,
        constants.AskTool.GET_EVENT,
        constants.AskTool.GET_SCHEDULE,
    }
)


class Tally(BaseModel):
    """Series or maps played, split by outcome; `unscored` holds forfeits and draws."""

    played: int
    won: int
    lost: int
    unscored: int = 0


class MapTally(Tally):
    """A team's record on one map."""

    map: str


class EventTally(Tally):
    """A team's series record in one event."""

    event: str
    event_id: str


class TeamRecord(BaseModel):
    """A team's record over every selected series, with the newest of them listed."""

    team: dict[str, str | None]
    opponent: dict[str, str | None] | None = None
    series: Tally
    events: list[EventTally]
    events_truncated: bool
    maps: list[MapTally]
    matches: list[ledger_store.TeamSeries]
    matches_listed: int
    listed_series: Tally


class EventMatches(BaseModel):
    """Series of the events a name matched; `truncated` when more exist than are listed."""

    matches: list[ledger_store.EventSeries]
    truncated: bool


@asynccontextmanager
async def _ledger_session() -> AsyncIterator[AsyncSession]:
    """Open a session for one tool call's reads, so none is held across a model turn.

    :return: Session closed when the tool call ends.
    :raises ServiceUnavailableError: If the database is not running.
    """
    sessions = connections.subscription_sessions
    if sessions is None:
        raise ServiceUnavailableError("Database is unavailable")
    async with sessions() as session:
        yield session


def _tally(rows: Sequence[ledger_store.TeamSeries] | Sequence[ledger_store.TeamMap]) -> Tally:
    """Count results from the team's side.

    :param rows: Series or maps, each with the team's and the opponent's score.
    :return: Played, won, lost, and unscored counts.
    """
    won = sum(
        1 for row in rows if row.score is not None and row.opponent_score is not None and row.score > row.opponent_score
    )
    lost = sum(
        1 for row in rows if row.score is not None and row.opponent_score is not None and row.score < row.opponent_score
    )
    return Tally(played=len(rows), won=won, lost=lost, unscored=len(rows) - won - lost)


async def _find_team(name: str):
    """Resolve a team name or tag to the teams it may mean, the likeliest first."""
    if not name.strip():
        return []
    async with _ledger_session() as session:
        return [asdict(row) for row in await ledger_store.find_teams(session, name.strip(), MAX_TEAM_CANDIDATES)]


async def _team_record(
    team_id: str,
    opponent_id: str | None = None,
    event: str | None = None,
    stage: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    limit: int = 10,
) -> TeamRecord | dict:
    """Count a team's completed series and maps over every match the filters select, and list the newest."""
    # Models fill an unused optional argument with "", which must mean "no filter".
    criteria = ledger_store.SeriesFilter(
        opponent_id=(opponent_id or "").strip() or None,
        event=(event or "").strip() or None,
        stage=(stage or "").strip() or None,
        date_from=date.fromisoformat(date_from) if date_from else None,
        date_to=date.fromisoformat(date_to) if date_to else None,
    )
    async with _ledger_session() as session:
        # A name or tag passed as an id would otherwise read as "never played".
        wanted = [team_id, *([criteria.opponent_id] if criteria.opponent_id else [])]
        teams = {
            item.id: {"id": item.id, "name": item.name, "tag": item.tag, "img": item.logo}
            for item in (await ranking_store.teams_by_id(session, wanted)).values()
        }
        if unknown := sorted(set(wanted) - teams.keys()):
            return {"error": f"unknown team id {', '.join(unknown)}; resolve team names with find_team"}
        series = await ledger_store.team_series(session, team_id, criteria)
        maps = await ledger_store.team_maps(session, team_id, criteria)
    listed = series[: max(0, min(limit, MAX_LISTED_SERIES))]
    by_event: dict[str, list[ledger_store.TeamSeries]] = defaultdict(list)
    for row in series:
        by_event[row.event_id].append(row)
    return TeamRecord(
        team=teams[team_id],
        opponent=teams.get(criteria.opponent_id) if criteria.opponent_id else None,
        series=_tally(series),
        events=[
            EventTally(event=rows[0].event, event_id=rows[0].event_id, **_tally(rows).model_dump())
            for rows in sorted(by_event.values(), key=len, reverse=True)[:MAX_RECORD_EVENTS]
        ],
        events_truncated=len(by_event) > MAX_RECORD_EVENTS,
        maps=[
            MapTally(map=name, **_tally([row for row in maps if row.name == name]).model_dump())
            for name, _ in Counter(row.name for row in maps).most_common()
        ],
        matches=listed,
        matches_listed=len(listed),
        listed_series=_tally(listed),
    )


async def _event_matches(event: str, stage: str | None = None) -> EventMatches:
    """List completed series by event words in order."""
    if not event.strip():
        return EventMatches(matches=[], truncated=False)
    async with _ledger_session() as session:
        rows = await ledger_store.event_series(
            session, event.strip(), (stage or "").strip() or None, MAX_EVENT_SERIES + 1
        )
    return EventMatches(matches=rows[:MAX_EVENT_SERIES], truncated=len(rows) > MAX_EVENT_SERIES)


async def _get_rankings(region: str | None = None, team_id: str | None = None, limit: int = 10):
    """The app's team rating list, or one team's place on it."""
    async with _ledger_session() as session:
        if team_id:
            profile = await team_rankings.team_profile(session, team_id)
            return profile.model_dump(mode="json", exclude={"recent"})
        ranking = await team_rankings.rank_teams(
            session, schemas.RankingQuery(region=region or None, limit=max(1, min(limit, constants.ASK_TABLE_LIMIT)))
        )
    return [
        {
            "rank": item.rank,
            "overall_rank": item.overall_rank,
            "team": item.team.name,
            "team_id": item.team.id,
            "tag": item.team.tag,
            "img": item.team.logo,
            "region": item.region,
            "rating": item.elo,
            "series_won": item.matches.wins,
            "series_lost": item.matches.losses,
            "last_played_on": item.last_played_on,
        }
        for item in ranking.teams
    ]


async def _search(category: str, term: str):
    """Resolve a player, event, or team name to search results."""
    return [r.model_dump(mode="json") for r in await search.get_data(constants.SearchCategory(category), term)]


async def _get_team(id: str):
    """Team info, current roster, and upcoming matches by id; completed results come from `team_record`."""
    data = await team.get_team_data(id, completed_pages=None)
    return {"id": id, **data.model_dump(mode="json", exclude={"completed"})}


async def _get_player(
    id: str,
    match_pages: int = 1,
    opponent=None,
    event=None,
    stage=None,
    date_from=None,
    date_to=None,
    limit=None,
    roster_core=None,
    opponent_roster_core=None,
):
    """Player info, per-agent stats, teams, and match history by id, with the match list filtered and size-guarded."""
    pages = MAX_HISTORY_PAGES if match_pages <= 0 else min(match_pages, MAX_HISTORY_PAGES)
    data = (await player.get_player_data(id, match_pages=pages)).model_dump(mode="json")
    data["matches"] = guard_rows(
        filter_matches(
            data.get("matches", []),
            opponent=opponent,
            event=event,
            stage=stage,
            date_from=date_from,
            date_to=date_to,
            limit=limit,
            roster_core=roster_core,
            opponent_roster_core=opponent_roster_core,
        ),
        _MATCH_FILTERS,
    )
    return {"id": id, **data}


async def _player_tenure(player_id: str, team_name: str):
    """Derive a player's tenure on a team (first/last match date + span) from full match history."""
    data = (await player.get_player_data(player_id, match_pages=MAX_HISTORY_PAGES)).model_dump(mode="json")
    history = data.get("matches", [])
    # A history that filled every page may go back further than was loaded.
    partial = {"history_truncated": True} if len(history) >= MAX_HISTORY_PAGES * HISTORY_PAGE_SIZE else {}
    rows = [m for m in history if team_name.lower() in (m.get("team", "") or "").lower()]
    if not rows:
        return {"found": False, "team": team_name, **partial}
    dates = sorted(str(m.get("date", ""))[:10] for m in rows if m.get("date"))
    first, last = dates[0], dates[-1]
    span = (date.fromisoformat(last) - date.fromisoformat(first)).days
    return {
        "found": True,
        "team": team_name,
        "first": first,
        "last": last,
        "span_days": span,
        "matches": len(rows),
        **partial,
    }


async def _get_standings(year: int):
    """VCT standings for a given year."""
    if cached := await cache.get(f"standings_{year}"):
        return schemas.Standings.model_validate_json(cached).model_dump(mode="json")
    return (await standings.standings_list(year)).model_dump(mode="json")


async def _get_news(pages: int = 1, article_id: str | None = None):
    """Latest Valorant esports news headlines, or the text of one article."""
    if article_id:
        article = await news.news_by_id(article_id)
        # the article text carries placeholders for its links and media; put the link text back, drop the media
        text = re.sub(r"\{\{link_(\d+)\}\}", lambda found: article.links[int(found[1])]["text"], article.content)
        text = re.sub(r"\{(image|video)_\d+\}", "", text)
        return {
            **article.model_dump(mode="json", include={"id", "title", "date", "author"}),
            "content": text[:MAX_ARTICLE_CHARS],
            "truncated": len(text) > MAX_ARTICLE_CHARS,
        }
    if pages <= 1 and (cached := await cache.get("news")):
        return [n.model_dump(mode="json") for n in schemas.NewsListAdapter.validate_json(cached)]
    return [n.model_dump(mode="json") for n in await news.news_list(pages=max(1, min(pages, MAX_LIST_PAGES)))]


async def _match_details(match_id: str, rounds: bool = False):
    """A completed series' map scores, plus each map's rounds where round data is stored."""
    async with _ledger_session() as session:
        found = await ledger_store.series_maps(session, match_id)
        if found is None:
            return {"found": False, "match_id": match_id}
        series, maps = found
        extra = (await riot.match_extra(session, match_id)).maps if rounds else []
    names = {"team1": series.team_a, "team2": series.team_b}
    return {
        **asdict(series),
        "maps": [
            {"number": m.number, "map": m.name, "team_a_score": m.team_a_score, "team_b_score": m.team_b_score}
            for m in maps
        ],
        "rounds_by_map": [
            {
                "number": game.map_number,
                "map": game.map,
                "players": [
                    {"name": p.name, "team": names[p.team], "kills": p.kills, "deaths": p.deaths, "assists": p.assists}
                    for p in game.players
                ],
                "rounds": [
                    {
                        "number": r.number,
                        "winner": names[r.winner],
                        "winner_side": r.winner_role,
                        "result": r.result,
                        "ceremony": r.ceremony,
                        "plant_site": r.plant_site,
                    }
                    for r in game.rounds
                ],
            }
            for game in extra
        ],
        **({"rounds_stored": bool(extra)} if rounds else {}),
    }


async def _match_players(redis_client, match_id: str):
    """One match's per-map player stat lines, agents, map veto, and streams; also the live score of a running match."""
    data = await matches.cached_match_by_id(match_id, redis_client)
    return {
        "current_map": current.model_dump() if (current := data.current_map) else None,
        "match_id": match_id,
        "teams": [side.model_dump(mode="json") for side in data.teams],
        "event": data.event.model_dump(mode="json", exclude={"status_label"}),
        "veto": [{"team": step.team, "action": step.action, "map": step.map} for step in data.veto],
        "streams": [stream.model_dump(mode="json") for stream in data.videos.streams],
        "maps": [
            {
                "number": played.number,
                "map": played.map,
                "live": played.live,
                "winner": played.winner,
                "scores": {side.name: side.score for side in played.teams},
                "players": [
                    {
                        **member.model_dump(exclude={"agents"}),
                        "agents": [agent.title for agent in member.agents],
                    }
                    for member in played.members
                ],
            }
            for played in data.data
        ],
    }


async def _get_event(redis_client, id: str):
    """An event's dates, location, prize pool, placements with prize money, teams, standings, and unplayed matches."""
    event = await events.get_event_by_id(id, redis_client)
    unplayed = [match for match in event.matches if match.status != constants.MatchStatus.COMPLETED]
    # Standings and match rows have names only. Leave namesakes unlinked.
    by_name: dict[str, dict[str, str]] = {}
    for entrant in [*event.teams, *(prize.team for prize in event.prizes if prize.team)]:
        name = entrant.name.strip().casefold()
        identity = by_name.setdefault(name, {"id": entrant.id, "img": str(entrant.img)})
        if identity.get("id") != entrant.id:
            by_name[name] = {}

    upcoming = [match.model_dump(mode="json", exclude={"status_label"}) for match in unplayed[:MAX_EVENT_UPCOMING]]
    for match in upcoming:
        for side in match["teams"]:
            side.update(by_name.get(side["name"].strip().casefold(), {}))

    return {
        **event.model_dump(mode="json", exclude={"prizes", "teams", "matches", "standings", "status_label"}),
        "placements": [
            {
                "position": prize.position,
                "prize": prize.prize,
                "team": prize.team.name if prize.team else None,
                "team_id": prize.team.id if prize.team else None,
                "img": str(prize.team.img) if prize.team else None,
            }
            for prize in event.prizes
        ],
        "teams": [entrant.model_dump(mode="json", include={"id", "name", "img"}) for entrant in event.teams],
        "standings": [
            {**row.model_dump(mode="json"), "team_id": by_name.get(row.team.strip().casefold(), {}).get("id")}
            for row in event.standings
        ],
        "unplayed_matches": upcoming,
        "unplayed_matches_truncated": len(unplayed) > MAX_EVENT_UPCOMING,
    }


async def _get_schedule(
    redis_client, status: str | None = None, team: str | None = None, event: str | None = None, limit: int = 20
):
    """Live and upcoming matches across every team, soonest first, optionally narrowed."""
    listed = await _listed_matches(redis_client) or await matches.get_upcoming_matches(redis_client)
    wanted = {
        "live": constants.LIVE_STATUSES,
        "upcoming": {constants.MatchStatus.UPCOMING.value, constants.MatchStatus.TBD.value},
    }.get(status or "", constants.LIVE_STATUSES | {constants.MatchStatus.UPCOMING.value, constants.MatchStatus.TBD})
    rows = [
        match
        for match in listed
        if match.status in wanted
        and (not team or team.lower() in f"{match.team1.name} {match.team2.name}".lower())
        and (not event or event.lower() in f"{match.event} {match.series}".lower())
    ]
    shown = rows[: max(1, min(limit, MAX_SCHEDULED_MATCHES))]
    schedule = await matches.with_broadcast_map(shown, redis_client) if redis_client is not None else shown
    return {
        "matches": [match.model_dump(mode="json", exclude={"status_label"}) for match in schedule],
        "truncated": len(rows) > len(shown),
    }


async def _predict_match(team_a_id: str, team_b_id: str):
    """Win probabilities for a series and for a single map between two teams, with their head-to-head totals."""
    if team_a_id == team_b_id:
        return {"error": "Choose two distinct teams."}
    async with _ledger_session() as session:
        predicted = await team_rankings.predict(session, team_a_id, team_b_id)
    fields = {"id", "name", "tag", "logo", "elo", "map_elo", "last_played_on"}
    return {
        "as_of": predicted.as_of.isoformat(),
        "team_a": predicted.team_a.model_dump(mode="json", include=fields),
        "team_b": predicted.team_b.model_dump(mode="json", include=fields),
        "series_win_probability": {
            "team_a": round(predicted.match.team_a, 3),
            "team_b": round(predicted.match.team_b, 3),
        },
        "map_win_probability": {"team_a": round(predicted.map.team_a, 3), "team_b": round(predicted.map.team_b, 3)},
        "head_to_head": predicted.head_to_head.model_dump(mode="json"),
    }


async def _listed_matches(redis_client) -> list[schemas.Match] | None:
    """Read the match list the cron keeps cached: live, upcoming, and recently completed matches.

    :param redis_client: Request Redis client, or None without Redis.
    :return: The cached list, or None when there is none.
    """
    cached = await cache.get("matches", client=redis_client)
    return schemas.MatchListAdapter.validate_json(cached) if cached else None


async def _get_events(redis_client, pages: int = 1):
    """Valorant events (upcoming/ongoing/completed); Redis-gated."""
    if pages <= 1 and (cached := await cache.get("events", client=redis_client)):
        return [e.model_dump(mode="json") for e in schemas.EventListAdapter.validate_json(cached)]
    return [
        e.model_dump(mode="json")
        for e in await events.get_events(redis_client, pages=max(1, min(pages, MAX_LIST_PAGES)))
    ]


async def _get_matches(redis_client, pages: int = 1):
    """Recently completed matches across all teams; Redis-gated."""
    if pages <= 1 and (listed := await _listed_matches(redis_client)):
        return [m.model_dump(mode="json") for m in listed if m.status == constants.MatchStatus.COMPLETED]
    return [
        m.model_dump(mode="json")
        for m in await matches.get_completed_matches(redis_client, pages=max(1, min(pages, MAX_LIST_PAGES)))
    ]
