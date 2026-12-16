"""The /ask tools as a pydantic-ai toolset: each signature and docstring is the schema the model sees."""

from dataclasses import dataclass, field
from typing import Literal

from pydantic_ai import FunctionToolset, RunContext
from redis.asyncio import Redis

from app.agent import tools
from app.agent.evidence import Evidence
from app.constants import AskTool

REDIS_TOOLS = frozenset({AskTool.GET_EVENTS, AskTool.GET_MATCHES})


@dataclass
class AskDeps:
    """What one question's tools share: the request's Redis client and the tool calls spent so far."""

    redis: Redis | None
    tool_calls: int = 0
    live_calls: int = 0
    evidence: Evidence = field(default_factory=Evidence)


toolset = FunctionToolset[AskDeps](docstring_format="sphinx", require_parameter_descriptions=False)


@toolset.tool_plain
async def find_team(name: str) -> list[dict]:
    """Resolve a team name or tag (e.g. 'PRX', 'Team Liquid') to candidate teams: id, name, tag, region, series played, last_played_on. The likeliest is first; a namesake that last played years ago or played a handful of series is rarely the one meant."""
    return await tools._find_team(name)


@toolset.tool_plain
async def team_record(
    team_id: str,
    opponent_id: str | None = None,
    event: str | None = None,
    stage: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    limit: int = 10,
) -> tools.TeamRecord | dict:
    """A team's completed results, counted over EVERY series the filters select: `series` {played, won, lost, unscored}, `events` (the same per event, so an event filter that matched several events shows each), `maps` (the same per map name, for map win rates), and `matches` (the newest `limit` series: date, event, stage, opponent, score, opponent_score). Use for recent form, last result, head-to-head (opponent_id), records in a year (date_from/date_to) or event, and finals (stage 'grand final').

    :param opponent_id: Only series against this team id.
    :param event: Words of the event name, in order (e.g. 'Champions 2025', 'Masters').
    :param stage: Words of the stage (e.g. 'grand final', 'playoffs').
    :param date_from: ISO date lower bound (YYYY-MM-DD).
    :param date_to: ISO date upper bound (YYYY-MM-DD).
    :param limit: Series to list, newest first (default 10, max 50). Counts ignore it.
    """
    return await tools._team_record(team_id, opponent_id, event, stage, date_from, date_to, limit)


@toolset.tool_plain
async def event_matches(event: str, stage: str | None = None) -> tools.EventMatches:
    """Completed series of every event whose name holds the given words, newest first: match_id, event_id, date, event, stage, both teams, both scores. Use for who won or reached a stage of an event (stage 'grand final'). Check each row's event name: the words can match several events.

    :param event: Words of the event name, in order (e.g. 'Valorant Champions 2026', 'Masters London').
    :param stage: Words of the stage (e.g. 'grand final').
    """
    return await tools._event_matches(event, stage)


@toolset.tool_plain
async def get_rankings(
    region: Literal["americas", "emea", "pacific", "china"] | None = None, team_id: str | None = None, limit: int = 10
) -> list[dict] | dict:
    """Current team ratings. Without team_id: the top teams, worldwide or in one region. With team_id: that team's worldwide rank, region, region_rank, rating, form, and the circuits it plays in.

    :param limit: Teams to list (default 10, max 50).
    """
    return await tools._get_rankings(region, team_id, limit)


@toolset.tool_plain
async def get_team(id: str) -> dict:
    """A team's profile by id: current roster and UPCOMING matches. Completed results are not here; use team_record."""
    return await tools._get_team(id)


@toolset.tool_plain
async def search(category: Literal["teams", "players", "events"], term: str) -> list[dict]:
    """Search for a player or event by name (or a team that find_team does not know); returns id, name, category."""
    return await tools._search(category, term)


@toolset.tool_plain
async def get_player(
    id: str,
    match_pages: int = 1,
    opponent: str | None = None,
    event: str | None = None,
    stage: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    limit: int | None = None,
    roster_core: str | None = None,
    opponent_roster_core: str | None = None,
) -> dict:
    """Player info, current and past teams, per-agent stats, and match history (date, event, stage, team, opponent, score, roster_core, opponent_roster_core) by player id. ~50 recent matches by default; match_pages=0 for full history (the newest ~600 matches). Use filters for a slice.

    :param match_pages: 1=recent (default), 0=all history, at most 12 pages.
    :param opponent: Filter matches by opponent name (substring).
    :param event: Filter by event name (substring).
    :param stage: Filter by stage (substring, e.g. 'GF').
    :param date_from: ISO date lower bound (YYYY-MM-DD).
    :param date_to: ISO date upper bound (YYYY-MM-DD).
    :param limit: Max matches to return after filtering.
    :param roster_core: Filter by this team/player's roster-core tag (e.g. '#ACM'); the tag changes when the core changes.
    :param opponent_roster_core: Filter by the opponent's roster-core tag (e.g. '#YAJ').
    """
    return await tools._get_player(
        id, match_pages, opponent, event, stage, date_from, date_to, limit, roster_core, opponent_roster_core
    )


@toolset.tool_plain
async def player_tenure(player_id: str, team_name: str) -> dict:
    """Compute how long a player was on a team from match history (full): first/last match date and span in days. Returns {found, first, last, span_days, matches}; history_truncated means only the newest ~600 matches were read, so the tenure may have started earlier."""
    return await tools._player_tenure(player_id, team_name)


@toolset.tool_plain
async def get_standings(year: int) -> dict:
    """VCT championship-points standings for a given year."""
    return await tools._get_standings(year)


@toolset.tool_plain
async def get_news(pages: int = 1, article_id: str | None = None) -> list[dict] | dict:
    """Latest Valorant esports news headlines (pages=1 default, max 3), or with article_id the full text of one article.

    :param article_id: The number that starts the path of a headline's url.
    """
    return await tools._get_news(pages, article_id)


@toolset.tool_plain
async def match_details(match_id: str, rounds: bool = False) -> dict:
    """One COMPLETED series by match_id (from team_record or event_matches): event, stage, date, both teams, series score, and every map's name and score. With rounds=true also each map's round-by-round winner, win type, ceremony (ace, clutch, flawless, thrifty), plant site, and player kills/deaths/assists; round data exists for some recent matches only (rounds_stored says whether)."""
    return await tools._match_details(match_id, rounds)


@toolset.tool
async def match_players(ctx: RunContext[AskDeps], match_id: str) -> dict:
    """One match by match_id, completed or live: per-map player stat lines (agents, rating, ACS, kills, deaths, assists, KAST, ADR, headshot %, first kills and deaths), the map veto, streams, and the lineups that played. Use for who played or performed best in a match, picks and bans, where to watch, and the map score of a match in progress. For map scores of a completed match use match_details."""
    return await tools._match_players(ctx.deps.redis, match_id)


@toolset.tool
async def get_event(ctx: RunContext[AskDeps], id: str) -> dict:
    """One event by event_id (from event_matches or search): dates, location, status, prize pool, final placements with prize money, participating teams, group or league standings, and its matches still to be played. Completed results are in event_matches."""
    return await tools._get_event(ctx.deps.redis, id)


@toolset.tool
async def get_schedule(
    ctx: RunContext[AskDeps],
    status: Literal["live", "upcoming"] | None = None,
    team: str | None = None,
    event: str | None = None,
    limit: int = 20,
) -> dict:
    """Live and upcoming matches across all teams, soonest first: match id, status, start time (UTC), event, stage, both teams, and the series score of a live match. Use for what is on now or next, today's matches, and live scores. For one team's next match prefer get_team.

    :param team: Only matches of a team whose name holds this text.
    :param event: Only matches of an event whose name holds this text.
    :param limit: Matches to list (default 20, max 40).
    """
    return await tools._get_schedule(ctx.deps.redis, status, team, event, limit)


@toolset.tool_plain
async def predict_match(team_a_id: str, team_b_id: str) -> dict:
    """Estimated win probabilities between two distinct teams by id, for a series and for a single map, from their current ratings, with head-to-head totals for rated series only. Use for who is favored."""
    return await tools._predict_match(team_a_id, team_b_id)


@toolset.tool
async def get_events(ctx: RunContext[AskDeps], pages: int = 1) -> list[dict]:
    """List Valorant events (upcoming/ongoing/completed). pages=1 default."""
    return await tools._get_events(ctx.deps.redis, pages)


@toolset.tool
async def get_matches(ctx: RunContext[AskDeps], pages: int = 1) -> list[dict]:
    """Recently completed matches across all teams. pages=1 default."""
    return await tools._get_matches(ctx.deps.redis, pages)
