"""Read-only queries over the match ledger for question answering. Never commits; the caller owns the transaction."""

from dataclasses import dataclass
from datetime import date

from sqlalchemy import ColumnElement, Integer, and_, case, cast, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from app.db.models import EventRecord, MapRecord, MatchRecord, Team, TeamElo


@dataclass(slots=True, frozen=True)
class TeamCandidate:
    """A team a name may refer to, with how much it has played to tell namesakes apart."""

    id: str
    name: str | None
    tag: str | None
    region: str | None
    country: str | None
    img: str | None
    matches: int
    last_played_on: date | None


@dataclass(slots=True, frozen=True)
class SeriesFilter:
    """Which completed series to read; every set field narrows the selection."""

    opponent_id: str | None = None
    event: str | None = None
    stage: str | None = None
    date_from: date | None = None
    date_to: date | None = None


@dataclass(slots=True, frozen=True)
class TeamSeries:
    """One completed series from a team's side; scores are NULL for a forfeit."""

    match_id: str
    played_on: date
    event: str
    event_id: str
    stage: str | None
    opponent: str | None
    score: int | None
    opponent_score: int | None
    opponent_id: str | None
    opponent_tag: str | None
    opponent_logo: str | None


@dataclass(slots=True, frozen=True)
class TeamMap:
    """One played map from a team's side."""

    name: str
    score: int
    opponent_score: int


@dataclass(slots=True, frozen=True)
class SeriesMap:
    """One played map of a series, in the series' team order."""

    number: int  # 1-based map slot; a map advantage or an unscored map leaves a gap
    name: str
    team_a_score: int
    team_b_score: int


@dataclass(slots=True, frozen=True)
class EventSeries:
    """One completed series of an event, in the ledger's team order."""

    match_id: str
    event_id: str
    played_on: date
    event: str
    stage: str | None
    team_a: str | None
    team_b: str | None
    team_a_score: int | None
    team_b_score: int | None
    team_a_id: str | None
    team_b_id: str | None
    team_a_tag: str | None
    team_b_tag: str | None
    team_a_logo: str | None
    team_b_logo: str | None


def _like(value: str) -> str:
    """Build a pattern matching every word of a phrase in order, with LIKE wildcards in it taken literally.

    :param value: Words to find.
    :return: Pattern for ``ILIKE ... ESCAPE '\\'``.
    """
    words = value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_").split()
    return f"%{'%'.join(words)}%"


def _event_conditions(event: str | None, stage: str | None) -> list[ColumnElement[bool]]:
    """Build the event-name and stage conditions shared by every ledger read.

    :param event: Words of the event name, or None for any event.
    :param stage: Words of the stage, or None for any stage.
    :return: SQL conditions.
    """
    conditions: list[ColumnElement[bool]] = []
    if event:
        conditions.append(EventRecord.name.ilike(_like(event), escape="\\"))
    if stage:
        conditions.append(MatchRecord.stage.ilike(_like(stage), escape="\\"))
    return conditions


def _team_conditions(team_id: str, criteria: SeriesFilter) -> list[ColumnElement[bool]]:
    """Build the conditions selecting one team's series.

    :param team_id: Team whose series to read.
    :param criteria: Further narrowing.
    :return: SQL conditions.
    """
    conditions = _event_conditions(criteria.event, criteria.stage)
    if criteria.opponent_id is None:
        conditions.append(or_(MatchRecord.team_a_id == team_id, MatchRecord.team_b_id == team_id))
    else:
        conditions.append(
            or_(
                and_(MatchRecord.team_a_id == team_id, MatchRecord.team_b_id == criteria.opponent_id),
                and_(MatchRecord.team_a_id == criteria.opponent_id, MatchRecord.team_b_id == team_id),
            )
        )
    if criteria.date_from is not None:
        conditions.append(MatchRecord.played_on >= criteria.date_from)
    if criteria.date_to is not None:
        conditions.append(MatchRecord.played_on <= criteria.date_to)
    return conditions


async def find_teams(session: AsyncSession, term: str, limit: int) -> list[TeamCandidate]:
    """Find teams by tag or by words of their name.

    An exact tag or name match comes first, then the team that played most recently, so
    a tag shared by a current team and a defunct or one-off side lists the current team first.

    :param session: Caller-owned database session.
    :param term: Team tag or name as a user would write it.
    :param limit: Maximum teams to return.
    :return: Candidate teams, best match first.
    """
    exact = or_(func.lower(Team.tag) == term.lower(), func.lower(Team.name) == term.lower())
    rows = await session.execute(
        select(Team, TeamElo)
        .outerjoin(TeamElo, TeamElo.team_id == Team.id)
        .where(or_(exact, Team.name.ilike(_like(term), escape="\\")))
        .order_by(
            case((exact, 0), else_=1), TeamElo.last_played_on.desc().nulls_last(), TeamElo.matches.desc().nulls_last()
        )
        .limit(limit)
    )
    return [
        TeamCandidate(
            id=team.id,
            name=team.name,
            tag=team.tag,
            region=team.region or (elo.region if elo else None),
            country=team.country,
            img=team.logo,
            matches=elo.matches if elo else 0,
            last_played_on=elo.last_played_on if elo else None,
        )
        for team, elo in rows.all()
    ]


async def team_series(session: AsyncSession, team_id: str, criteria: SeriesFilter) -> list[TeamSeries]:
    """Read a team's completed series, newest first.

    :param session: Caller-owned database session.
    :param team_id: Team whose series to read.
    :param criteria: Which series to keep.
    :return: Series from the team's side.
    """
    opponent = aliased(Team)
    is_a = MatchRecord.team_a_id == team_id
    rows = await session.execute(
        select(
            MatchRecord.id,
            MatchRecord.played_on,
            EventRecord.name,
            EventRecord.id,
            MatchRecord.stage,
            opponent.name,
            case((is_a, MatchRecord.team_a_score), else_=MatchRecord.team_b_score),
            case((is_a, MatchRecord.team_b_score), else_=MatchRecord.team_a_score),
            opponent.id,
            opponent.tag,
            opponent.logo,
        )
        .join(EventRecord, EventRecord.id == MatchRecord.event_id)
        .outerjoin(opponent, opponent.id == case((is_a, MatchRecord.team_b_id), else_=MatchRecord.team_a_id))
        .where(*_team_conditions(team_id, criteria))
        .order_by(MatchRecord.played_on.desc(), cast(MatchRecord.id, Integer).desc())
    )
    return [TeamSeries(*row) for row in rows.all()]


async def team_maps(session: AsyncSession, team_id: str, criteria: SeriesFilter) -> list[TeamMap]:
    """Read every map a team played in the selected series.

    :param session: Caller-owned database session.
    :param team_id: Team whose maps to read.
    :param criteria: Which series to keep.
    :return: Maps from the team's side.
    """
    is_a = MatchRecord.team_a_id == team_id
    rows = await session.execute(
        select(
            MapRecord.name,
            case((is_a, MapRecord.team_a_score), else_=MapRecord.team_b_score),
            case((is_a, MapRecord.team_b_score), else_=MapRecord.team_a_score),
        )
        .join(MatchRecord, MatchRecord.id == MapRecord.match_id)
        .join(EventRecord, EventRecord.id == MatchRecord.event_id)
        .where(*_team_conditions(team_id, criteria))
    )
    return [TeamMap(*row) for row in rows.all()]


def _series_query():
    team_a, team_b = aliased(Team), aliased(Team)
    return (
        select(
            MatchRecord.id,
            EventRecord.id,
            MatchRecord.played_on,
            EventRecord.name,
            MatchRecord.stage,
            team_a.name,
            team_b.name,
            MatchRecord.team_a_score,
            MatchRecord.team_b_score,
            team_a.id,
            team_b.id,
            team_a.tag,
            team_b.tag,
            team_a.logo,
            team_b.logo,
        )
        .join(EventRecord, EventRecord.id == MatchRecord.event_id)
        .outerjoin(team_a, team_a.id == MatchRecord.team_a_id)
        .outerjoin(team_b, team_b.id == MatchRecord.team_b_id)
    )


async def event_series(session: AsyncSession, event: str, stage: str | None, limit: int) -> list[EventSeries]:
    """Read the completed series of every event whose name holds the given words, newest first.

    :param session: Caller-owned database session.
    :param event: Words of the event name.
    :param stage: Words of the stage, or None for every stage.
    :param limit: Maximum series to return.
    :return: Series in the ledger's team order.
    """
    rows = await session.execute(
        _series_query()
        .where(*_event_conditions(event, stage))
        .order_by(MatchRecord.played_on.desc(), cast(MatchRecord.id, Integer).desc())
        .limit(limit)
    )
    return [EventSeries(*row) for row in rows.all()]


async def series_maps(session: AsyncSession, match_id: str) -> tuple[EventSeries, list[SeriesMap]] | None:
    """Read one completed series and its played maps in order.

    :param session: Caller-owned database session.
    :param match_id: Series to read.
    :return: The series and its maps, scored in the series' team order; None for an unknown series.
    """
    row = (await session.execute(_series_query().where(MatchRecord.id == match_id))).first()
    if row is None:
        return None
    maps = await session.execute(
        select(MapRecord.map_index, MapRecord.name, MapRecord.team_a_score, MapRecord.team_b_score)
        .where(MapRecord.match_id == match_id)
        .order_by(MapRecord.map_index)
    )
    return EventSeries(*row), [
        SeriesMap(number=index + 1, name=name, team_a_score=a, team_b_score=b) for index, name, a, b in maps.all()
    ]
