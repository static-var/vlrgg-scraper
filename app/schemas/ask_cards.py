"""Typed evidence available to the Ask catalog. All numbers come from the selected records."""

from datetime import date as calendar_date
from datetime import datetime
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    HttpUrl,
    NonNegativeInt,
    PositiveInt,
    ValidationError,
    ValidatorFunctionWrapHandler,
    WrapValidator,
    field_validator,
    model_validator,
)

from app.constants import ASK_TABLE_LIMIT, ID_REGEX, MatchStatus

EntityId = Annotated[str, Field(pattern=ID_REGEX)]
Name = Annotated[str, Field(min_length=1)]
MetricKey = Literal[
    "kills",
    "deaths",
    "assists",
    "acs",
    "adr",
    "kast",
    "rating",
    "first_kills",
    "wins",
    "losses",
    "points",
    "win_rate",
    "score",
]


def _blank_as_missing(value: object) -> object:
    return None if isinstance(value, str) and not value.strip() else value


def _optional_id(value: object, validate: ValidatorFunctionWrapHandler) -> str | None:
    try:
        return validate(value)
    except ValidationError:
        return None


OptionalId = Annotated[EntityId | None, WrapValidator(_optional_id)]
OptionalText = Annotated[str | None, BeforeValidator(_blank_as_missing)]


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)


class Ref(_Record):
    id: OptionalId = None
    name: Name
    img: str | None = None
    tag: OptionalText = None

    @field_validator("img", mode="before")
    @classmethod
    def _https_image(cls, value: object) -> str | None:
        if not isinstance(value, (str, HttpUrl)):
            return None
        try:
            url = HttpUrl(value)
        except ValidationError:
            return None
        if url.scheme != "https" or url.username or url.password:
            return None
        return str(url)


def _require_id(ref: Ref) -> Ref:
    if ref.id is None:
        raise ValueError("An entity card needs a detail ID")
    return ref


Entity = Annotated[Ref, AfterValidator(_require_id)]


class Side(Ref):
    score: NonNegativeInt | None = None


class MapScore(_Record):
    name: Name
    left: NonNegativeInt
    right: NonNegativeInt


class Match(_Record):
    type: Literal["match"] = "match"
    spoiler: bool = False
    id: EntityId
    event: Ref
    series: OptionalText = None
    status: Literal[MatchStatus.UPCOMING, MatchStatus.LIVE, MatchStatus.COMPLETED, "unknown"]
    time: str | None = Field(
        default=None,
        pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(\.[0-9]+)?(Z|[+-][0-9]{2}:[0-9]{2})$",
    )
    date: str | None = Field(default=None, pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
    team1: Side
    team2: Side
    current_map: MapScore | None = None
    maps: list[MapScore] = Field(default_factory=list, max_length=7)

    @model_validator(mode="after")
    def _validate_match(self) -> Self:
        if self.date and self.time:
            raise ValueError("Supply either a match date or a start time")
        if self.date:
            calendar_date.fromisoformat(self.date)
        if self.time:
            datetime.fromisoformat(self.time)
        if (
            self.status in {MatchStatus.LIVE, MatchStatus.COMPLETED}
            or self.team1.score is not None
            or self.team2.score is not None
            or self.current_map
            or self.maps
        ):
            self.spoiler = True
        return self


class Team(_Record):
    type: Literal["team"] = "team"
    spoiler: bool = False
    team: Entity
    region: OptionalText = None
    world_rank: PositiveInt | None = None
    region_rank: PositiveInt | None = None
    wins: NonNegativeInt | None = None
    losses: NonNegativeInt | None = None

    @model_validator(mode="after")
    def _protect_results(self) -> Self:
        if any(value is not None for value in (self.world_rank, self.region_rank, self.wins, self.losses)):
            self.spoiler = True
        return self


class Player(_Record):
    type: Literal["player"] = "player"
    spoiler: bool = False
    player: Entity
    country: OptionalText = None
    team: Ref | None = None


class Event(_Record):
    type: Literal["event"] = "event"
    spoiler: bool = False
    event: Entity
    subtitle: OptionalText = None
    dates: OptionalText = None
    location: OptionalText = None
    prize: OptionalText = None
    status: OptionalText = None


class Roster(_Record):
    type: Literal["roster"] = "roster"
    spoiler: bool = False
    team: Ref
    players: list[Ref] = Field(min_length=1, max_length=10)
    match_id: OptionalId = None


class StandingRow(_Record):
    team: Ref
    rank: PositiveInt | None = None
    wins: NonNegativeInt | None = None
    losses: NonNegativeInt | None = None
    points: float | None = None
    rating: float | None = None
    map_diff: int | None = None


class _Results(_Record):
    spoiler: Literal[True] = True
    scope: Name


class Rankings(_Results):
    type: Literal["rankings"] = "rankings"
    rows: list[StandingRow] = Field(min_length=1, max_length=ASK_TABLE_LIMIT)


class Standings(_Results):
    type: Literal["standings"] = "standings"
    event: Ref | None = None
    rows: list[StandingRow] = Field(min_length=1, max_length=ASK_TABLE_LIMIT)


class HeadToHead(_Results):
    type: Literal["head_to_head"] = "head_to_head"
    left: Ref
    right: Ref
    played: NonNegativeInt
    won: NonNegativeInt
    lost: NonNegativeInt
    unscored: NonNegativeInt
    matches: list[Match] = Field(default_factory=list, max_length=5)
    probability: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def _check_tally(self) -> Self:
        if self.played != self.won + self.lost + self.unscored:
            raise ValueError("Series outcomes must sum to the number played")
        return self


class StatLine(_Record):
    player: Ref | None = None
    agent: OptionalText = None
    map: OptionalText = None
    kills: NonNegativeInt | None = None
    deaths: NonNegativeInt | None = None
    assists: NonNegativeInt | None = None
    acs: float | None = None
    adr: float | None = None
    kast: float | None = None
    rating: float | None = None
    first_kills: NonNegativeInt | None = None


class PlayerStats(_Results):
    type: Literal["player_stats"] = "player_stats"
    match_id: OptionalId = None
    player: Ref | None = None
    team: Ref | None = None
    rows: list[StatLine] = Field(min_length=1, max_length=10)


class Metric(_Record):
    key: MetricKey
    left: float
    right: float


class MetricGroup(_Record):
    name: Name
    metrics: list[Metric] = Field(min_length=1, max_length=10)


class Comparison(_Results):
    type: Literal["comparison"] = "comparison"
    subject: Literal["team", "player"]
    left: Ref
    right: Ref
    match_id: OptionalId = None
    left_team: Ref | None = None
    right_team: Ref | None = None
    groups: list[MetricGroup] = Field(min_length=1, max_length=7)


Card = Annotated[
    Match | Team | Player | Event | Roster | Rankings | Standings | HeadToHead | PlayerStats | Comparison,
    Field(discriminator="type"),
]
