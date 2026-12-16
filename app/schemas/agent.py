from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field

from app.constants import A2UI_VERSION, ASK_CATALOG
from app.schemas.ask_cards import Card


class AskRequest(BaseModel):
    """Body for POST /ask: a free-text Valorant question."""

    query: str = Field(min_length=1, max_length=2000)


class CardComponent(BaseModel):
    id: str
    component: Literal[
        "MatchPreview",
        "Team",
        "Player",
        "Event",
        "Roster",
        "Rankings",
        "Standings",
        "HeadToHead",
        "PlayerStats",
        "Comparison",
    ]
    ref: str


class GroupComponent(BaseModel):
    id: str
    component: Literal["Answer", "Pair"]
    children: list[str]


class Prose(BaseModel):
    id: Literal["prose"] = "prose"
    component: Literal["Prose"] = "Prose"


class FollowUp(BaseModel):
    id: str
    component: Literal["FollowUp"] = "FollowUp"
    question: str


Component = CardComponent | GroupComponent | Prose | FollowUp


class Surface(BaseModel):
    surfaceId: Literal["ask"] = "ask"
    catalogId: str = ASK_CATALOG


class CreateSurface(BaseModel):
    version: str = A2UI_VERSION
    createSurface: Surface = Field(default_factory=Surface)


class Layout(BaseModel):
    surfaceId: Literal["ask"] = "ask"
    components: list[Component]


class UpdateComponents(BaseModel):
    version: str = A2UI_VERSION
    updateComponents: Layout


class AskResponse(BaseModel):
    """Plain answer plus a bounded native catalog surface and its selected evidence."""

    answer: str
    kind: Literal["text", "structured", "generative"] = "text"
    answer_contains_spoilers: bool = False
    as_of: datetime = Field(default_factory=lambda: datetime.now(UTC))
    data: dict[str, Card] = Field(default_factory=dict)
    messages: list[CreateSurface | UpdateComponents] = Field(default_factory=list)
    tools_used: list[dict] | None = None
    model: str | None = None
