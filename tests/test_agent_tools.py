from datetime import date
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import pytest
from pydantic_core import to_jsonable_python
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.agent.evidence import Evidence, enrich_teams
from app.agent.match_cards import match_cards
from app.agent.toolset import (
    AskDeps,
    get_event,
    get_rankings,
    get_standings,
    get_team,
    match_details,
    match_players,
    predict_match,
    team_record,
)
from app.constants import Circuit
from app.core import connections
from app.core.config import settings
from app.db.migrations import upgrade_to_head
from app.db.models import EventRecord, MapRecord, MatchRecord, Team
from app.schemas.ask_cards import Event, HeadToHead, Match, PlayerStats, Rankings, Roster, Standings
from tests.eval.world import FakeCache, eval_world

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.mark.asyncio
async def test_player_scoreboard_keeps_player_team_and_event_links(http_response):
    response = http_response("https://www.vlr.gg/12345", (FIXTURES / "match_12345.html").read_bytes())
    redis = AsyncMock()
    redis.get.return_value = None
    with patch("httpx2.AsyncClient.get", return_value=response):
        result = await match_players(Mock(deps=AskDeps(redis=redis)), "12345")

    assert result["event"]["id"] == "2283"
    assert [(side["id"], side["score"]) for side in result["teams"]] == [("1", 2), ("2", 1)]
    assert result["teams"][0]["img"].endswith("/img/team1.png")
    player = result["maps"][0]["players"][0]
    assert (player["id"], player["name"], player["kills"]) == ("2114", "Kinguyen", 29)

    # A broken player link must not cost the other players their lineup or scoreboard.
    player["team"] = " team a "
    result["maps"][0]["players"].append({**player, "id": "tbd", "name": "Unlinked"})
    result["maps"][1]["scores"] = {"Team A": 13, "Team B": None}
    evidence = Evidence()
    evidence.capture("match_players", {"match_id": "12345"}, result)
    stats = next(card for card in evidence.cards.values() if isinstance(card, PlayerStats) and not card.player)
    assert stats.rows[0].player and (stats.rows[0].player.id, stats.rows[0].kills) == ("2114", 29)
    assert all(row.player is None or row.player.id != "tbd" for row in stats.rows)
    game = next(card for card in evidence.cards.values() if isinstance(card, Match))
    assert [(row.name, row.left, row.right) for row in game.maps] == [("Lotus", 13, 10)]
    individual = next(card for card in evidence.cards.values() if isinstance(card, PlayerStats) and card.player)
    assert individual.team and individual.team.id == "1"
    assert any(
        member.id == "2114" for card in evidence.cards.values() if isinstance(card, Roster) for member in card.players
    )


@pytest.mark.asyncio
async def test_cached_match_enriches_team_links_and_logos_in_score_order(http_response, monkeypatch):
    monkeypatch.setattr(settings, "ENABLE_CACHE", True)
    redis = AsyncMock(wraps=FakeCache({}))
    response = http_response("https://www.vlr.gg/12345", (FIXTURES / "match_12345.html").read_bytes())
    with patch("httpx2.AsyncClient.get", return_value=response):
        result = await match_players(Mock(deps=AskDeps(redis=redis)), "12345")
    (card,) = match_cards("match_players", {"match_id": "12345"}, result)
    assert isinstance(card, Match)
    card.team1, card.team2 = card.team2, card.team1
    card.team1.id = card.team1.img = card.team2.img = None
    await enrich_teams({"r1": card}, redis)
    assert (card.team1.id, card.team1.score) == ("2", 1)
    assert (card.team2.id, card.team2.score) == ("1", 2)
    assert card.team1.img and card.team1.img.endswith("/img/team2.png")
    assert card.team2.img and card.team2.img.endswith("/img/team1.png")


@pytest.mark.asyncio
async def test_event_standings_link_only_identified_teams(http_get):
    pages = {
        "https://www.vlr.gg/event/2863": (FIXTURES / "event_2863.html").read_bytes(),
        "https://www.vlr.gg/event/2863/vct-2026-emea-stage-1/group-stage": (
            FIXTURES / "event_2863_group_stage.html"
        ).read_bytes(),
    }
    with patch("httpx2.AsyncClient.get", side_effect=http_get(pages)):
        result = await get_event(Mock(deps=AskDeps(redis=None)), "2863")

    assert result["placements"][0]["team_id"] == "1001"
    teams = {row["team"]: row["team_id"] for row in result["standings"]}
    assert teams["FUT Esports"] == "1184"
    assert teams["Natus Vincere"] is None

    # Scraped metadata can be blank, and one invalid row must not hide the event or other teams.
    result.update(subtitle="", location="  ")
    result["standings"].insert(0, {**result["standings"][0], "team": ""})
    evidence = Evidence()
    evidence.capture("get_event", {"id": "2863"}, result)
    event = next(card for card in evidence.cards.values() if isinstance(card, Event))
    assert event.subtitle is None and event.location is None
    assert {
        row.team.name: row.team.id
        for card in evidence.cards.values()
        if isinstance(card, Standings)
        for row in card.rows
    } == teams


@pytest.mark.asyncio
async def test_current_roster_only_lists_players():
    async with eval_world():
        evidence = Evidence()
        evidence.capture("get_team", {"id": "624"}, await get_team("624"))
    roster = next(card for card in evidence.cards.values() if isinstance(card, Roster))
    assert {member.name for member in roster.players} == {"invy", "f0rsakeN", "something", "primmie", "PatMen"}


@pytest.mark.asyncio
async def test_tables_retain_teams_beyond_the_top_ten():
    async with eval_world():
        evidence = Evidence()
        evidence.capture("get_standings", {"year": 2026}, await get_standings(2026))
        evidence.capture("get_rankings", {"limit": 12}, await get_rankings(limit=12))
    tables = [card for card in evidence.cards.values() if isinstance(card, Standings)]
    assert len(tables) == 4 and all(len(table.rows) == 12 for table in tables)
    ranking = next(card for card in evidence.cards.values() if isinstance(card, Rankings))
    assert len(ranking.rows) == 12 and ranking.rows[-1].rank == 12


@pytest.mark.asyncio
async def test_prediction_labels_only_rated_series_and_requires_distinct_teams():
    async with eval_world():
        assert "error" in await predict_match("624", "624")
        result = await predict_match("624", "2059")
    (card,) = match_cards("predict_match", {}, result)
    assert isinstance(card, HeadToHead) and card.probability == 0.467
    assert "rated" in card.scope.casefold()


def _match(match_id: str, played_on: date, team_a_id: str, team_b_id: str, scores: tuple[int, int] | None):
    return MatchRecord(
        id=match_id,
        event_id="10",
        stage="Playoffs: Grand Final",
        played_on=played_on,
        team_a_id=team_a_id,
        team_b_id=team_b_id,
        team_a_score=scores[0] if scores else None,
        team_b_score=scores[1] if scores else None,
        patch=None,
        source="test",
        ingested_at=0,
    )


@pytest.mark.asyncio
async def test_team_record_counts_filtered_series_and_maps_from_the_teams_side(monkeypatch, make_database):
    # Regression: a series the team is listed second in must not be read with the scores swapped.
    database_url = make_database()
    await upgrade_to_head(database_url)
    engine = create_async_engine(database_url)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(connections, "subscription_sessions", sessions)
    async with sessions.begin() as session:
        session.add(EventRecord(id="10", name="Valorant Masters Test 2026", circuit=Circuit.VCT))
        # An older event with the exact title must not hide the requested season.
        session.add(EventRecord(id="11", name="Masters 2026", circuit=Circuit.VCT))
        session.add_all(
            Team(id=team_id, name=name, source="test", first_seen_at=0, last_fetched_at=0)
            for team_id, name in (("1", "Subject"), ("2", "Rival"), ("3", "Other"))
        )
        await session.flush()
        session.add_all(
            [
                _match("100", date(2026, 3, 1), "1", "2", (2, 1)),
                _match("101", date(2026, 6, 1), "2", "1", (2, 0)),
                _match("102", date(2026, 7, 1), "2", "1", None),
                _match("103", date(2026, 8, 1), "1", "3", (2, 0)),
                _match("104", date(2025, 8, 1), "1", "2", (2, 0)),
            ]
        )
        await session.flush()
        session.add_all(
            [
                MapRecord(match_id="100", map_index=0, name="Lotus", team_a_score=13, team_b_score=5),
                MapRecord(match_id="101", map_index=0, name="Lotus", team_a_score=13, team_b_score=11),
                MapRecord(match_id="103", map_index=0, name="Lotus", team_a_score=13, team_b_score=2),
            ]
        )

    result = await team_record(
        team_id="1", opponent_id="2", event="masters 2026", stage="grand final", date_from="2026-01-01", limit=1
    )
    # Regression: a model sends "" for an optional argument it does not use.
    unfiltered = await team_record(team_id="1", opponent_id="", event="", stage="", date_from="")
    details = await match_details(match_id="101")
    await engine.dispose()

    assert result.series.model_dump() == {"played": 3, "won": 1, "lost": 1, "unscored": 1}
    assert [tally.model_dump() for tally in result.maps] == [
        {"map": "Lotus", "played": 2, "won": 1, "lost": 1, "unscored": 0}
    ]
    assert [(row.match_id, row.opponent, row.score, row.opponent_score) for row in result.matches] == [
        ("102", "Rival", None, None)
    ]
    assert unfiltered.series.played == 5
    # Map scores stay in the series' own team order, which here lists the subject second.
    assert (details["team_a"], details["team_b"], details["team_a_score"]) == ("Rival", "Subject", 2)
    assert details["maps"] == [{"number": 1, "map": "Lotus", "team_a_score": 13, "team_b_score": 11}]

    history, forfeit = match_cards("team_record", {"event": "masters 2026"}, result.model_dump(mode="json"))
    assert isinstance(history, HeadToHead) and history.matches == [forfeit]
    assert (history.left.id, history.right.id, history.played, history.unscored) == ("1", "2", 3, 1)
    (card,) = match_cards("match_details", {"match_id": "101"}, to_jsonable_python(details))
    assert isinstance(card, Match)
    assert (card.event.id, card.team1.id, card.team1.score, card.team2.id, card.team2.score) == ("10", "2", 2, "1", 0)
