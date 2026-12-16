"""Derive selectable scoreboards, historical lineups, and comparisons from tool evidence."""

from collections import defaultdict
from typing import Any

from pydantic import ValidationError

from app import i18n
from app.constants import AskTool
from app.schemas.ask_cards import (
    Card,
    Comparison,
    Metric,
    MetricGroup,
    MetricKey,
    Player,
    PlayerStats,
    Ref,
    Roster,
    StatLine,
    Team,
)
from app.utils import card_rows, header_team_index

_PLAYER_METRICS: tuple[MetricKey, ...] = ("kills", "first_kills", "acs", "deaths", "assists", "adr", "kast", "rating")


def stat_cards(tool: str, args: dict, result: Any) -> list[Card]:
    """Offer only the statistics and scopes represented in a successful tool result.

    :param tool: Name of the tool that produced the evidence.
    :param args: Validated call arguments, including the match or player ID.
    :param result: JSON representation of the evidence.
    :return: Selectable cards grouped by match, player, or agent.
    """
    if not isinstance(result, dict) or result.get("error"):
        return []
    if tool == AskTool.MATCH_PLAYERS and args.get("match_id"):
        return _match_cards(args["match_id"], result)
    if tool != AskTool.GET_PLAYER or not args.get("id") or not result.get("agents"):
        return []
    player = Ref(id=args["id"], name=result.get("alias") or result["name"], img=result.get("img"))

    def agent_line(row: dict) -> StatLine:
        return StatLine(
            agent=row["name"],
            kills=row.get("k"),
            deaths=row.get("d"),
            assists=row.get("a"),
            first_kills=row.get("fk"),
            acs=row.get("acs"),
            adr=row.get("adr"),
            kast=row.get("kast"),
            rating=row.get("rating"),
        )

    # Profile filters apply only to the match history, never to the agent table.
    rows = [line for line in card_rows(result["agents"][:10], agent_line) if line.agent]
    return [PlayerStats(scope=i18n.label("ask", "by_agent"), player=player, rows=rows)] if rows else []


def _match_cards(match_id: str, result: dict) -> list[Card]:
    def side(team: dict) -> Ref:
        return Ref(id=team.get("id"), name=team["name"], img=team.get("img"), tag=team.get("tag"))

    teams = list(card_rows(result.get("teams", []), side))
    header = [(team.name, team.tag) for team in teams] if len(teams) == 2 else []
    scope = " · ".join(filter(None, (result.get("event", {}).get("series"), result.get("event", {}).get("stage"))))
    lineups: dict[int, dict[str, Ref]] = defaultdict(dict)
    per_player: dict[str, list[StatLine]] = defaultdict(list)
    players: dict[str, Ref] = {}
    cards: list[Card] = []
    for game in result.get("maps", []):
        if not isinstance(game, dict):
            continue
        name = game.get("map")
        rows = []
        for member in game.get("players") or []:
            if not isinstance(member, dict):
                continue
            try:
                player = Ref(id=member.get("id"), name=member["name"])
            except KeyError, ValidationError:
                continue
            if player.id:
                players[player.id] = player
            label = member.get("team")
            if isinstance(label, str) and (index := header_team_index(label, header)) is not None:
                lineups[index][player.id or f"name:{player.name}"] = player
            # An unplayed map can list the lineup with a blank scoreboard encoded as zeros.
            if not isinstance(name, str) or not name.strip() or not any(member.get(key) for key in _PLAYER_METRICS):
                continue
            try:
                line = StatLine(
                    player=player,
                    map=name,
                    agent=", ".join(member.get("agents", [])) or None,
                    **{key: member.get(key) for key in _PLAYER_METRICS},
                )
            except TypeError, ValidationError:
                continue
            rows.append(line)
            if player.id:
                per_player[player.id].append(line)
        if rows:
            cards.append(PlayerStats(scope=game["map"], match_id=match_id, rows=rows[:10]))
    for index, team in enumerate(teams):
        if roster := lineups.get(index):
            cards.append(Roster(team=team, match_id=match_id, players=list(roster.values())[:10]))
    for player_id, player in players.items():
        sides = [team for index, team in enumerate(teams) if player_id in lineups[index]]
        team = sides[0] if len(sides) == 1 else None
        cards.append(Player(player=player, team=team))
        if lines := per_player.get(player_id):
            cards.append(
                PlayerStats(
                    scope=scope or i18n.label("ask", "by_map"),
                    match_id=match_id,
                    player=player,
                    team=team,
                    rows=lines[:10],
                )
            )
    return cards


def comparison(left: Card, right: Card) -> Comparison | None:
    """Compare distinct subjects measured in the same scope.

    :param left: First selected card.
    :param right: Second selected card.
    :return: Metrics for both sides, or None when the evidence cannot be compared.
    """
    if isinstance(left, Team) and isinstance(right, Team):
        return _team_comparison(left, right)
    if not isinstance(left, PlayerStats) or not isinstance(right, PlayerStats):
        return None
    if left.match_id != right.match_id or left.scope != right.scope:
        return None
    if (
        not left.player
        or not right.player
        or not left.player.id
        or not right.player.id
        or left.player.id == right.player.id
    ):
        return None

    left_rows = {row.map if left.match_id else row.agent: row for row in left.rows}
    right_rows = {row.map if right.match_id else row.agent: row for row in right.rows}
    if len(left_rows) != len(left.rows) or len(right_rows) != len(right.rows):
        return None
    groups = []
    for name, a in left_rows.items():
        if not name or not (b := right_rows.get(name)):
            continue
        metrics = [
            Metric(key=key, left=x, right=y)
            for key in _PLAYER_METRICS
            if (x := getattr(a, key)) is not None and (y := getattr(b, key)) is not None
        ]
        if metrics:
            groups.append(MetricGroup(name=name, metrics=metrics))
    if not groups:
        return None
    return Comparison(
        subject="player",
        left=left.player,
        right=right.player,
        scope=left.scope,
        match_id=left.match_id,
        left_team=left.team,
        right_team=right.team,
        groups=groups[:7],
    )


def _team_comparison(left: Team, right: Team) -> Comparison | None:
    if (
        left.team.id == right.team.id
        or left.wins is None
        or left.losses is None
        or right.wins is None
        or right.losses is None
    ):
        return None
    metrics = [
        Metric(key="wins", left=left.wins, right=right.wins),
        Metric(key="losses", left=left.losses, right=right.losses),
    ]
    a, b = left.wins + left.losses, right.wins + right.losses
    if a and b:
        metrics.append(Metric(key="win_rate", left=left.wins / a, right=right.wins / b))
    return Comparison(
        subject="team",
        left=left.team,
        right=right.team,
        scope=i18n.label("ask", "ranked_series"),
        groups=[MetricGroup(name=i18n.label("ask", "record"), metrics=metrics)],
    )
