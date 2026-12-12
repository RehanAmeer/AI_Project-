import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from typing import Any

from backend.build_data import ANALYTICS_DB_PATH
from backend.teams import FULL_MEMBERS, canonical_team


_WICKET_NOT_CREDITED = {
    "hit the ball twice",
    "obstructing the field",
    "retired hurt",
    "retired out",
    "run out",
    "timed out",
}
_PHASES = {
    "powerplay": (1, 6),
    "middle": (7, 15),
    "death": (16, 20),
}


def _connection(database_path: Path) -> sqlite3.Connection:
    path = Path(database_path)
    if not path.is_file():
        raise FileNotFoundError(
            "Analytics database is missing; run python -m backend.build_data."
        )
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    return connection


def _team(name: str) -> str:
    canonical = canonical_team(name)
    if canonical is None:
        raise ValueError(f"Unknown ICC Full Member team: {name}")
    return canonical


def _win_rate(rows: list[sqlite3.Row], team: str) -> float | None:
    decided = [
        row
        for row in rows
        if row["winner"] is not None
        or str(row["outcome_result"] or "").casefold() in {"tie", "draw"}
    ]
    if not decided:
        return None
    wins = sum(row["winner"] == team for row in decided)
    ties = sum(
        row["winner"] is None
        and str(row["outcome_result"] or "").casefold() in {"tie", "draw"}
        for row in decided
    )
    return round((wins + ties / 2) / len(decided) * 100, 1)


def _form(rows: list[sqlite3.Row], team: str, limit: int) -> str:
    form = []
    for row in rows[:limit]:
        if row["winner"] == team:
            form.append("W")
        elif row["winner"] is not None:
            form.append("L")
        elif str(row["outcome_result"] or "").casefold() in {"tie", "draw"}:
            form.append("T")
        else:
            form.append("-")
    return "".join(form)


def _team_score(row: sqlite3.Row, team: str) -> int | None:
    return row["team1_score"] if row["team1"] == team else row["team2_score"]


def _team_stats(
    connection: sqlite3.Connection,
    team: str,
) -> dict[str, Any]:
    rows = connection.execute(
        "SELECT match_id, date, team1, team2, team1_score, team2_score, "
        "winner, outcome_result, venue "
        "FROM matches WHERE team1 = ? OR team2 = ? "
        "ORDER BY date DESC, CAST(match_id AS INTEGER) DESC, match_id DESC",
        (team, team),
    ).fetchall()
    rating = connection.execute(
        "SELECT rating_after FROM elo_history WHERE team = ? "
        "ORDER BY date DESC, CAST(match_id AS INTEGER) DESC, match_id DESC "
        "LIMIT 1",
        (team,),
    ).fetchone()
    scores = [_team_score(row, team) for row in rows]
    scores = [score for score in scores if score is not None]
    matches = [
        {
            "match_id": row["match_id"],
            "date": row["date"],
            "opponent": row["team2"] if row["team1"] == team else row["team1"],
            "team_score": _team_score(row, team),
            "opponent_score": _team_score(
                row,
                row["team2"] if row["team1"] == team else row["team1"],
            ),
            "venue": row["venue"],
            "winner": row["winner"],
            "result": row["outcome_result"],
        }
        for row in rows[:10]
    ]
    return {
        "name": team,
        "matches_played": len(rows),
        "current_elo": float(rating["rating_after"]) if rating else 1500.0,
        "form_last_5": _form(rows, team, 5),
        "form_last_10": _form(rows, team, 10),
        "win_percentage": _win_rate(rows, team),
        "average_score": round(sum(scores) / len(scores), 1) if scores else None,
        "recent_matches": matches,
        "_rows": rows,
    }


def compare_teams(
    team1_name: str,
    team2_name: str,
    database_path: Path = ANALYTICS_DB_PATH,
) -> dict[str, Any]:
    team1 = _team(team1_name)
    team2 = _team(team2_name)
    if team1 == team2:
        raise ValueError("Choose two different ICC Full Member teams.")

    with closing(_connection(database_path)) as connection:
        first = _team_stats(connection, team1)
        second = _team_stats(connection, team2)
        meetings = connection.execute(
            "SELECT match_id, date, team1, team2, team1_score, team2_score, "
            "first_innings_team, winner, outcome_result, venue "
            "FROM matches WHERE (team1 = ? AND team2 = ?) "
            "OR (team1 = ? AND team2 = ?) "
            "ORDER BY date DESC, CAST(match_id AS INTEGER) DESC, match_id DESC",
            (team1, team2, team2, team1),
        ).fetchall()
        history: dict[str, list[dict[str, Any]]] = {}
        for team in (team1, team2):
            entries = connection.execute(
                "SELECT date, rating_after FROM elo_history "
                "WHERE team = ? ORDER BY date, CAST(match_id AS INTEGER), match_id",
                (team,),
            ).fetchall()
            history[team] = [
                {"date": entry["date"], "rating": entry["rating_after"]}
                for entry in entries
            ]

    h2h = {
        "team1_wins": sum(row["winner"] == team1 for row in meetings),
        "team2_wins": sum(row["winner"] == team2 for row in meetings),
        "last_5": [
            {
                "match_id": row["match_id"],
                "date": row["date"],
                "team1": row["team1"],
                "team2": row["team2"],
                "team1_score": row["team1_score"],
                "team2_score": row["team2_score"],
                "first_innings_team": row["first_innings_team"],
                "winner": row["winner"],
                "result": row["outcome_result"],
                "venue": row["venue"],
            }
            for row in meetings[:5]
        ],
    }
    return {
        "team1": {key: value for key, value in first.items() if key != "_rows"},
        "team2": {key: value for key, value in second.items() if key != "_rows"},
        "head_to_head": h2h,
        "elo_history": history,
        "recent_matches": {
            team1: first["recent_matches"],
            team2: second["recent_matches"],
        },
    }


def search_players(
    query: str,
    database_path: Path = ANALYTICS_DB_PATH,
    limit: int = 20,
) -> list[dict[str, str]]:
    search = query.strip()
    with closing(_connection(database_path)) as connection:
        if not search:
            return []
        rows = connection.execute(
            "SELECT id, name, team FROM players "
            "WHERE team IN ({}) AND name LIKE ? COLLATE NOCASE "
            "ORDER BY name COLLATE NOCASE, team LIMIT ?".format(
                ",".join("?" for _ in FULL_MEMBERS)
            ),
            (*FULL_MEMBERS, f"%{search}%", limit),
        ).fetchall()
    return [
        {"id": row["id"], "name": row["name"], "team": row["team"]}
        for row in rows
    ]


def _extras(row: sqlite3.Row) -> set[str]:
    return {
        value.strip().casefold()
        for value in str(row["extras_type"] or "").split(",")
        if value.strip()
    }


def _wicket_events(row: sqlite3.Row) -> list[tuple[str, str]]:
    kinds = str(row["wicket_kind"] or "").split("; ")
    players_out = str(row["player_out"] or "").split("; ")
    return [
        (kind.strip().casefold(), player.strip())
        for kind, player in zip(kinds, players_out)
        if kind.strip()
    ]


def _summary_average(runs: int, dismissals: int) -> float | None:
    return round(runs / dismissals, 2) if dismissals else None


def _batting_innings(
    rows: list[sqlite3.Row],
    player_id: str,
    player_name: str,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int], dict[str, Any]] = {}
    for row in rows:
        if row["batter_id"] != player_id:
            continue
        key = (row["match_id"], row["innings_no"])
        entry = grouped.setdefault(
            key,
            {
                "match_id": row["match_id"],
                "date": row["date"],
                "opponent": row["bowling_team"],
                "venue": row["venue"],
                "runs": 0,
                "balls_faced": 0,
                "dismissals": 0,
                "phase": {
                    name: {"runs": 0, "balls": 0}
                    for name in _PHASES
                },
            },
        )
        runs = int(row["runs_batter"])
        entry["runs"] += runs
        extras = _extras(row)
        faced_ball = "wides" not in extras
        entry["balls_faced"] += faced_ball
        phase = next(
            (
                name
                for name, (start, end) in _PHASES.items()
                if start <= row["over"] <= end
            ),
            None,
        )
        if phase:
            entry["phase"][phase]["runs"] += runs
            entry["phase"][phase]["balls"] += faced_ball
        entry["dismissals"] += (
            player_name in str(row["player_out"] or "").split("; ")
        )
    return sorted(
        grouped.values(),
        key=lambda item: (item["date"], item["match_id"]),
        reverse=True,
    )


def _bowling_innings(
    rows: list[sqlite3.Row],
    player_id: str,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int], dict[str, Any]] = {}
    for row in rows:
        if row["bowler_id"] != player_id:
            continue
        key = (row["match_id"], row["innings_no"])
        entry = grouped.setdefault(
            key,
            {
                "match_id": row["match_id"],
                "date": row["date"],
                "opponent": row["batting_team"],
                "venue": row["venue"],
                "runs_conceded": 0,
                "legal_balls": 0,
                "wickets": 0,
                "phase": {
                    name: {"runs": 0, "balls": 0}
                    for name in _PHASES
                },
            },
        )
        extras = _extras(row)
        legal_ball = not ({"wides", "noballs"} & extras)
        conceded = int(row["runs_batter"]) + (
            int(row["runs_extras"])
            if {"wides", "noballs"} & extras
            else 0
        )
        entry["runs_conceded"] += conceded
        entry["legal_balls"] += legal_ball
        entry["wickets"] += sum(
            kind not in _WICKET_NOT_CREDITED for kind, _ in _wicket_events(row)
        )
        phase = next(
            (
                name
                for name, (start, end) in _PHASES.items()
                if start <= row["over"] <= end
            ),
            None,
        )
        if phase:
            entry["phase"][phase]["runs"] += conceded
            entry["phase"][phase]["balls"] += legal_ball
    return sorted(
        grouped.values(),
        key=lambda item: (item["date"], item["match_id"]),
        reverse=True,
    )


def _rate(runs: int, balls: int) -> float | None:
    return round(runs * 100 / balls, 2) if balls else None


def _economy(runs: int, balls: int) -> float | None:
    return round(runs * 6 / balls, 2) if balls else None


def _group_performance(
    batting: list[dict[str, Any]],
    bowling: list[dict[str, Any]],
    key: str,
) -> list[dict[str, Any]]:
    names = {
        innings[key]
        for innings in (*batting, *bowling)
        if innings.get(key)
    }
    result = []
    for name in sorted(names, key=str.casefold):
        bat_rows = [innings for innings in batting if innings[key] == name]
        bowl_rows = [innings for innings in bowling if innings[key] == name]
        runs = sum(innings["runs"] for innings in bat_rows)
        dismissals = sum(innings["dismissals"] for innings in bat_rows)
        wickets = sum(innings["wickets"] for innings in bowl_rows)
        balls = sum(innings["legal_balls"] for innings in bowl_rows)
        conceded = sum(innings["runs_conceded"] for innings in bowl_rows)
        result.append(
            {
                "name": name,
                "batting_innings": len(bat_rows),
                "runs": runs,
                "batting_average": _summary_average(runs, dismissals),
                "wickets": wickets,
                "bowling_economy": _economy(conceded, balls),
            }
        )
    return result


def _phase_rates(
    innings: list[dict[str, Any]],
    rate_name: str,
) -> dict[str, float | None]:
    result = {}
    for phase in _PHASES:
        runs = sum(entry["phase"][phase]["runs"] for entry in innings)
        balls = sum(entry["phase"][phase]["balls"] for entry in innings)
        result[phase] = (
            _rate(runs, balls)
            if rate_name == "strike_rate"
            else _economy(runs, balls)
        )
    return result


def player_stats(
    player_id: str,
    database_path: Path = ANALYTICS_DB_PATH,
) -> dict[str, Any] | None:
    with closing(_connection(database_path)) as connection:
        player = connection.execute(
            "SELECT id, name, team FROM players WHERE id = ? "
            "AND team IN ({})".format(",".join("?" for _ in FULL_MEMBERS)),
            (player_id, *FULL_MEMBERS),
        ).fetchone()
        if player is None:
            return None
        rows = connection.execute(
            "SELECT d.match_id, d.date, d.innings_no, d.batting_team, "
            "d.bowling_team, d.over, d.ball, d.batter_id, d.bowler_id, "
            "d.runs_batter, d.runs_extras, d.runs_total, d.extras_type, "
            "d.wicket_kind, d.player_out, m.venue "
            "FROM deliveries d JOIN matches m ON m.match_id = d.match_id "
            "WHERE d.batter_id = ? OR d.bowler_id = ? "
            "ORDER BY d.date, d.match_id, d.innings_no, d.over, d.ball",
            (player_id, player_id),
        ).fetchall()

    batting = _batting_innings(rows, player_id, player["name"])
    bowling = _bowling_innings(rows, player_id)
    batting_runs = sum(entry["runs"] for entry in batting)
    batting_balls = sum(entry["balls_faced"] for entry in batting)
    batting_dismissals = sum(entry["dismissals"] for entry in batting)
    bowling_runs = sum(entry["runs_conceded"] for entry in bowling)
    bowling_balls = sum(entry["legal_balls"] for entry in bowling)
    bowling_wickets = sum(entry["wickets"] for entry in bowling)
    best = max(
        bowling,
        key=lambda item: (item["wickets"], -item["runs_conceded"]),
        default=None,
    )
    form = [
        {
            "date": entry["date"],
            "opponent": entry["opponent"],
            "venue": entry["venue"],
            "runs": entry["runs"],
            "dismissed": bool(entry["dismissals"]),
        }
        for entry in batting[:10]
    ]
    return {
        "id": player["id"],
        "name": player["name"],
        "team": player["team"],
        "batting": {
            "matches": len({entry["match_id"] for entry in batting}),
            "innings": len(batting),
            "runs": batting_runs,
            "average": _summary_average(batting_runs, batting_dismissals),
            "strike_rate": _rate(batting_runs, batting_balls),
            "fifties": sum(50 <= entry["runs"] < 100 for entry in batting),
            "hundreds": sum(entry["runs"] >= 100 for entry in batting),
            "highest_score": max(
                (entry["runs"] for entry in batting),
                default=None,
            ),
            "phase_strike_rates": _phase_rates(batting, "strike_rate"),
        },
        "bowling": {
            "matches": len({entry["match_id"] for entry in bowling}),
            "innings": len(bowling),
            "wickets": bowling_wickets,
            "economy": _economy(bowling_runs, bowling_balls),
            "average": (
                round(bowling_runs / bowling_wickets, 2)
                if bowling_wickets
                else None
            ),
            "strike_rate": (
                round(bowling_balls / bowling_wickets, 2)
                if bowling_wickets
                else None
            ),
            "best_figures": (
                f"{best['wickets']}/{best['runs_conceded']}" if best else None
            ),
            "phase_economy": _phase_rates(bowling, "economy"),
        },
        "form_last_10_innings": form,
        "opponents": _group_performance(batting, bowling, "opponent"),
        "venues": _group_performance(batting, bowling, "venue"),
    }


def dataset_venues(database_path: Path = ANALYTICS_DB_PATH) -> list[str]:
    with closing(_connection(database_path)) as connection:
        rows = connection.execute(
            "SELECT DISTINCT venue FROM matches "
            "WHERE venue IS NOT NULL AND trim(venue) <> '' "
            "ORDER BY venue COLLATE NOCASE"
        ).fetchall()
    return [row["venue"] for row in rows]


def _match_summary(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "match_id": row["match_id"],
        "date": row["date"],
        "team1": row["team1"],
        "team2": row["team2"],
        "team1_score": row["team1_score"],
        "team2_score": row["team2_score"],
        "first_innings_team": row["first_innings_team"],
        "winner": row["winner"],
        "result": row["outcome_result"],
        "venue": row["venue"],
    }


def venue_stats(
    requested_venue: str,
    database_path: Path = ANALYTICS_DB_PATH,
) -> dict[str, Any] | None:
    venues = dataset_venues(database_path)
    if not requested_venue.strip() or not venues:
        return None
    from src.prediction_service import match_venue

    matched_venue, confidence = match_venue(requested_venue, venues)
    if matched_venue is None:
        return None

    with closing(_connection(database_path)) as connection:
        rows = connection.execute(
            "SELECT match_id, date, team1, team2, first_innings_team, "
            "team1_score, team2_score, toss_winner, toss_decision, winner, "
            "outcome_result, venue "
            "FROM matches WHERE venue = ? "
            "ORDER BY date DESC, CAST(match_id AS INTEGER) DESC, match_id DESC",
            (matched_venue,),
        ).fetchall()

    first_scores = []
    second_scores = []
    totals = []
    decided_chasing_matches = []
    decisions = []
    toss_matches = []
    for row in rows:
        first_team = row["first_innings_team"]
        if first_team:
            second_team = row["team2"] if first_team == row["team1"] else row["team1"]
            first_score = (
                row["team1_score"]
                if first_team == row["team1"]
                else row["team2_score"]
            )
            second_score = (
                row["team1_score"]
                if second_team == row["team1"]
                else row["team2_score"]
            )
            if first_score is not None:
                first_scores.append(first_score)
            if second_score is not None:
                second_scores.append(second_score)
            if row["winner"]:
                decided_chasing_matches.append(row)
        for team, opponent, score in (
            (row["team1"], row["team2"], row["team1_score"]),
            (row["team2"], row["team1"], row["team2_score"]),
        ):
            if score is not None:
                totals.append(
                    {
                        "score": score,
                        "match_id": row["match_id"],
                        "date": row["date"],
                        "team": team,
                        "opponent": opponent,
                    }
                )
        if row["toss_decision"]:
            decisions.append(row["toss_decision"])
        if row["toss_winner"] and row["winner"]:
            toss_matches.append(row)
    chasing_wins = sum(
        row["winner"] != row["first_innings_team"]
        for row in decided_chasing_matches
    )
    toss_decision_counts = {
        decision: decisions.count(decision)
        for decision in sorted(set(decisions))
    }
    return {
        "name": matched_venue,
        "requested_venue": requested_venue,
        "venue_match_confidence": confidence,
        "matches_played": len(rows),
        "average_first_innings_score": (
            round(sum(first_scores) / len(first_scores), 1)
            if first_scores
            else None
        ),
        "average_second_innings_score": (
            round(sum(second_scores) / len(second_scores), 1)
            if second_scores
            else None
        ),
        "chase_win_percentage": (
            round(chasing_wins / len(decided_chasing_matches) * 100, 1)
            if decided_chasing_matches
            else None
        ),
        "toss_decision_counts": toss_decision_counts,
        "toss_winner_win_percentage": (
            round(
                sum(row["winner"] == row["toss_winner"] for row in toss_matches)
                / len(toss_matches)
                * 100,
                1,
            )
            if toss_matches
            else None
        ),
        "highest_total": max(totals, key=lambda item: item["score"], default=None),
        "lowest_total": min(totals, key=lambda item: item["score"], default=None),
        "last_5_matches": [_match_summary(row) for row in rows[:5]],
    }
