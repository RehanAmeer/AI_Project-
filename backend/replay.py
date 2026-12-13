import sqlite3
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from backend.build_data import ANALYTICS_DB_PATH
from backend.teams import canonical_team
from backend.train_winprob import MODEL_PATH


def _connection(database_path: Path) -> sqlite3.Connection:
    path = Path(database_path)
    if not path.is_file():
        raise FileNotFoundError(
            "Analytics database is missing; run python -m backend.build_data."
        )
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    return connection


@lru_cache(maxsize=4)
def _load_models(model_path: Path) -> dict[str, Any]:
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(
            "Win-probability models are missing; run python -m backend.train_winprob."
        )
    artifact = joblib.load(path)
    if (
        not isinstance(artifact, dict)
        or not isinstance(artifact.get("models"), dict)
        or not {"innings_1", "innings_2"}.issubset(artifact["models"])
    ):
        raise ValueError("The saved win-probability model artifact is invalid.")
    return artifact


def _legal_ball(extras_type: str | None) -> bool:
    extras = {
        value.strip().casefold()
        for value in str(extras_type or "").split(",")
    }
    return not ({"wides", "noballs"} & extras)


def _wicket_events(
    wicket_kind: str | None,
    player_out: str | None,
) -> list[tuple[str, str]]:
    kinds = str(wicket_kind or "").split("; ")
    players = str(player_out or "").split("; ")
    return [
        (kind.strip(), player.strip())
        for kind, player in zip(kinds, players)
        if kind.strip()
    ]


def _run_rate(runs: int, legal_balls: int) -> float:
    return round(runs * 6.0 / legal_balls, 2) if legal_balls else 0.0


def _model_probability(
    model: Any,
    features: tuple[float, ...],
) -> float:
    probability = float(model.predict_proba(np.asarray([features]))[0][1])
    return min(1.0, max(0.0, probability))


def replay_matches(
    team: str | None = None,
    query: str = "",
    limit: int = 20,
    database_path: Path = ANALYTICS_DB_PATH,
) -> list[dict[str, Any]]:
    clauses = []
    parameters: list[Any] = []
    if team:
        canonical = canonical_team(team)
        if canonical is None:
            raise ValueError(f"Unknown ICC Full Member team: {team}")
        clauses.append("(team1 = ? OR team2 = ?)")
        parameters.extend((canonical, canonical))
    search = query.strip()
    if search:
        pattern = f"%{search}%"
        clauses.append(
            "(match_id LIKE ? OR date LIKE ? OR team1 LIKE ? OR team2 LIKE ? "
            "OR competition LIKE ? OR venue LIKE ?)"
        )
        parameters.extend((pattern, pattern, pattern, pattern, pattern, pattern))
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    safe_limit = max(1, min(100, int(limit)))
    with closing(_connection(database_path)) as connection:
        rows = connection.execute(
            "SELECT match_id, date, team1, team2, team1_score, team2_score, "
            "winner, outcome_result, competition, venue "
            f"FROM matches {where} "
            "ORDER BY date DESC, CAST(match_id AS INTEGER) DESC, match_id DESC "
            "LIMIT ?",
            (*parameters, safe_limit),
        ).fetchall()
    return [
        {
            "match_id": row["match_id"],
            "date": row["date"],
            "team1": row["team1"],
            "team2": row["team2"],
            "team1_score": row["team1_score"],
            "team2_score": row["team2_score"],
            "winner": row["winner"],
            "result": row["outcome_result"],
            "competition": row["competition"],
            "venue": row["venue"],
        }
        for row in rows
    ]


def replay_match(
    match_id: str,
    database_path: Path = ANALYTICS_DB_PATH,
    model_path: Path = MODEL_PATH,
) -> dict[str, Any] | None:
    with closing(_connection(database_path)) as connection:
        match = connection.execute(
            "SELECT match_id, date, team1, team2, first_innings_team, "
            "team1_score, team2_score, winner, outcome_result, outcome_method, "
            "margin_type, margin_value, venue, competition "
            "FROM matches WHERE match_id = ?",
            (match_id,),
        ).fetchone()
        if match is None:
            return None
        deliveries = connection.execute(
            "SELECT innings_no, batting_team, bowling_team, batter, bowler, "
            "over, ball, "
            "runs_total, extras_type, wicket_kind, player_out "
            "FROM deliveries WHERE match_id = ? AND innings_no IN (1, 2) "
            "ORDER BY innings_no, over, ball",
            (match_id,),
        ).fetchall()

    artifact = _load_models(Path(model_path))
    models = artifact["models"]
    first_team = match["first_innings_team"]
    chase_team = match["team2"] if first_team == match["team1"] else match["team1"]
    first_total = (
        match["team1_score"]
        if first_team == match["team1"]
        else match["team2_score"]
    )
    target = int(first_total) + 1 if first_total is not None else None
    elo_by_team: dict[str, float] = {}
    with closing(_connection(database_path)) as connection:
        for team in (match["team1"], match["team2"]):
            row = connection.execute(
                "SELECT rating_after FROM elo_history "
                "WHERE team = ? AND date < ? "
                "ORDER BY date DESC, CAST(match_id AS INTEGER) DESC, match_id DESC "
                "LIMIT 1",
                (team, match["date"]),
            ).fetchone()
            elo_by_team[team] = float(row["rating_after"]) if row else 1500.0

    states: dict[int, dict[str, int]] = {
        1: {"runs": 0, "wickets": 0, "legal_balls": 0},
        2: {"runs": 0, "wickets": 0, "legal_balls": 0},
    }
    items = []
    for delivery in deliveries:
        innings_no = int(delivery["innings_no"])
        batting_team = delivery["batting_team"]
        state = states[innings_no]
        state["runs"] += int(delivery["runs_total"])
        state["wickets"] = min(
            10,
            state["wickets"]
            + len(
                _wicket_events(
                    delivery["wicket_kind"],
                    delivery["player_out"],
                )
            ),
        )
        state["legal_balls"] += _legal_ball(delivery["extras_type"])
        balls_left = max(0, 120 - state["legal_balls"])
        current_rate = _run_rate(state["runs"], state["legal_balls"])
        wicket_events = _wicket_events(
            delivery["wicket_kind"],
            delivery["player_out"],
        )
        if innings_no == 1:
            model_features = (
                float(state["runs"]),
                float(state["wickets"]),
                float(balls_left),
                current_rate,
                elo_by_team[first_team] - elo_by_team[chase_team],
            )
            batting_probability = _model_probability(
                models["innings_1"],
                model_features,
            )
        else:
            runs_needed = max(0, (target or 1) - state["runs"])
            required_rate = (
                round(runs_needed * 6.0 / balls_left, 2)
                if balls_left
                else (0.0 if runs_needed == 0 else float(runs_needed * 6))
            )
            model_features = (
                float(runs_needed),
                float(balls_left),
                float(max(0, 10 - state["wickets"])),
                float(required_rate or 0.0),
                current_rate,
                elo_by_team[chase_team] - elo_by_team[first_team],
            )
            batting_probability = _model_probability(
                models["innings_2"],
                model_features,
            )
        team1_probability = (
            batting_probability
            if batting_team == match["team1"]
            else 1.0 - batting_probability
        )
        wicket_text = ", ".join(
            f"{kind}{f' ({player} out)' if player else ''}"
            for kind, player in wicket_events
        )
        items.append(
            {
                "innings": innings_no,
                "over": int(delivery["over"]),
                "ball": int(delivery["ball"]),
                "batting_team": batting_team,
                "bowler_team": delivery["bowling_team"],
                "batter": delivery["batter"],
                "bowler": delivery["bowler"],
                "runs": int(delivery["runs_total"]),
                "cumulative_score": state["runs"],
                "wickets": state["wickets"],
                "balls_left": balls_left,
                "wickets_left": max(0, 10 - state["wickets"]),
                "run_rate": current_rate,
                "required_rate": required_rate if innings_no == 2 else None,
                "runs_needed": runs_needed if innings_no == 2 else None,
                "wicket_kind": delivery["wicket_kind"],
                "player_out": delivery["player_out"],
                "wicket_text": wicket_text,
                "is_wicket": bool(wicket_events),
                "team1_probability": min(1.0, max(0.0, team1_probability)),
            }
        )

    winner = match["winner"]
    result_text = winner or match["outcome_result"] or "Result unavailable"
    if winner and match["margin_type"] and match["margin_value"] is not None:
        margin = int(match["margin_value"])
        result_text = f"{winner} won by {margin} {match['margin_type']}"
    return {
        "match_id": match["match_id"],
        "date": match["date"],
        "team1": match["team1"],
        "team2": match["team2"],
        "team1_score": match["team1_score"],
        "team2_score": match["team2_score"],
        "first_innings_team": first_team,
        "winner": winner,
        "result": result_text,
        "venue": match["venue"],
        "competition": match["competition"],
        "items": items,
    }
