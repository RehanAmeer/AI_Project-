import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from backend.build_data import ANALYTICS_DB_PATH
from backend.teams import FULL_MEMBERS, canonical_team


def _analytics_connection(database_path: Path) -> sqlite3.Connection:
    path = Path(database_path)
    if not path.is_file():
        raise FileNotFoundError("Analytics database is missing; run python -m backend.build_data.")
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    return connection


def pairwise_probabilities(
    teams: list[str],
    predictor: Callable[..., dict[str, Any]],
    probability_wrapper: Callable[..., dict[str, Any]],
) -> tuple[list[str], np.ndarray]:
    selected = []
    for name in teams:
        canonical = canonical_team(name)
        if canonical and canonical not in selected:
            selected.append(canonical)
    if len(selected) < 2 or len(selected) > 12:
        raise ValueError("Choose between 2 and 12 different Full Member teams.")
    matrix = np.eye(len(selected), dtype=float)
    for index, team1 in enumerate(selected):
        for team2_index in range(index + 1, len(selected)):
            team2 = selected[team2_index]
            prediction = probability_wrapper(
                predictor,
                team1,
                team2,
                None,
                "2027-01-01",
                None,
                None,
            )
            matrix[index, team2_index] = float(prediction["p_team1"])
            matrix[team2_index, index] = float(prediction["p_team2"])
    return selected, matrix


def simulate_round_robin_knockout(
    teams: list[str],
    matrix: np.ndarray,
    n_sims: int,
) -> dict[str, Any]:
    count = len(teams)
    n_sims = max(1, min(100000, int(n_sims)))
    wins = np.zeros(count, dtype=np.int64)
    finalist = np.zeros(count, dtype=np.int64)
    semifinal = np.zeros(count, dtype=np.int64)
    rng = np.random.default_rng()
    for _ in range(n_sims):
        points = np.zeros(count, dtype=np.int64)
        for team1 in range(count):
            for team2 in range(team1 + 1, count):
                outcomes = rng.random(1)
                points[team1 if outcomes[0] < matrix[team1, team2] else team2] += 1
        ranked = np.argsort(-points, kind="stable")
        top = ranked[:4]
        for index in top:
            semifinal[index] += 1
        semi_finalists = [
            (top[0], top[3]),
            (top[1], top[2]),
        ]
        finalists = []
        for first, second in semi_finalists:
            winner = first if rng.random() < matrix[first, second] else second
            finalists.append(int(winner))
        for index in finalists:
            finalist[index] += 1
        champion = finalists[0] if rng.random() < matrix[finalists[0], finalists[1]] else finalists[1]
        wins[champion] += 1
    return {
        "teams": teams,
        "n_sims": n_sims,
        "average_wins": {
            team: round(float(wins[index] / n_sims), 4)
            for index, team in enumerate(teams)
        },
        "title_percentages": {
            team: round(float(wins[index] / n_sims * 100), 2)
            for index, team in enumerate(teams)
        },
        "finalist_percentages": {
            team: round(float(finalist[index] / n_sims * 100), 2)
            for index, team in enumerate(teams)
        },
        "semi_final_percentages": {
            team: round(float(semifinal[index] / n_sims * 100), 2)
            for index, team in enumerate(teams)
        },
    }


def simulate_best_of_series(
    teams: list[str],
    matrix: np.ndarray,
    series_length: int,
    n_sims: int,
) -> dict[str, Any]:
    if len(teams) != 2:
        raise ValueError("A best-of series requires exactly two teams.")
    n_sims = max(1, min(100000, int(n_sims)))
    length = max(1, min(7, int(series_length)))
    needed = length // 2 + 1
    rng = np.random.default_rng()
    series_wins = np.zeros(2, dtype=np.int64)
    for _ in range(n_sims):
        wins = np.zeros(2, dtype=np.int64)
        while max(wins[0], wins[1]) < needed:
            winner = 0 if rng.random() < matrix[0, 1] else 1
            wins[winner] += 1
        series_wins[0 if wins[0] >= needed else 1] += 1
    return {
        "teams": teams,
        "n_sims": n_sims,
        "series_length": length,
        "title_percentages": {
            teams[index]: round(float(series_wins[index] / n_sims * 100), 2)
            for index in range(2)
        },
        "finalist_percentages": {
            teams[index]: round(float(series_wins[index] / n_sims * 100), 2)
            for index in range(2)
        },
        "semi_final_percentages": {
            teams[index]: 100.0 if len(teams) == 2 else 0.0
            for index in range(2)
        },
        "average_wins": {
            teams[index]: round(float(series_wins[index] / n_sims), 4)
            for index in range(2)
        },
    }


def create_phase4_tables(database_path: Path) -> None:
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as connection:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS backtest_predictions ("
            "match_id TEXT PRIMARY KEY, date TEXT NOT NULL, team1 TEXT NOT NULL, "
            "team2 TEXT NOT NULL, p_team1 REAL NOT NULL, predicted_winner TEXT NOT NULL, "
            "actual_winner TEXT NULL, correct INTEGER NULL, created_at TEXT NOT NULL)"
        )
        connection.execute(
            "CREATE TABLE IF NOT EXISTS tournament_cache ("
            "cache_key TEXT PRIMARY KEY, payload TEXT NOT NULL, created_at TEXT NOT NULL)"
        )
        connection.commit()


def reconcile_predictions(database_path: Path, cached_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    path = Path(database_path)
    create_phase4_tables(path)
    with closing(sqlite3.connect(path)) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            "SELECT match_id, team1, team2, start_time, p_team1, predicted_winner, "
            "created_at, actual_winner, correct FROM predictions"
        ).fetchall()
        for row in rows:
            actual = None
            start_date = str(row["start_time"])[:10]
            for result in cached_results:
                result_date = str(result.get("start_time_iso") or "")[:10]
                teams = {result.get("team1"), result.get("team2")}
                if teams == {row["team1"], row["team2"]} and (
                    not result_date or result_date == start_date
                ):
                    actual = result.get("winner") or result.get("result_text")
                    if actual not in {row["team1"], row["team2"]}:
                        actual = None
                    break
            if actual:
                correct = 1 if actual == row["predicted_winner"] else 0
                connection.execute(
                    "UPDATE predictions SET actual_winner=?, correct=? WHERE match_id=?",
                    (actual, correct, row["match_id"]),
                )
        connection.commit()
        reconciled = connection.execute(
            "SELECT match_id, team1, team2, start_time, p_team1, predicted_winner, "
            "created_at, actual_winner, correct FROM predictions "
            "ORDER BY start_time DESC"
        ).fetchall()
    return [dict(row) for row in reconciled]


def historical_backtest(
    database_path: Path,
    predictor: Callable[..., dict[str, Any]],
    probability_wrapper: Callable[..., dict[str, Any]],
) -> dict[str, Any]:
    create_phase4_tables(database_path)
    with closing(sqlite3.connect(database_path)) as connection:
        connection.row_factory = sqlite3.Row
        cached = connection.execute(
            "SELECT match_id, date, team1, team2, p_team1, predicted_winner, "
            "actual_winner, correct, created_at FROM backtest_predictions "
            "ORDER BY date DESC"
        ).fetchall()
    if len(cached) >= 100:
        return _backtest_summary([dict(row) for row in cached])

    with closing(_analytics_connection(ANALYTICS_DB_PATH)) as connection:
        rows = connection.execute(
            "SELECT match_id, date, team1, team2, team1_score, team2_score, "
            "winner, venue, toss_winner, toss_decision "
            "FROM matches WHERE winner IS NOT NULL "
            "AND team1 IN ({}) AND team2 IN ({}) "
            "ORDER BY date DESC, CAST(match_id AS INTEGER) DESC LIMIT 100".format(
                ",".join("?" for _ in FULL_MEMBERS),
                ",".join("?" for _ in FULL_MEMBERS),
            ),
            (*FULL_MEMBERS, *FULL_MEMBERS),
        ).fetchall()

    computed = []
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for row in reversed(rows):
        toss_winner = canonical_team(row["toss_winner"])
        toss_decision = row["toss_decision"]
        if toss_winner not in {row["team1"], row["team2"]}:
            toss_winner = None
            toss_decision = None
        try:
            result = probability_wrapper(
                predictor,
                row["team1"],
                row["team2"],
                row["venue"],
                row["date"],
                toss_winner,
                toss_decision,
            )
        except (ValueError, KeyError, AttributeError):
            continue
        winner = row["winner"]
        predicted = result["predicted_winner"]
        computed.append(
            {
                "match_id": row["match_id"],
                "date": row["date"],
                "team1": row["team1"],
                "team2": row["team2"],
                "p_team1": float(result["p_team1"]),
                "predicted_winner": predicted,
                "actual_winner": winner,
                "correct": 1 if predicted == winner else 0,
                "created_at": now,
            }
        )

    with closing(sqlite3.connect(database_path)) as connection:
        connection.execute("DELETE FROM backtest_predictions")
        connection.executemany(
            "INSERT INTO backtest_predictions "
            "(match_id, date, team1, team2, p_team1, predicted_winner, "
            "actual_winner, correct, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    item["match_id"],
                    item["date"],
                    item["team1"],
                    item["team2"],
                    item["p_team1"],
                    item["predicted_winner"],
                    item["actual_winner"],
                    item["correct"],
                    item["created_at"],
                )
                for item in computed
            ],
        )
        connection.commit()
    return _backtest_summary(computed)


def _backtest_summary(items: list[dict[str, Any]]) -> dict[str, Any]:
    if not items:
        return {
            "accuracy": None,
            "correct": 0,
            "total": 0,
            "streak": 0,
            "accuracy_by_month": [],
            "calibration": [],
            "results": [],
        }
    sorted_items = sorted(items, key=lambda item: item["date"], reverse=True)
    correct = sum(int(item["correct"]) for item in sorted_items)
    total = len(sorted_items)
    streak = 0
    for item in sorted_items:
        if int(item["correct"]) == 1:
            streak += 1
        else:
            break

    by_month: dict[str, list[int]] = {}
    for item in sorted_items:
        month = str(item["date"])[:7]
        by_month.setdefault(month, [])
        by_month[month].append(int(item["correct"]))
    accuracy_by_month = [
        {
            "month": month,
            "accuracy": round(sum(values) / len(values) * 100, 1),
            "correct": sum(values),
            "total": len(values),
        }
        for month, values in sorted(by_month.items())
    ]

    calibration = []
    for lower in range(0, 100, 10):
        upper = lower + 10
        bucket = []
        for item in sorted_items:
            probability = float(item["p_team1"])
            if probability * 100 >= lower and probability * 100 < upper:
                bucket.append(item)
        if bucket:
            actual_team1_wins = sum(
                item["actual_winner"] == item["team1"] for item in bucket
            )
            calibration.append(
                {
                    "bucket": f"{lower}-{upper}",
                    "predicted_probability": round(
                        sum(float(item["p_team1"]) for item in bucket)
                        / len(bucket)
                        * 100,
                        1,
                    ),
                    "actual_win_rate": round(
                        actual_team1_wins / len(bucket) * 100,
                        1,
                    ),
                    "count": len(bucket),
                }
            )

    results = [
        {
            "match_id": item["match_id"],
            "date": item["date"],
            "team1": item["team1"],
            "team2": item["team2"],
            "predicted_winner": item["predicted_winner"],
            "actual_winner": item["actual_winner"],
            "correct": bool(item["correct"]),
            "p_team1": float(item["p_team1"]),
        }
        for item in sorted_items
    ]
    return {
        "accuracy": round(correct / total * 100, 1),
        "correct": correct,
        "total": total,
        "streak": streak,
        "accuracy_by_month": accuracy_by_month,
        "calibration": calibration,
        "results": results,
    }
