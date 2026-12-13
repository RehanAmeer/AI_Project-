import sqlite3
import tempfile
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from backend.phase4 import (
    pairwise_probabilities,
    reconcile_predictions,
    simulate_best_of_series,
    simulate_round_robin_knockout,
)
from backend.prediction import predict_probabilities


def fake_predictor(team1, team2, venue, date, toss_winner, toss_decision):
    team1_bias = 0.55
    if toss_winner == team1:
        team1_bias += 0.02
    if toss_winner == team2:
        team1_bias -= 0.02
    return {
        "team1_probability": team1_bias * 100,
        "feature_values": {},
        "contributions": {},
    }


def test_pairwise_matrix_is_square_and_symmetric_probabilities() -> None:
    teams, matrix = pairwise_probabilities(
        ["India", "Australia", "England", "Pakistan"],
        fake_predictor,
        predict_probabilities,
    )
    assert len(teams) == 4
    assert matrix.shape == (4, 4)
    for index in range(4):
        assert matrix[index, index] == 1.0
        for team_index in range(4):
            assert 0.0 <= matrix[index, team_index] <= 1.0
            if index != team_index:
                assert abs(
                    matrix[index, team_index]
                    + matrix[team_index, index]
                    - 1.0
                ) < 1e-9


def test_round_robin_simulation_percentages_are_bounded() -> None:
    teams = ["India", "Australia", "England", "Pakistan"]
    matrix = pairwise_probabilities(
        teams,
        fake_predictor,
        predict_probabilities,
    )[1]
    result = simulate_round_robin_knockout(teams, matrix, 100)
    assert result["n_sims"] == 100
    assert sum(result["title_percentages"].values()) > 99.0
    assert sum(result["title_percentages"].values()) < 101.0
    assert all(
        0.0 <= percentage <= 100.0
        for percentage in result["semi_final_percentages"].values()
    )


def test_best_of_series_respects_two_team_limit() -> None:
    teams = ["India", "Australia"]
    matrix = pairwise_probabilities(
        teams,
        fake_predictor,
        predict_probabilities,
    )[1]
    result = simulate_best_of_series(teams, matrix, 3, 100)
    assert result["n_sims"] == 100
    assert abs(sum(result["title_percentages"].values()) - 100.0) < 0.01


def test_prediction_reconciliation_matches_cached_results() -> None:
    with tempfile.TemporaryDirectory() as directory:
        database = Path(directory) / "phase4.sqlite"
        with closing(sqlite3.connect(database)) as connection:
            connection.execute(
                "CREATE TABLE predictions ("
                "match_id TEXT PRIMARY KEY, team1 TEXT, team2 TEXT, "
                "start_time TEXT, p_team1 REAL, predicted_winner TEXT, "
                "created_at TEXT, actual_winner TEXT, correct INTEGER)"
            )
            connection.execute(
                "INSERT INTO predictions "
                "(match_id, team1, team2, start_time, p_team1, predicted_winner, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    "fixture-1",
                    "India",
                    "Australia",
                    "2026-12-13T10:00:00+00:00",
                    0.6,
                    "India",
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            connection.commit()
        reconciled = reconcile_predictions(
            database,
            [
                {
                    "team1": "India",
                    "team2": "Australia",
                    "start_time_iso": "2026-12-13T10:00:00+00:00",
                    "winner": "India",
                }
            ],
        )
        assert reconciled[0]["actual_winner"] == "India"
        assert reconciled[0]["correct"] == 1
