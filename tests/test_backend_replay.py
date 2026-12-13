import sqlite3
from contextlib import closing
from pathlib import Path

from backend.replay import _load_models, _model_probability, replay_match, replay_matches
from backend.train_winprob import (
    MODEL_PATH,
    StateSample,
    _chronological_indices,
)


ROOT = Path(__file__).resolve().parents[1]
DATABASE_PATH = ROOT / "data" / "analytics.sqlite"


def test_replay_probabilities_are_bounded_and_increase_with_wickets_in_hand() -> None:
    models = _load_models(MODEL_PATH)["models"]
    model = models["innings_2"]
    low_wickets = _model_probability(
        model,
        (60.0, 60.0, 2.0, 6.0, 6.0, 0.0),
    )
    high_wickets = _model_probability(
        model,
        (60.0, 60.0, 9.0, 6.0, 6.0, 0.0),
    )

    assert 0.0 <= low_wickets <= 1.0
    assert 0.0 <= high_wickets <= 1.0
    assert high_wickets > low_wickets


def test_training_split_is_chronological_without_shared_dates() -> None:
    samples = [
        StateSample(
            match_id=str(index),
            date=f"2020-{index:02d}-01",
            over=1,
            features=(float(index),),
            label=index % 2,
        )
        for index in range(1, 13)
    ]

    train, calibration, test, _ = _chronological_indices(samples)
    dates = [sample.date for sample in samples]

    assert max(dates[index] for index in train) < min(
        dates[index] for index in calibration
    )
    assert max(dates[index] for index in calibration) < min(
        dates[index] for index in test
    )


def test_replay_lists_and_details_use_local_analytics_data() -> None:
    with closing(sqlite3.connect(DATABASE_PATH)) as connection:
        row = connection.execute(
            "SELECT match_id, team1 FROM matches "
            "WHERE winner IS NOT NULL AND team1_score IS NOT NULL "
            "ORDER BY date DESC, CAST(match_id AS INTEGER) DESC LIMIT 1"
        ).fetchone()
    assert row is not None

    listing = replay_matches(team=row[1], query=row[0], limit=10)
    replay = replay_match(row[0])

    assert listing
    assert listing[0]["match_id"] == row[0]
    assert replay is not None
    assert replay["items"]
    assert all(
        0.0 <= item["team1_probability"] <= 1.0
        for item in replay["items"]
    )
    assert {"batter", "bowler", "cumulative_score", "wicket_text"} <= set(
        replay["items"][0]
    )
