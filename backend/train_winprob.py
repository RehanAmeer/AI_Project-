import json
import logging
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss

from backend.build_data import ANALYTICS_DB_PATH


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "win_prob.pkl"
METRICS_PATH = ROOT / "models" / "win_prob_metrics.json"
LOGGER = logging.getLogger("backend.train_winprob")
INNINGS_1_FEATURES = (
    "runs",
    "wickets_lost",
    "balls_left",
    "current_run_rate",
    "elo_difference",
)
INNINGS_2_FEATURES = (
    "runs_needed",
    "balls_left",
    "wickets_left",
    "required_run_rate",
    "current_run_rate",
    "elo_difference",
)
OVER_BUCKETS = ((1, 5), (6, 10), (11, 15), (16, 20))


@dataclass(frozen=True)
class StateSample:
    match_id: str
    date: str
    over: int
    features: tuple[float, ...]
    label: int


def _elo_before(
    connection: sqlite3.Connection,
    team: str,
    match_date: str,
) -> float:
    row = connection.execute(
        "SELECT rating_after FROM elo_history "
        "WHERE team = ? AND date < ? "
        "ORDER BY date DESC, CAST(match_id AS INTEGER) DESC, match_id DESC "
        "LIMIT 1",
        (team, match_date),
    ).fetchone()
    return float(row[0]) if row else 1500.0


def _legal_ball(extras_type: str | None) -> bool:
    extras = {
        value.strip().casefold()
        for value in str(extras_type or "").split(",")
    }
    return not ({"wides", "noballs"} & extras)


def _wickets_lost(wicket_kind: str | None) -> int:
    return len(
        [
            kind
            for kind in str(wicket_kind or "").split("; ")
            if kind.strip()
        ]
    )


def _run_rate(runs: int, legal_balls: int) -> float:
    return runs * 6.0 / legal_balls if legal_balls else 0.0


def _over_number(legal_balls: int) -> int:
    return min(20, max(1, (legal_balls + 5) // 6))


def _match_state_samples(
    connection: sqlite3.Connection,
    match: sqlite3.Row,
) -> tuple[list[StateSample], list[StateSample]]:
    first_team = match["first_innings_team"]
    if first_team not in {match["team1"], match["team2"]}:
        return [], []
    chase_team = match["team2"] if first_team == match["team1"] else match["team1"]
    winner = match["winner"]
    first_elo = _elo_before(connection, first_team, match["date"])
    chase_elo = _elo_before(connection, chase_team, match["date"])
    first_innings_total = (
        match["team1_score"]
        if first_team == match["team1"]
        else match["team2_score"]
    )
    if first_innings_total is None:
        return [], []
    target = int(first_innings_total) + 1
    deliveries = connection.execute(
        "SELECT innings_no, batting_team, over, runs_total, extras_type, "
        "wicket_kind FROM deliveries WHERE match_id = ? "
        "ORDER BY innings_no, over, ball",
        (match["match_id"],),
    ).fetchall()
    result: dict[int, list[StateSample]] = {1: [], 2: []}
    for innings_no, batting_team in ((1, first_team), (2, chase_team)):
        runs = 0
        wickets = 0
        legal_balls = 0
        batting_deliveries = [
            delivery
            for delivery in deliveries
            if delivery["innings_no"] == innings_no
            and delivery["batting_team"] == batting_team
        ]
        if innings_no == 2 and not batting_deliveries:
            continue
        for delivery in batting_deliveries:
            runs += int(delivery["runs_total"])
            wickets = min(10, wickets + _wickets_lost(delivery["wicket_kind"]))
            legal_balls += _legal_ball(delivery["extras_type"])
            balls_left = max(0, 120 - legal_balls)
            current_run_rate = _run_rate(runs, legal_balls)
            if innings_no == 1:
                features = (
                    float(runs),
                    float(wickets),
                    float(balls_left),
                    current_run_rate,
                    first_elo - chase_elo,
                )
                label = int(winner == first_team)
            else:
                runs_needed = max(0, target - runs)
                required_run_rate = (
                    runs_needed * 6.0 / balls_left
                    if balls_left
                    else float(runs_needed * 6)
                )
                features = (
                    float(runs_needed),
                    float(balls_left),
                    float(max(0, 10 - wickets)),
                    required_run_rate,
                    current_run_rate,
                    chase_elo - first_elo,
                )
                label = int(winner == chase_team)
            result[innings_no].append(
                StateSample(
                    match_id=match["match_id"],
                    date=match["date"],
                    over=_over_number(legal_balls),
                    features=features,
                    label=label,
                )
            )
    return result[1], result[2]


def _load_samples(database_path: Path) -> dict[str, list[StateSample]]:
    if not Path(database_path).is_file():
        raise FileNotFoundError(
            "Analytics database is missing; run python -m backend.build_data."
        )
    samples: dict[str, list[StateSample]] = {"innings_1": [], "innings_2": []}
    with closing(sqlite3.connect(database_path)) as connection:
        connection.row_factory = sqlite3.Row
        matches = connection.execute(
            "SELECT match_id, date, team1, team2, first_innings_team, "
            "team1_score, team2_score, winner FROM matches "
            "WHERE winner IS NOT NULL AND first_innings_team IS NOT NULL "
            "ORDER BY date, CAST(match_id AS INTEGER), match_id"
        ).fetchall()
        for match in matches:
            first, second = _match_state_samples(connection, match)
            samples["innings_1"].extend(first)
            samples["innings_2"].extend(second)
    return samples


def _chronological_indices(
    samples: list[StateSample],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, str]]:
    dates = sorted({sample.date for sample in samples})
    if len(dates) < 3:
        raise ValueError("At least three distinct match dates are required.")
    train_end = max(1, int(len(dates) * 0.70))
    calibration_end = max(train_end + 1, int(len(dates) * 0.85))
    calibration_end = min(calibration_end, len(dates) - 1)
    train_dates = set(dates[:train_end])
    calibration_dates = set(dates[train_end:calibration_end])
    test_dates = set(dates[calibration_end:])
    train_indices = np.array(
        [index for index, sample in enumerate(samples) if sample.date in train_dates]
    )
    calibration_indices = np.array(
        [
            index
            for index, sample in enumerate(samples)
            if sample.date in calibration_dates
        ]
    )
    test_indices = np.array(
        [index for index, sample in enumerate(samples) if sample.date in test_dates]
    )
    if not len(train_indices) or not len(calibration_indices) or not len(test_indices):
        raise ValueError("The chronological train/calibration/test split is empty.")
    split = {
        "train_end_date": dates[train_end - 1],
        "calibration_start_date": dates[train_end],
        "calibration_end_date": dates[calibration_end - 1],
        "test_start_date": dates[calibration_end],
        "test_end_date": dates[-1],
    }
    return train_indices, calibration_indices, test_indices, split


def _fit_model(
    samples: list[StateSample],
    feature_names: tuple[str, ...],
) -> tuple[CalibratedClassifierCV, np.ndarray, np.ndarray, np.ndarray, dict[str, str]]:
    labels = np.asarray([sample.label for sample in samples], dtype=int)
    features = np.asarray([sample.features for sample in samples], dtype=float)
    train, calibration, test, split = _chronological_indices(samples)
    fit_indices = np.concatenate((train, calibration))
    local_train = np.arange(len(train))
    local_calibration = np.arange(len(train), len(fit_indices))
    model = CalibratedClassifierCV(
        estimator=LogisticRegression(max_iter=1000),
        method="sigmoid",
        cv=[(local_train, local_calibration)],
    )
    model.fit(features[fit_indices], labels[fit_indices])
    return model, features[test], labels[test], test, split


def _metric_values(
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, float | int]:
    clipped = np.clip(probabilities, 1e-8, 1 - 1e-8)
    return {
        "count": int(len(labels)),
        "log_loss": float(log_loss(labels, clipped, labels=[0, 1])),
        "accuracy": float(accuracy_score(labels, clipped >= 0.5)),
    }


def _evaluate(
    model: CalibratedClassifierCV,
    samples: list[StateSample],
    test_indices: np.ndarray,
    labels: np.ndarray,
    features: np.ndarray,
) -> dict[str, Any]:
    probabilities = model.predict_proba(features)[:, 1]
    result: dict[str, Any] = {
        "overall": _metric_values(labels, probabilities),
        "over_buckets": {},
    }
    for start, end in OVER_BUCKETS:
        positions = [
            index
            for index, sample_index in enumerate(test_indices)
            if start <= samples[int(sample_index)].over <= end
        ]
        bucket_labels = labels[positions]
        bucket_probabilities = probabilities[positions]
        result["over_buckets"][f"{start}-{end}"] = (
            _metric_values(bucket_labels, bucket_probabilities)
            if len(positions)
            else {"count": 0, "log_loss": None, "accuracy": None}
        )
    return result


def train_models(
    database_path: Path = ANALYTICS_DB_PATH,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
) -> dict[str, Any]:
    samples = _load_samples(Path(database_path))
    model_path = Path(model_path)
    metrics_path = Path(metrics_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    models: dict[str, CalibratedClassifierCV] = {}
    metrics: dict[str, Any] = {
        "dataset": {"match_count": 0},
        "splits": {},
        "models": {},
    }
    match_ids = set()
    for innings_no, key, feature_names in (
        (1, "innings_1", INNINGS_1_FEATURES),
        (2, "innings_2", INNINGS_2_FEATURES),
    ):
        inning_samples = samples[key]
        match_ids.update(sample.match_id for sample in inning_samples)
        if not inning_samples:
            raise ValueError(f"No training states were available for {key}.")
        model, test_features, test_labels, test_indices, split = _fit_model(
            inning_samples,
            feature_names,
        )
        all_labels = np.asarray(
            [sample.label for sample in inning_samples],
            dtype=int,
        )
        models[key] = model
        metrics["splits"][key] = split
        metrics["models"][key] = _evaluate(
            model,
            inning_samples,
            test_indices,
            test_labels,
            test_features,
        )
        metrics["models"][key]["feature_names"] = list(feature_names)
        metrics["models"][key]["sample_count"] = len(inning_samples)
        metrics["models"][key]["positive_label_rate"] = float(all_labels.mean())
        LOGGER.info(
            "Trained %s: samples=%d log_loss=%.4f accuracy=%.4f",
            key,
            len(inning_samples),
            metrics["models"][key]["overall"]["log_loss"],
            metrics["models"][key]["overall"]["accuracy"],
        )
    metrics["dataset"]["match_count"] = len(match_ids)
    artifact = {
        "version": 1,
        "models": models,
        "features": {
            "innings_1": list(INNINGS_1_FEATURES),
            "innings_2": list(INNINGS_2_FEATURES),
        },
        "metrics_path": str(metrics_path),
    }
    joblib.dump(artifact, model_path)
    metrics_path.write_text(
        json.dumps(metrics, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return metrics


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    metrics = train_models()
    print(
        f"Saved calibrated win-probability models to {MODEL_PATH} "
        f"and metrics to {METRICS_PATH}."
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
