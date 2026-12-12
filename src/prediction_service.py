
import re
import unicodedata
from collections.abc import Sequence
from datetime import date
from difflib import SequenceMatcher
from typing import Any

import pandas as pd
import joblib

from src.match_eligibility import filter_t20_internationals

DATA_PATH = "data/processed/t20_matches_prepared.csv"
MODEL_PATH = "models/logistic_regression.pkl"
VENUE_MATCH_THRESHOLD = 0.65

df = pd.read_csv(DATA_PATH)
df = filter_t20_internationals(df)
df = df[df["gender"] == "male"].copy()
if df.empty:
    raise ValueError("No verified Men's T20I history is available.")
df["date"] = pd.to_datetime(df["date"])

model = joblib.load(MODEL_PATH)


def team_statistics(
    history: pd.DataFrame,
    team: str,
    opponent: str,
    venue: str | None,
) -> dict[str, float]:

    matches = history[
        (history["team1"] == team) |
        (history["team2"] == team)
    ].sort_values(["date", "match_id"])

    recent = matches.tail(5)

    recent_form = (
        (recent["winner"] == team).mean()
        if len(recent) else 0
    )

    overall = (
        (matches["winner"] == team).mean()
        if len(matches) else 0
    )

    h2h = history[
        (
            (history["team1"] == team) &
            (history["team2"] == opponent)
        ) |
        (
            (history["team1"] == opponent) &
            (history["team2"] == team)
        )
    ]

    h2h_rate = (
        (h2h["winner"] == team).mean()
        if len(h2h) else 0
    )

    venue_matches = (
        matches[matches["venue"] == venue]
        if venue
        else matches.iloc[0:0]
    )

    venue_rate = (
        (venue_matches["winner"] == team).mean()
        if len(venue_matches) else overall
    )

    toss_matches = matches[matches["toss_winner"] == team]

    toss_rate = (
        (toss_matches["winner"] == team).mean()
        if len(toss_matches) else 0
    )

    return {
        "recent_form": recent_form,
        "win_percentage": overall,
        "h2h_percentage": h2h_rate,
        "venue_win_percentage": venue_rate,
        "toss_win_percentage": toss_rate
    }


def _venue_key(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", str(value))
    ascii_value = normalized.encode("ascii", "ignore").decode("ascii")
    return " ".join(re.findall(r"[a-z0-9]+", ascii_value.casefold()))


def match_venue(
    api_venue: str | None,
    venue_list: Sequence[str] | None = None,
) -> tuple[str | None, float]:
    if not isinstance(api_venue, str) or not api_venue.strip():
        return None, 0.0
    candidates = venue_list
    if candidates is None:
        candidates = df["venue"].dropna().astype(str).unique()
    query = _venue_key(api_venue)
    if not query:
        return None, 0.0

    best_name = None
    best_score = 0.0
    query_tokens = set(query.split())
    for candidate in candidates:
        if not isinstance(candidate, str) or not candidate.strip():
            continue
        candidate_key = _venue_key(candidate)
        if not candidate_key:
            continue
        if candidate_key == query:
            return candidate, 1.0
        candidate_tokens = set(candidate_key.split())
        shared_tokens = query_tokens & candidate_tokens
        if len(shared_tokens) < 2:
            continue
        token_score = len(shared_tokens) / len(query_tokens | candidate_tokens)
        text_score = SequenceMatcher(None, query, candidate_key).ratio()
        score = 0.55 * token_score + 0.45 * text_score
        if score > best_score:
            best_name = candidate
            best_score = score

    if best_score < VENUE_MATCH_THRESHOLD:
        return None, round(best_score, 3)
    return best_name, round(best_score, 3)


def venue_options() -> list[str]:
    return sorted(df["venue"].dropna().astype(str).unique().tolist())


def predict_match_with_features(
    team1: str,
    team2: str,
    venue: str | None,
    prediction_date: str | date | pd.Timestamp,
    toss_winner: str,
    toss_decision: str,
) -> dict[str, Any]:
    prediction_timestamp = pd.Timestamp(prediction_date)
    history = df[df["date"] < prediction_timestamp]
    if history.empty:
        if len(df) and prediction_timestamp > df["date"].max():
            history = df.copy()
        else:
            raise ValueError("No historical matches available.")

    if history.empty:
        raise ValueError("No historical matches available.")

    stats1 = team_statistics(history, team1, team2, venue)
    stats2 = team_statistics(history, team2, team1, venue)

    toss_advantage = 1 if toss_winner == team1 else -1
    decision_value = 1 if toss_decision == "bat" else -1

    feature_values = {
        "recent_form_difference":
            stats1["recent_form"] - stats2["recent_form"],

        "win_percentage_difference":
            stats1["win_percentage"] - stats2["win_percentage"],

        "h2h_difference":
            stats1["h2h_percentage"] - stats2["h2h_percentage"],

        "venue_difference":
            stats1["venue_win_percentage"] - stats2["venue_win_percentage"],

        "toss_performance_difference":
            stats1["toss_win_percentage"] - stats2["toss_win_percentage"],

        "toss_advantage": toss_advantage,

        "toss_decision_advantage":
            toss_advantage * decision_value
    }
    features = pd.DataFrame(
        [feature_values],
        columns=model.feature_names_in_,
    )

    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]

    probability_map = dict(zip(model.classes_, probabilities))

    team1_probability = float(probability_map[1]) * 100
    team2_probability = float(probability_map[0]) * 100
    coefficients = dict(
        zip(model.feature_names_in_, model.coef_[0])
    )
    contributions = {
        feature: float(coefficients[feature] * value)
        for feature, value in feature_values.items()
    }

    winner = team1 if prediction == 1 else team2

    return {
        "fixture_classification": "unverified",
        "winner": winner,
        "team1_probability": team1_probability,
        "team2_probability": team2_probability,
        "historical_matches": len(history),
        "feature_values": feature_values,
        "contributions": contributions,
    }


def predict_match(
    team1: str,
    team2: str,
    venue: str | None,
    prediction_date: str | date | pd.Timestamp,
    toss_winner: str,
    toss_decision: str,
) -> dict[str, Any]:
    result = predict_match_with_features(
        team1,
        team2,
        venue,
        prediction_date,
        toss_winner,
        toss_decision,
    )
    return {
        key: result[key]
        for key in (
            "fixture_classification",
            "winner",
            "team1_probability",
            "team2_probability",
            "historical_matches",
        )
    }
