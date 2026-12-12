from collections.abc import Callable
from typing import Any


_FEATURE_LABELS = {
    "recent_form_difference": "Recent form",
    "win_percentage_difference": "Overall win rate",
    "h2h_difference": "Head-to-head",
    "venue_difference": "Venue performance",
    "toss_performance_difference": "Toss win rate",
    "toss_advantage": "Toss winner",
    "toss_decision_advantage": "Toss decision",
}


def _confidence_label(team1: float, team2: float) -> str:
    gap = abs(team1 - team2)
    if gap < 0.1:
        return "close"
    if gap < 0.25:
        return "leaning"
    return "strong"


def predict_probabilities(
    predictor: Callable[..., dict[str, Any]],
    team1: str,
    team2: str,
    venue: str | None,
    prediction_date: str,
    toss_winner: str | None,
    toss_decision: str | None,
) -> dict[str, Any]:
    if toss_winner and toss_decision:
        scenarios = [(toss_winner, toss_decision)]
        toss_assumption = "specified"
    else:
        scenarios = [
            (winner, decision)
            for winner in (team1, team2)
            for decision in ("bat", "field")
        ]
        toss_assumption = "averaged"

    predictions = [
        predictor(
            team1,
            team2,
            venue,
            prediction_date,
            scenario_winner,
            scenario_decision,
        )
        for scenario_winner, scenario_decision in scenarios
    ]
    p_team1 = sum(
        result["team1_probability"] / 100
        for result in predictions
    ) / len(predictions)
    p_team1 = min(max(float(p_team1), 0.0), 1.0)
    p_team2 = 1.0 - p_team1
    feature_names = predictions[0]["feature_values"].keys()
    feature_values = {
        feature: float(
            sum(result["feature_values"][feature] for result in predictions)
            / len(predictions)
        )
        for feature in feature_names
    }
    contributions = {
        feature: float(
            sum(result["contributions"][feature] for result in predictions)
            / len(predictions)
        )
        for feature in feature_names
    }
    factors = [
        {
            "label": _FEATURE_LABELS.get(feature, feature),
            "feature": feature,
            "value": feature_values[feature],
            "contribution": contributions[feature],
            "direction": (
                "helps_team1"
                if contributions[feature] > 0
                else "helps_team2"
                if contributions[feature] < 0
                else "neutral"
            ),
        }
        for feature in sorted(
            feature_names,
            key=lambda name: abs(contributions[name]),
            reverse=True,
        )
    ]
    predicted_winner = team1 if p_team1 >= 0.5 else team2
    return {
        "p_team1": p_team1,
        "p_team2": p_team2,
        "predicted_winner": predicted_winner,
        "confidence_label": _confidence_label(p_team1, p_team2),
        "factors": factors,
        "toss_assumption": toss_assumption,
    }
