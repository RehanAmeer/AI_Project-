
from langchain.tools import tool
from src.prediction_service import df, predict_match, team_statistics
import pandas as pd


@tool
def predict_cricket_match(
    team1: str,
    team2: str,
    venue: str,
    prediction_date: str,
    toss_winner: str,
    toss_decision: str
) -> str:
    """Predict from Men's T20I history; fixture classification is unverified.
    Requires both teams, venue, date, toss winner and toss decision."""

    try:
        result = predict_match(
            team1,
            team2,
            venue,
            prediction_date,
            toss_winner,
            toss_decision
        )

        return (
            f"Fixture classification: {result['fixture_classification'].upper()} "
            "(manual input; no official provider metadata was checked).\n"
            f"Predicted winner: {result['winner']}\n"
            f"{team1} probability: {result['team1_probability']:.2f}%\n"
            f"{team2} probability: {result['team2_probability']:.2f}%\n"
            f"Historical matches considered: {result['historical_matches']}"
        )

    except Exception as error:
        return f"Prediction error: {error}"


@tool
def compare_team_statistics(
    team1: str,
    team2: str,
    venue: str,
    prediction_date: str
) -> str:
    """Compare two teams using historical form, overall wins,
    head-to-head, venue performance and toss-winning performance."""

    history = df[df["date"] < pd.Timestamp(prediction_date)]

    if history.empty:
        return "No historical matches available for this date."

    stats1 = team_statistics(history, team1, team2, venue)
    stats2 = team_statistics(history, team2, team1, venue)

    return (
        f"{team1} statistics:\n"
        f"Recent form: {stats1['recent_form']:.2%}\n"
        f"Overall win rate: {stats1['win_percentage']:.2%}\n"
        f"Head-to-head: {stats1['h2h_percentage']:.2%}\n"
        f"Venue win rate: {stats1['venue_win_percentage']:.2%}\n\n"
        f"{team2} statistics:\n"
        f"Recent form: {stats2['recent_form']:.2%}\n"
        f"Overall win rate: {stats2['win_percentage']:.2%}\n"
        f"Head-to-head: {stats2['h2h_percentage']:.2%}\n"
        f"Venue win rate: {stats2['venue_win_percentage']:.2%}"
    )
