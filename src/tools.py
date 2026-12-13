
import logging

from langchain.tools import tool
from src.prediction_service import df, predict_match, team_statistics
import pandas as pd

logger = logging.getLogger("cricintel.agent.tools")


def _tool_error(label: str, error: Exception) -> str:
    logger.warning("Agent tool %s failed: %s", label, type(error).__name__)
    return f"{label} is unavailable due to a processing error."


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
        return _tool_error("Prediction", error)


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


def _short_json(value):
    import json

    text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return text if len(text) <= 3000 else text[:3000] + "..."


@tool("get_team_elo", description="Return Elo, matches and win rate for a Full Member team.")
def get_team_elo(team: str) -> str:
    try:
        from backend.analytics import compare_teams

        other = "Australia" if team != "Australia" else "India"
        payload = compare_teams(team, other)
        item = payload["team1"] if payload["team1"]["name"] == team else payload["team2"]
        return f"{team}: Elo {item['current_elo']:.0f}, matches {item['matches_played']}, win rate {item['win_percentage']}%"
    except Exception as error:
        return _tool_error("Team Elo", error)


@tool("get_team_comparison", description="Compare Elo, form, win rate and head-to-head for two teams.")
def get_team_comparison(team1: str, team2: str) -> str:
    try:
        from backend.analytics import compare_teams

        payload = compare_teams(team1, team2)
        first = payload["team1"]
        second = payload["team2"]
        return (
            f"{first['name']} vs {second['name']}: "
            f"{first['name']} Elo {first['current_elo']:.0f}, form {first['form_last_5']}, "
            f"win rate {first['win_percentage']}%; "
            f"{second['name']} Elo {second['current_elo']:.0f}, form {second['form_last_5']}, "
            f"win rate {second['win_percentage']}%; "
            f"Head-to-head wins {payload['head_to_head']['team1_wins']}-{payload['head_to_head']['team2_wins']}."
        )
    except Exception as error:
        return _tool_error("Team comparison", error)


@tool("get_player_stats", description="Return local batting and bowling stats for a dataset player ID.")
def get_player_stats(player_id: str) -> str:
    try:
        from backend.analytics import player_stats

        payload = player_stats(player_id)
        if payload is None:
            return "Player not found in the Full Member dataset."
        batting = payload["batting"]
        bowling = payload["bowling"]
        return (
            f"{payload['name']} ({payload['team']}): runs {batting['runs']}, "
            f"batting average {batting['average']}, strike rate {batting['strike_rate']}, "
            f"50s {batting['fifties']}, 100s {batting['hundreds']}; "
            f"wickets {bowling['wickets']}, economy {bowling['economy']}, "
            f"bowling average {bowling['average']}."
        )
    except Exception as error:
        return _tool_error("Player stats", error)


@tool("get_venue_stats", description="Return local match and chase statistics for a venue.")
def get_venue_stats(venue: str) -> str:
    try:
        from backend.analytics import venue_stats

        payload = venue_stats(venue)
        if payload is None:
            return "Venue not found in the local dataset."
        return (
            f"{payload['name']}: {payload['matches_played']} matches, "
            f"average first innings {payload['average_first_innings_score']}, "
            f"average second innings {payload['average_second_innings_score']}, "
            f"chase win rate {payload['chase_win_percentage']}%, "
            f"toss winner win rate {payload['toss_winner_win_percentage']}%."
        )
    except Exception as error:
        return _tool_error("Venue stats", error)


def _cached_feed(feed):
    from backend.main import cache

    entry = cache.get(f"feed:{feed}")
    if entry is None:
        return (
            f"No cached {feed} matches are available. "
            "Open the Live Match Center to refresh that feed."
        )
    items = entry.payload.get("items", [])
    summary = []
    for item in items[:10]:
        summary.append(
            f"{item.get('team1')} vs {item.get('team2')}: "
            f"{item.get('summary_text') or item.get('result_text') or item.get('start_time_display') or 'Status unavailable'}"
        )
    if not summary:
        return f"No {feed} matches are present in the cached feed."
    freshness = "stale cached data" if not entry.is_fresh() else "cached data"
    return f"{freshness}: " + " | ".join(summary)


@tool("get_live_scores", description="Read cached live Men's T20I scores.")
def get_live_scores() -> str:
    try:
        return _cached_feed("live")
    except Exception as error:
        return _tool_error("Live scores", error)


@tool("get_upcoming_fixtures", description="Read cached upcoming Men's Full Member T20I fixtures.")
def get_upcoming_fixtures() -> str:
    try:
        return _cached_feed("upcoming")
    except Exception as error:
        return _tool_error("Upcoming fixtures", error)


@tool("get_recent_results", description="Read cached recent Men's T20I results.")
def get_recent_results() -> str:
    try:
        return _cached_feed("results")
    except Exception as error:
        return _tool_error("Recent results", error)


@tool("predict_upcoming_match", description="Predict a manual or upcoming Full Member T20I match.")
def predict_upcoming_match(team1: str, team2: str, venue: str, start_time: str, toss_winner: str = "", toss_decision: str = "") -> str:
    try:
        from backend.main import PredictionRequest, predict_upcoming_match as predict

        response = predict(
            PredictionRequest(
                team1=team1,
                team2=team2,
                venue=venue,
                start_time=start_time,
                toss_winner=toss_winner or None,
                toss_decision=toss_decision or None,
            )
        )
        if isinstance(response, dict):
            return (
                f"{response['team1']} {response['p_team1']:.1%} vs "
                f"{response['team2']} {response['p_team2']:.1%}; "
                f"winner {response['predicted_winner']}; "
                f"confidence {response['confidence_label']}; "
                f"venue matched {response['venue_matched']}; "
                f"toss {response['toss_assumption']}."
            )
        return "Prediction unavailable."
    except Exception as error:
        return _tool_error("Prediction", error)


@tool("explain_prediction", description="Explain factors from the existing match prediction model.")
def explain_prediction(team1: str, team2: str, venue: str, start_time: str) -> str:
    result = predict_upcoming_match.invoke({
        "team1": team1,
        "team2": team2,
        "venue": venue,
        "start_time": start_time,
    })
    return result


@tool("simulate_tournament", description="Simulate title chances for a comma-separated list of Full Member teams.")
def simulate_tournament(teams: str, n_sims: int = 10000) -> str:
    try:
        team_names = [item.strip() for item in teams.split(",") if item.strip()]
        from src.prediction_service import predict_match_with_features
        from backend.prediction import predict_probabilities
        from backend.phase4 import pairwise_probabilities, simulate_round_robin_knockout

        names, matrix = pairwise_probabilities(
            team_names,
            predict_match_with_features,
            predict_probabilities,
        )
        payload = simulate_round_robin_knockout(names, matrix, n_sims)
        return _short_json(payload)
    except Exception as error:
        return _tool_error("Tournament simulation", error)
