import json
import shutil
from pathlib import Path
from unittest.mock import patch

import pytest

from backend.analytics import (
    compare_teams,
    dataset_venues,
    player_stats,
    search_players,
    venue_stats,
)
from backend.build_data import BuildSummary, build_database
from backend.teams import canonical_team


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_MATCH = ROOT / "data" / "raw" / "1001349.json"


@pytest.fixture
def analytics_database(tmp_path: Path) -> tuple[Path, BuildSummary]:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    shutil.copyfile(SAMPLE_MATCH, raw_dir / SAMPLE_MATCH.name)
    database_path = tmp_path / "analytics.sqlite"
    summary = build_database(raw_dir, database_path)
    return database_path, summary


def _sample() -> dict:
    return json.loads(SAMPLE_MATCH.read_text(encoding="utf-8"))


def test_team_comparison_returns_form_elo_head_to_head_and_recent_matches(
    analytics_database: tuple[Path, BuildSummary],
) -> None:
    database_path, _ = analytics_database
    raw = _sample()
    team1, team2 = [canonical_team(team) for team in raw["info"]["teams"]]

    comparison = compare_teams(team1, team2, database_path)

    assert comparison["team1"]["name"] == team1
    assert len(comparison["team1"]["form_last_10"]) == 1
    assert comparison["team1"]["current_elo"] != comparison["team2"]["current_elo"]
    assert len(comparison["head_to_head"]["last_5"]) == 1
    assert comparison["head_to_head"]["team1_wins"] + comparison[
        "head_to_head"
    ]["team2_wins"] == 1
    assert comparison["recent_matches"][team1][0]["date"] == raw["info"]["dates"][0]


def test_player_statistics_match_sample_runs_and_limit_form_to_ten_innings(
    analytics_database: tuple[Path, BuildSummary],
) -> None:
    database_path, _ = analytics_database
    raw = _sample()
    player_name = next(
        delivery["batter"]
        for innings in raw["innings"]
        for over in innings["overs"]
        for delivery in over["deliveries"]
        if delivery.get("batter")
    )
    player_id = raw["info"]["registry"]["people"][player_name]
    expected_runs = sum(
        delivery.get("runs", {}).get("batter", 0)
        for innings in raw["innings"]
        for over in innings["overs"]
        for delivery in over["deliveries"]
        if delivery.get("batter") == player_name
    )

    profile = player_stats(player_id, database_path)

    assert profile is not None
    assert profile["batting"]["runs"] == expected_runs
    assert len(profile["form_last_10_innings"]) <= 10
    assert set(profile["batting"]["phase_strike_rates"]) == {
        "powerplay",
        "middle",
        "death",
    }
    assert set(profile["bowling"]["phase_economy"]) == {
        "powerplay",
        "middle",
        "death",
    }
    assert player_stats("unknown-player-id", database_path) is None


def test_player_search_only_returns_full_member_players(
    analytics_database: tuple[Path, BuildSummary],
) -> None:
    database_path, _ = analytics_database
    query = _sample()["info"]["players"]
    name = next(iter(next(iter(query.values()))))

    results = search_players(name, database_path)

    assert results
    assert all(result["team"] in {
        "India",
        "Australia",
        "England",
        "Pakistan",
        "South Africa",
        "New Zealand",
        "Sri Lanka",
        "West Indies",
        "Bangladesh",
        "Zimbabwe",
        "Afghanistan",
        "Ireland",
    } for result in results)


def test_venue_statistics_reuse_prediction_venue_matcher(
    analytics_database: tuple[Path, BuildSummary],
) -> None:
    database_path, _ = analytics_database
    venues = dataset_venues(database_path)
    requested_venue = "Provider venue name"
    with patch(
        "src.prediction_service.match_venue",
        return_value=(venues[0], 0.81),
    ) as matcher:
        result = venue_stats(requested_venue, database_path)

    assert result is not None
    assert result["name"] == venues[0]
    assert result["requested_venue"] == requested_venue
    assert result["venue_match_confidence"] == 0.81
    matcher.assert_called_once_with(requested_venue, venues)


def test_venue_statistics_include_scores_toss_and_recent_matches(
    analytics_database: tuple[Path, BuildSummary],
) -> None:
    database_path, _ = analytics_database
    venue = _sample()["info"]["venue"]

    result = venue_stats(venue, database_path)

    assert result is not None
    assert result["name"] == venue
    assert result["matches_played"] == 1
    assert result["average_first_innings_score"] is not None
    assert result["average_second_innings_score"] is not None
    assert len(result["last_5_matches"]) == 1
    assert result["highest_total"]["score"] >= result["lowest_total"]["score"]


def test_analytics_routes_read_only_from_the_local_dataset(
    analytics_database: tuple[Path, BuildSummary],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend import main

    database_path, _ = analytics_database
    raw = _sample()
    player_name = next(
        delivery["batter"]
        for innings in raw["innings"]
        for over in innings["overs"]
        for delivery in over["deliveries"]
        if delivery.get("batter")
    )
    player_id = raw["info"]["registry"]["people"][player_name]
    team1, team2 = [canonical_team(team) for team in raw["info"]["teams"]]
    monkeypatch.setattr(main, "ANALYTICS_DB_PATH", database_path)

    comparison = main.team_comparison(team1, team2)
    search = main.player_search(player_name)
    profile = main.player_detail(player_id)
    venues = main.venue_list()
    venue = main.venue_detail(raw["info"]["venue"])

    assert comparison["team1"]["name"] == team1
    assert search["count"] > 0
    assert profile["id"] == player_id
    assert venues["count"] > 0
    assert venue["name"] == raw["info"]["venue"]
    route_paths = [route.path for route in main.app.routes]
    assert route_paths.index("/api/players/search") < route_paths.index(
        "/api/players/{player_id}"
    )
    assert route_paths.index("/api/venues") < route_paths.index(
        "/api/venues/{venue_name}"
    )
