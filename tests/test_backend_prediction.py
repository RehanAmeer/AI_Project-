import json
import tempfile
import unittest
import sqlite3
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from backend.cache import SQLiteCache
from backend.prediction import predict_probabilities
from backend.predictions import PredictionStore
from src import prediction_service


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = ROOT / "docs" / "api_samples"


class BackendPredictionTests(unittest.TestCase):
    def test_venue_matching_uses_normalized_tokens_and_rejects_unknown(self):
        matched, confidence = prediction_service.match_venue(
            "  willowmoore PARK, BENONI  "
        )
        self.assertEqual(matched, "Willowmoore Park, Benoni")
        self.assertEqual(confidence, 1.0)

        partial, partial_confidence = prediction_service.match_venue(
            "Willowmoore Park"
        )
        self.assertEqual(partial, "Willowmoore Park, Benoni")
        self.assertGreaterEqual(partial_confidence, 0.65)

        unknown, unknown_confidence = prediction_service.match_venue(
            "Imaginary Oval, Nowhere"
        )
        self.assertIsNone(unknown)
        self.assertLess(unknown_confidence, 0.65)

    def test_all_cached_fixture_venues_match_the_training_vocabulary(self):
        payload = json.loads(
            (SAMPLE_DIR / "upcoming.json").read_text(encoding="utf-8")
        )
        full_members = {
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
        }
        fixtures = [
            match
            for match in payload["matches"]
            if all(
                team["team"]["name"] in full_members
                for team in match.get("teams", [])
            )
        ]
        self.assertEqual(len(fixtures), 5)
        results = [
            prediction_service.match_venue(match["ground"]["name"])
            for match in fixtures
        ]
        self.assertTrue(all(name and confidence == 1.0 for name, confidence in results))

    def test_unknown_venue_uses_overall_win_rate(self):
        history = prediction_service.df[
            prediction_service.df["date"] < "2027-01-01"
        ]
        stats = prediction_service.team_statistics(
            history,
            "India",
            "Australia",
            None,
        )
        self.assertEqual(
            stats["venue_win_percentage"],
            stats["win_percentage"],
        )

    def test_toss_averaging_returns_probabilities_that_sum_to_one(self):
        scenarios = []

        def fake_predictor(team1, team2, venue, date, toss_winner, toss_decision):
            scenarios.append((toss_winner, toss_decision))
            p_team1 = {
                ("India", "bat"): 70.0,
                ("India", "field"): 60.0,
                ("Australia", "bat"): 40.0,
                ("Australia", "field"): 30.0,
            }[(toss_winner, toss_decision)]
            toss_advantage = 1 if toss_winner == team1 else -1
            decision_advantage = 1 if toss_decision == "bat" else -1
            return {
                "team1_probability": p_team1,
                "feature_values": {
                    "toss_advantage": toss_advantage,
                    "toss_decision_advantage": (
                        toss_advantage * decision_advantage
                    ),
                },
                "contributions": {
                    "toss_advantage": toss_advantage * 0.1,
                    "toss_decision_advantage": (
                        toss_advantage * decision_advantage * 0.2
                    ),
                },
            }

        result = predict_probabilities(
            fake_predictor,
            "India",
            "Australia",
            None,
            "2027-01-01",
            None,
            None,
        )
        self.assertEqual(len(scenarios), 4)
        self.assertEqual(result["toss_assumption"], "averaged")
        self.assertAlmostEqual(result["p_team1"] + result["p_team2"], 1.0)
        self.assertAlmostEqual(result["p_team1"], 0.5)

    def test_real_model_predicts_after_the_dataset_end_with_unknown_toss(self):
        result = predict_probabilities(
            prediction_service.predict_match_with_features,
            "India",
            "Australia",
            None,
            "2027-01-01",
            None,
            None,
        )
        self.assertEqual(result["toss_assumption"], "averaged")
        self.assertAlmostEqual(result["p_team1"] + result["p_team2"], 1.0)

    def test_prediction_date_preserves_the_match_timezone_date(self):
        from backend.main import _parse_datetime

        match_start = _parse_datetime("2027-01-02T01:00:00+05:00")
        self.assertIsNotNone(match_start)
        self.assertEqual(match_start.date().isoformat(), "2027-01-02")

    def test_prediction_store_upserts_by_match_id(self):
        with tempfile.TemporaryDirectory() as directory:
            store = PredictionStore(Path(directory) / "predictions.sqlite")
            store.save(
                "fixture-1",
                "India",
                "Australia",
                "2027-01-01T10:00:00+00:00",
                0.62,
                "India",
            )
            store.save(
                "fixture-1",
                "India",
                "Australia",
                "2027-01-01T10:00:00+00:00",
                0.58,
                "India",
            )
            with closing(sqlite3.connect(Path(directory) / "predictions.sqlite")) as db:
                row = db.execute(
                    "SELECT COUNT(*), p_team1 FROM predictions WHERE match_id = ?",
                    ("fixture-1",),
                ).fetchone()
        self.assertEqual(row, (1, 0.58))

    def test_prediction_endpoint_uses_cached_sample_fixtures_without_api_calls(self):
        from backend import main

        with tempfile.TemporaryDirectory() as directory:
            sample_settings = replace(main.settings, use_sample_data=True)
            sample_cache = SQLiteCache(Path(directory) / "cache.sqlite")
            with (
                patch.object(main, "settings", sample_settings),
                patch.object(main, "cache", sample_cache),
                patch.object(
                    main.api_provider,
                    "fetch_feed",
                    side_effect=AssertionError("sample mode called the API provider"),
                ),
                patch.object(
                    main.api_provider,
                    "fetch_match",
                    side_effect=AssertionError("sample mode called the API provider"),
                ),
            ):
                with patch.object(
                    main,
                    "_now",
                    return_value=datetime(2026, 1, 1, tzinfo=timezone.utc),
                ):
                    upcoming = main.upcoming_matches()
                    response = main.predict_upcoming_match(
                        main.PredictionRequest(
                            match_id=upcoming["items"][0]["id"]
                        )
                    )
        self.assertEqual(response["venue_matched"], True)
        self.assertEqual(response["toss_assumption"], "averaged")
        self.assertAlmostEqual(response["p_team1"] + response["p_team2"], 1.0)

    def test_real_cached_fixture_predictions_are_upserted(self):
        from backend import main

        start_time = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
        fixture = {
            "id": "real-fixture",
            "status": "upcoming",
            "team1": "India",
            "team2": "Australia",
            "venue": "Willowmoore Park, Benoni",
            "start_time_iso": start_time,
        }
        fake_service = type(
            "FakeService",
            (),
            {
                "match_venue": staticmethod(lambda venue: (venue, 1.0)),
                "venue_options": staticmethod(lambda: ["Willowmoore Park, Benoni"]),
                "predict_match_with_features": staticmethod(
                    lambda *args: {
                        "team1_probability": 60.0,
                        "feature_values": {"recent_form_difference": 0.2},
                        "contributions": {"recent_form_difference": 0.1},
                    }
                ),
            },
        )()

        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "data.sqlite"
            sample_cache = SQLiteCache(database)
            sample_cache.put(
                "feed:upcoming",
                {"items": [fixture], "_origin": "api"},
                datetime.now(timezone.utc),
                21600,
            )
            store = PredictionStore(database)
            settings = replace(
                main.settings,
                use_sample_data=False,
                api_key="test-key",
            )
            with (
                patch.object(main, "settings", settings),
                patch.object(main, "cache", sample_cache),
                patch.object(main, "prediction_store", store),
                patch.object(main, "_prediction_service", return_value=fake_service),
            ):
                main.predict_upcoming_match(
                    main.PredictionRequest(match_id="real-fixture")
                )
                main.predict_upcoming_match(
                    main.PredictionRequest(match_id="real-fixture")
                )
            with closing(sqlite3.connect(database)) as db:
                count = db.execute(
                    "SELECT COUNT(*) FROM predictions WHERE match_id = ?",
                    ("real-fixture",),
                ).fetchone()[0]
        self.assertEqual(count, 1)


if __name__ == "__main__":
    unittest.main()
