import json
import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from backend.balls import innings_summaries, normalize_balls
from backend.budget import Budget
from backend.cache import SQLiteCache
from backend.teams import filter_mens_full_member_t20is


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = ROOT / "docs" / "api_samples"


class BackendBallsTests(unittest.TestCase):
    def test_saved_detail_contains_only_recent_ball_level_records(self):
        detail = json.loads(
            (SAMPLE_DIR / "match_detail.json").read_text(encoding="utf-8")
        )
        self.assertIsNone(detail["smart_scorecard"])
        self.assertEqual(len(detail["recent_balls"]), 20)
        self.assertTrue(all("overNumber" in ball for ball in detail["recent_balls"]))

    def test_ball_normalizer_maps_only_observed_provider_fields(self):
        detail = json.loads(
            (SAMPLE_DIR / "match_detail.json").read_text(encoding="utf-8")
        )
        items = normalize_balls(detail["recent_balls"])
        expected_keys = {
            "innings",
            "over",
            "ball",
            "batter",
            "bowler",
            "runs",
            "extras",
            "extras_type",
            "wicket_text",
            "commentary",
        }
        self.assertEqual(len(items), 20)
        self.assertTrue(all(set(item) == expected_keys for item in items))
        self.assertEqual(items[0]["over"], 20)
        self.assertTrue(any(item["wicket_text"] for item in items))
        self.assertTrue(
            any(item["commentary"] for item in items)
        )
        self.assertTrue(innings_summaries(detail["recent_balls"]))

    def test_sample_ball_route_reports_unavailable_without_provider_calls(self):
        from backend import main

        with tempfile.TemporaryDirectory() as directory:
            sample_settings = replace(main.settings, use_sample_data=True)
            sample_cache = SQLiteCache(Path(directory) / "cache.sqlite")
            with (
                patch.object(main, "settings", sample_settings),
                patch.object(main, "cache", sample_cache),
                patch.object(
                    main.api_provider,
                    "fetch_match",
                    side_effect=AssertionError("sample mode called the API provider"),
                ),
            ):
                response = main.match_balls("1525668")
        self.assertFalse(response["available"])
        self.assertIn("recent_balls", response["reason"])
        self.assertEqual(response["source"], "sample")

    def test_explicit_ball_load_spends_one_call_then_uses_its_cache(self):
        from backend import main

        feed = json.loads(
            (SAMPLE_DIR / "upcoming.json").read_text(encoding="utf-8")
        )
        detail = json.loads(
            (SAMPLE_DIR / "match_detail.json").read_text(encoding="utf-8")
        )
        eligible, _ = filter_mens_full_member_t20is(feed["matches"])
        fixture = deepcopy(eligible[0])
        fixture["id"] = 900001
        fixture["recent_balls"] = detail["recent_balls"]

        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "data.sqlite"
            sample_settings = replace(
                main.settings,
                use_sample_data=False,
                api_key="test-key",
            )
            sample_cache = SQLiteCache(database)
            sample_budget = Budget(
                database,
                limit_month=1000,
                hard_stop_month=950,
                limit_today=30,
            )
            with (
                patch.object(main, "settings", sample_settings),
                patch.object(main, "cache", sample_cache),
                patch.object(main, "budget", sample_budget),
                patch.object(
                    main.api_provider,
                    "fetch_match",
                    return_value=fixture,
                ) as fetch_match,
            ):
                first = main.match_balls("900001")
                second = main.match_balls("900001")
                quota = sample_budget.snapshot()
                cached = sample_cache.get("balls:900001")

        self.assertTrue(first["available"])
        self.assertEqual(first["source"], "api")
        self.assertEqual(second["source"], "cache")
        self.assertEqual(fetch_match.call_count, 1)
        self.assertEqual(quota["used_month"], 1)
        self.assertEqual(cached.ttl_seconds, 180)


if __name__ == "__main__":
    unittest.main()
