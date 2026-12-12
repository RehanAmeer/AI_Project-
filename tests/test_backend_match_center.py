import json
import tempfile
import threading
import time
from copy import deepcopy
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from backend.budget import Budget
from backend.cache import SQLiteCache, single_flight
from backend.normalize import normalize_match
from backend.teams import (
    canonical_team,
    filter_mens_full_member_t20is,
)


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = ROOT / "docs" / "api_samples"


class BackendMatchCenterTests(unittest.TestCase):
    def _sample(self, name):
        return json.loads(
            (SAMPLE_DIR / f"{name}.json").read_text(encoding="utf-8")
        )

    def test_sample_feeds_keep_only_full_member_mens_t20is(self):
        expected = {
            "live": (1, 1),
            "upcoming": (5, 17),
            "results": (4, 12),
        }
        for feed, counts in expected.items():
            with self.subTest(feed=feed):
                matches = self._sample(feed)["matches"]
                kept, report = filter_mens_full_member_t20is(matches)
                self.assertEqual((report["kept"], report["dropped"]), counts)
                for match in kept:
                    self.assertEqual(match["format"], "T20")
                    self.assertEqual(match["international_class_id"], 3)

    def test_team_alias_matching_is_exact(self):
        self.assertEqual(canonical_team("IND"), "India")
        self.assertEqual(canonical_team("West Indies"), "West Indies")
        self.assertIsNone(canonical_team("Mali"))
        self.assertIsNone(canonical_team("India A"))
        self.assertIsNone(canonical_team("India Women"))

    def test_variant_and_domestic_markers_drop_otherwise_valid_teams(self):
        source = self._sample("upcoming")["matches"][1]
        womens_match = deepcopy(source)
        womens_match["title"] = "India Women vs Australia Women"
        domestic_match = deepcopy(source)
        domestic_match["series"]["name"] = "India Premier League"
        for match in (womens_match, domestic_match):
            kept, report = filter_mens_full_member_t20is([match])
            self.assertEqual(kept, [])
            self.assertEqual(report["dropped"], 1)

    def test_slug_fallback_identifies_teams_without_fuzzy_matching(self):
        match = deepcopy(self._sample("upcoming")["matches"][1])
        match["teams"] = []
        kept, _ = filter_mens_full_member_t20is([match])
        self.assertEqual(normalize_match(kept[0])["team1"], "South Africa")
        match["slug"] = "gambia-vs-mali-1st-t20i"
        kept, _ = filter_mens_full_member_t20is([match])
        self.assertEqual(kept, [])

    def test_normalization_uses_karachi_time_and_omits_placeholders(self):
        matches = self._sample("upcoming")["matches"]
        kept, _ = filter_mens_full_member_t20is(matches)
        normalized = normalize_match(kept[0])
        self.assertEqual(normalized["start_time_iso"][-6:], "+05:00")
        self.assertNotIn("{{", normalized["summary_text"])
        self.assertNotIn("{{", normalized["start_time_display"])

    def test_completed_score_overs_and_result_are_normalized(self):
        matches = self._sample("results")["matches"]
        kept, _ = filter_mens_full_member_t20is(matches)
        normalized = normalize_match(kept[0])
        self.assertEqual(normalized["status"], "completed")
        self.assertEqual(normalized["overs"], "19.3")
        self.assertTrue(normalized["result_text"])

    def test_explicit_state_takes_precedence_over_conflicting_stage(self):
        match = deepcopy(self._sample("upcoming")["matches"][1])
        match["state"] = "PRE"
        match["stage"] = "FINISHED"
        kept, _ = filter_mens_full_member_t20is([match])
        self.assertEqual(normalize_match(kept[0])["status"], "upcoming")

    def test_budget_persists_counts_and_stops_before_hard_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            budget = Budget(
                Path(directory) / "quota.sqlite",
                limit_month=1000,
                hard_stop_month=2,
                limit_today=30,
            )
            now = datetime(2026, 1, 15, 12, tzinfo=timezone.utc)
            self.assertTrue(budget.reserve_call(now))
            self.assertTrue(budget.reserve_call(now))
            self.assertFalse(budget.reserve_call(now))
            self.assertEqual(budget.snapshot(now)["used_month"], 2)

    def test_single_flight_serializes_concurrent_cache_misses(self):
        active = 0
        maximum_active = 0
        guard = threading.Lock()

        def work():
            nonlocal active, maximum_active
            with single_flight("test-cache-miss"):
                with guard:
                    active += 1
                    maximum_active = max(maximum_active, active)
                time.sleep(0.01)
                with guard:
                    active -= 1

        with ThreadPoolExecutor(max_workers=5) as executor:
            list(executor.map(lambda _: work(), range(10)))
        self.assertEqual(maximum_active, 1)

    def test_sample_route_returns_verified_matches_without_provider_calls(self):
        from backend import main

        sample_settings = replace(main.settings, use_sample_data=True)
        with (
            patch.object(main, "settings", sample_settings),
            patch.object(
                main.api_provider,
                "fetch_feed",
                side_effect=AssertionError("sample mode called the API provider"),
            ),
        ):
            response = main.live_matches()
            upcoming = main.upcoming_matches()
        self.assertEqual(response["source"], "sample")
        self.assertEqual(response["quota"]["used_month"], 0)
        self.assertEqual(response["items"], [])
        self.assertEqual(len(upcoming["items"]), 5)
        self.assertEqual(upcoming["items"][0]["team1"], "South Africa")

    def test_sample_detail_hides_status_placeholders_from_debug_data(self):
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
                response = main.match_detail("1525668")
        self.assertEqual(response["source"], "sample")
        self.assertIsNone(response["raw"]["status"])
        self.assertNotIn("{{", json.dumps(response))


if __name__ == "__main__":
    unittest.main()
