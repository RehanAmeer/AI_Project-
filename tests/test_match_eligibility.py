import unittest

import pandas as pd

from src.match_eligibility import (
    filter_t20_internationals,
    is_api_sh_t20i,
    is_t20_international,
)


class MatchEligibilityTests(unittest.TestCase):
    def test_requires_t20_international_classification_and_supported_gender(self):
        self.assertTrue(
            is_t20_international(
                {
                    "match_type": "T20",
                    "team_type": "international",
                    "gender": "male",
                }
            )
        )
        self.assertTrue(
            is_t20_international(
                {
                    "format": "t20",
                    "classification": "International",
                    "gender": "female",
                }
            )
        )

        for metadata in (
            {"match_type": "T20", "team_type": "club", "gender": "male"},
            {"match_type": "ODI", "team_type": "international", "gender": "male"},
            {"match_type": "T20", "gender": "male"},
            {"match_type": "T20", "team_type": "international"},
            {"match_type": "T20", "team_type": "international", "gender": "unknown"},
        ):
            with self.subTest(metadata=metadata):
                self.assertFalse(is_t20_international(metadata))

    def test_dataframe_filter_keeps_only_verified_t20_internationals(self):
        matches = pd.DataFrame(
            [
                ["T20", "international", "male"],
                ["T20", "international", "female"],
                ["T20", "club", "male"],
                ["ODI", "international", "male"],
            ],
            columns=["match_type", "match_classification", "gender"],
        )

        filtered = filter_t20_internationals(matches)

        self.assertEqual(filtered["gender"].tolist(), ["male", "female"])

    def test_dataframe_filter_rejects_missing_verification_metadata(self):
        with self.assertRaisesRegex(ValueError, "T20I verification metadata"):
            filter_t20_internationals(pd.DataFrame({"match_type": ["T20"]}))

    def test_api_sh_t20i_filter_requires_provider_format_and_gender(self):
        self.assertTrue(
            is_api_sh_t20i({"format": "t20i"}, requested_gender="men")
        )
        self.assertTrue(
            is_api_sh_t20i(
                {
                    "format": "T20",
                    "international_class_id": 3,
                    "general_class_id": 3,
                },
                requested_gender="men",
            )
        )
        self.assertTrue(
            is_api_sh_t20i(
                {
                    "format": "T20I",
                    "gender": "women",
                    "international_class_id": 10,
                },
                requested_gender="women",
            )
        )
        self.assertFalse(
            is_api_sh_t20i({"format": "t20"}, requested_gender="men")
        )
        self.assertFalse(
            is_api_sh_t20i(
                {"format": "t20", "general_class_id": 3},
                requested_gender="men",
            )
        )
        self.assertFalse(
            is_api_sh_t20i(
                {
                    "format": "t20i",
                    "classification": "domestic",
                    "international_class_id": 3,
                },
                requested_gender="men",
            )
        )
        self.assertFalse(
            is_api_sh_t20i(
                {"format": "t20i", "gender": "women"},
                requested_gender="men",
            )
        )
        self.assertFalse(
            is_api_sh_t20i(
                {
                    "format": "T20",
                    "international_class_id": 2,
                },
                requested_gender="men",
            )
        )


if __name__ == "__main__":
    unittest.main()
