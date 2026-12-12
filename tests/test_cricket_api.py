import unittest
from unittest.mock import patch

from src.cricket_api import get_t20i_match_details, get_t20i_matches


class CricketApiTests(unittest.TestCase):
    @patch("src.cricket_api._request")
    def test_feed_requests_t20i_and_drops_other_formats(self, request):
        request.return_value = {
            "data": [
                {"id": "confirmed", "format": "t20i"},
                {
                    "id": "confirmed-t20-format",
                    "format": "T20",
                    "international_class_id": 3,
                    "general_class_id": 3,
                },
                {"id": "domestic", "format": "t20"},
                {"id": "unknown", "title": "International T20"},
                {
                    "id": "wrong-gender",
                    "format": "t20i",
                    "gender": "women",
                },
            ]
        }

        matches = get_t20i_matches("live", "men")

        self.assertEqual(
            [match["id"] for match in matches],
            ["confirmed", "confirmed-t20-format"],
        )
        request.assert_called_once_with(
            "live",
            {
                "format": "t20i",
                "gender": "men",
                "limit": 100,
                "fresh": 1,
            },
        )

    @patch("src.cricket_api._request")
    def test_match_details_are_rejected_without_t20i_format(self, request):
        request.return_value = {
            "data": {"id": "not-t20i", "format": "t20"}
        }

        with self.assertRaisesRegex(ValueError, "verify this as a T20I"):
            get_t20i_match_details("not-t20i", "men")


if __name__ == "__main__":
    unittest.main()
