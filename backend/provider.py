import json
from pathlib import Path
from typing import Any

from src.cricket_api import (
    find_match_detail,
    get_t20i_match_details,
    get_t20i_matches,
)


class SampleProvider:
    def __init__(self, sample_dir: Path) -> None:
        self.sample_dir = Path(sample_dir)

    def fetch_feed(self, feed: str) -> dict[str, Any]:
        path = self.sample_dir / f"{feed}.json"
        with path.open(encoding="utf-8") as sample_file:
            payload = json.load(sample_file)
        if not isinstance(payload, dict) or not isinstance(
            payload.get("matches"), list
        ):
            raise ValueError(f"Sample feed {feed} has no match list.")
        return payload

    def fetch_match(self, match_id: str) -> dict[str, Any] | None:
        for feed in ("live", "upcoming", "results"):
            payload = self.fetch_feed(feed)
            for match in payload["matches"]:
                if str(match.get("id")) == match_id:
                    return match

        detail_path = self.sample_dir / "match_detail.json"
        with detail_path.open(encoding="utf-8") as sample_file:
            payload = json.load(sample_file)
        detail = find_match_detail(payload)
        if detail is not None and str(detail.get("id")) == match_id:
            return detail
        return None


class ApiShProvider:
    def __init__(self, api_key: str | None, base_url: str) -> None:
        self.api_key = api_key
        self.base_url = base_url

    def fetch_feed(self, feed: str) -> list[dict[str, Any]]:
        provider_feed = "recent" if feed == "results" else feed
        return get_t20i_matches(
            provider_feed,
            "men",
            api_key=self.api_key,
            base_url=self.base_url,
        )

    def fetch_match(self, match_id: str) -> dict[str, Any] | None:
        payload = get_t20i_match_details(
            match_id,
            "men",
            api_key=self.api_key,
            base_url=self.base_url,
        )
        return find_match_detail(payload)
