import json
import logging
import os
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from src.match_eligibility import is_api_sh_t20i


API_BASE_URL = "https://api.api.sh/espncricinfo/v1"
logger = logging.getLogger(__name__)
FEED_ENDPOINTS = {
    "live": "live",
    "upcoming": "fixtures",
    "recent": "results",
}


def _request(endpoint, params, api_key=None, base_url=None):
    api_key = api_key or os.getenv("CRICKET_API_KEY")
    if not api_key:
        raise ValueError(
            "CRICKET_API_KEY is not configured. Add it to the environment "
            "before requesting API.SH match data."
        )

    base_url = base_url or os.getenv(
        "CRICKET_API_BASE_URL",
        os.getenv("API_BASE_URL", API_BASE_URL),
    )
    url = f"{base_url.rstrip('/')}/{endpoint}?{urlencode(params)}"
    request = Request(
        url,
        headers={
            "Accept": "application/json",
            "x-api-key": api_key,
        },
    )

    try:
        with urlopen(request, timeout=120) as response:
            payload = json.load(response)
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"API.SH request failed with HTTP {error.code}: {detail}"
        ) from error
    except URLError as error:
        raise RuntimeError(f"Could not reach API.SH: {error.reason}") from error

    if isinstance(payload, dict) and payload.get("success") is False:
        raise RuntimeError(
            f"API.SH request failed: {payload.get('error', 'unknown API error')}"
        )
    return payload


def _find_match_list(payload):
    if isinstance(payload, list):
        return payload
    if not isinstance(payload, dict):
        raise ValueError("Unexpected API.SH response: expected a match list.")

    for key in ("matches", "items", "results"):
        value = payload.get(key)
        if isinstance(value, list):
            return value

    data = payload.get("data")
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return _find_match_list(data)

    raise ValueError("Unexpected API.SH response: no match list was returned.")


def get_t20i_matches(feed, gender, api_key=None, base_url=None):
    endpoint = FEED_ENDPOINTS.get(feed)
    if endpoint is None:
        raise ValueError(f"Unsupported match feed: {feed}")
    if gender not in ("men", "women"):
        raise ValueError(f"Unsupported gender: {gender}")

    request_options = {}
    if api_key is not None:
        request_options["api_key"] = api_key
    if base_url is not None:
        request_options["base_url"] = base_url
    payload = _request(
        endpoint,
        {
            "format": "t20i",
            "gender": gender,
            "limit": 100,
            "fresh": 1,
        },
        **request_options,
    )
    matches = _find_match_list(payload)
    eligible = []
    dropped = {}
    for match in matches:
        reason = None
        if not isinstance(match, dict):
            reason = "invalid_match_object"
        elif not is_api_sh_t20i(match, gender):
            reason = "unverified_or_wrong_format_or_gender"
        if reason:
            dropped[reason] = dropped.get(reason, 0) + 1
        else:
            eligible.append(match)
    logger.info(
        "API.SH feed=%s gender=%s kept=%d dropped=%d reasons=%s",
        feed,
        gender,
        len(eligible),
        sum(dropped.values()),
        dropped,
    )
    return eligible


def find_match_detail(payload):
    if isinstance(payload, dict) and "format" in payload:
        return payload
    if isinstance(payload, dict):
        for key in ("match", "data", "result"):
            nested = payload.get(key)
            if isinstance(nested, dict):
                detail = find_match_detail(nested)
                if detail is not None:
                    return detail
    return None


def get_t20i_match_details(match_id, gender, api_key=None, base_url=None):
    if not match_id:
        raise ValueError("A match ID is required.")
    if gender not in ("men", "women"):
        raise ValueError(f"Unsupported gender: {gender}")

    request_options = {}
    if api_key is not None:
        request_options["api_key"] = api_key
    if base_url is not None:
        request_options["base_url"] = base_url
    payload = _request(
        "match",
        {
            "id": match_id,
            "fresh": 1,
        },
        **request_options,
    )
    detail = find_match_detail(payload)
    if detail is None or not is_api_sh_t20i(detail, gender):
        raise ValueError(
            "API.SH did not return sufficient metadata to verify this as a T20I."
        )
    return payload
