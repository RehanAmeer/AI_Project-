import logging
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from typing import Any, Literal

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from backend.analytics import (
    compare_teams,
    dataset_venues,
    player_stats,
    search_players,
    venue_stats,
)
from backend.balls import innings_summaries, normalize_balls
from backend.build_data import ANALYTICS_DB_PATH, dataset_metadata
from backend.budget import Budget
from backend.cache import SQLiteCache, single_flight
from backend.config import Settings
from backend.normalize import normalize_match
from backend.phase4 import (
    create_phase4_tables,
    historical_backtest,
    pairwise_probabilities,
    reconcile_predictions,
    simulate_best_of_series,
    simulate_round_robin_knockout,
)
from backend.prediction import predict_probabilities
from backend.predictions import PredictionStore
from backend.provider import ApiShProvider, SampleProvider
from backend.replay import replay_match, replay_matches
from backend.teams import canonical_team, filter_mens_full_member_t20is


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("backend.main")
_PLACEHOLDER_PATTERN = re.compile(r"\{\{.*?\}\}")
settings = Settings.from_env()
cache = SQLiteCache(settings.sqlite_path)
budget = Budget(
    settings.sqlite_path,
    limit_month=settings.limit_month,
    hard_stop_month=settings.hard_stop_month,
    limit_today=settings.limit_today,
)
sample_provider = SampleProvider(settings.sample_dir)
api_provider = ApiShProvider(settings.api_key, settings.api_base_url)
prediction_store = PredictionStore(settings.sqlite_path)

app = FastAPI(title="CricIntelAI Match Center")
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    match_id: str | None = None
    team1: str | None = None
    team2: str | None = None
    venue: str | None = None
    start_time: str | None = None
    toss_winner: str | None = None
    toss_decision: Literal["bat", "field"] | None = None


class TournamentRequest(BaseModel):
    teams: list[str]
    format: Literal["round_robin_knockout", "best_of_series"]
    series_length: int = 3
    n_sims: int = 10000


class ChatRequest(BaseModel):
    thread_id: str
    message: str


def _parse_datetime(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _prediction_service() -> Any:
    from src import prediction_service as service

    return service


def _prediction_error(status_code: int, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content=_envelope(
            {"error": message},
            _now_iso(),
            False,
            "cache",
            message,
        ),
    )


def _fixture_for_prediction(match_id: str) -> tuple[dict[str, Any], str] | None:
    entry = cache.get("feed:upcoming")
    if entry is None:
        return None
    for fixture in entry.payload.get("items", []):
        if str(fixture.get("id")) == match_id:
            origin = entry.payload.get("_origin")
            if origin is None:
                origin = "unknown"
            return fixture, origin
    return None


@app.post("/api/predict", response_model=None)
def predict_upcoming_match(
    request: PredictionRequest,
) -> dict[str, Any] | JSONResponse:
    if request.match_id:
        if request.team1 or request.team2 or request.start_time:
            return _prediction_error(
                400,
                "Provide either match_id or manual match details, not both.",
            )
        resolved = _fixture_for_prediction(request.match_id)
        if resolved is None:
            return _prediction_error(
                404,
                "Open Upcoming matches first so this fixture is available in cache.",
            )
        fixture, origin = resolved
        if fixture.get("status") != "upcoming":
            return _prediction_error(409, "Only upcoming fixtures can be predicted.")
        team1 = fixture.get("team1")
        team2 = fixture.get("team2")
        start_time = fixture.get("start_time_iso")
        venue = request.venue if request.venue is not None else fixture.get("venue")
    else:
        origin = "manual"
        team1 = canonical_team(request.team1)
        team2 = canonical_team(request.team2)
        start_time = request.start_time
        venue = request.venue
        if not team1 or not team2 or not start_time:
            return _prediction_error(
                400,
                "Manual predictions require team1, team2, and start_time.",
            )

    canonical1 = canonical_team(team1)
    canonical2 = canonical_team(team2)
    if not canonical1 or not canonical2 or canonical1 == canonical2:
        return _prediction_error(
            400,
            "Choose two different ICC Full Member teams.",
        )

    match_start = _parse_datetime(start_time)
    if match_start is None:
        return _prediction_error(400, "A valid match start time is required.")
    if match_start <= _now():
        return _prediction_error(409, "Predictions are only available before the match starts.")

    toss_winner = canonical_team(request.toss_winner)
    if request.toss_winner and toss_winner not in {canonical1, canonical2}:
        return _prediction_error(400, "Toss winner must be one of the selected teams.")

    service = _prediction_service()
    matched_venue, venue_confidence = service.match_venue(venue)
    prediction = predict_probabilities(
        service.predict_match_with_features,
        canonical1,
        canonical2,
        matched_venue,
        match_start.date().isoformat(),
        toss_winner,
        request.toss_decision,
    )
    warnings = []
    if not matched_venue:
        warnings.append(
            "Venue not matched; overall team win rates were used for the venue feature."
        )
    if prediction["toss_assumption"] == "averaged":
        warnings.append("Toss is unknown; probabilities average four toss scenarios.")

    generated_at = _now_iso()
    response = {
        **prediction,
        "team1": canonical1,
        "team2": canonical2,
        "venue_matched": matched_venue is not None,
        "matched_venue_name": matched_venue,
        "venue_match_confidence": venue_confidence,
        "generated_at": generated_at,
        "warnings": warnings,
        "venue_options": service.venue_options(),
    }
    if request.match_id:
        response["match_id"] = request.match_id
        if origin == "api" and not settings.use_sample_data:
            prediction_store.save(
                request.match_id,
                canonical1,
                canonical2,
                match_start.isoformat(timespec="seconds"),
                prediction["p_team1"],
                prediction["predicted_winner"],
            )
    return _envelope(response, generated_at, False, "cache")


def _ball_cache_ttl(status: str) -> int:
    return 86400 if status == "completed" else 180


def _ball_result(raw_match: dict[str, Any]) -> dict[str, Any]:
    records = raw_match.get("recent_balls")
    items = normalize_balls(records)
    if not items:
        return {
            "available": False,
            "reason": "API.SH did not return recent_balls for this match.",
            "items": [],
            "innings": [],
        }
    return {
        "available": True,
        "items": items,
        "innings": innings_summaries(records),
        "coverage_note": (
            f"Showing {len(items)} recent deliveries returned by the provider."
        ),
    }


@app.get("/api/match/{match_id}/balls", response_model=None)
def match_balls(match_id: str) -> dict[str, Any] | JSONResponse:
    if not match_id.strip() or len(match_id) > 80:
        return _not_found("cache", "A valid match ID is required.")

    cache_key = f"balls:{match_id}"
    ball_entry = cache.get(cache_key)
    if ball_entry and ball_entry.is_fresh():
        return _cached_feed_response(ball_entry, False)

    with single_flight(cache_key):
        ball_entry = cache.get(cache_key)
        if ball_entry and ball_entry.is_fresh():
            return _cached_feed_response(ball_entry, False)

        match_entry = cache.get(f"match:{match_id}")
        raw_match = None
        source = "cache"
        fetched_at = None
        should_refresh = ball_entry is not None
        if not should_refresh and match_entry:
            cached_match = match_entry.payload.get("match") or {}
            detail_ttl = _ball_cache_ttl(cached_match.get("status", "upcoming"))
            detail_age = (_now() - match_entry.fetched_at).total_seconds()
            if detail_age < detail_ttl:
                raw_match = match_entry.payload.get("raw")
                fetched_at = match_entry.fetched_at

        if raw_match is None:
            if settings.use_sample_data:
                raw_match = sample_provider.fetch_match(match_id)
                source = "sample"
            else:
                if not settings.api_key:
                    note = "API key is not configured; serving cached ball data."
                    if ball_entry:
                        return _cached_feed_response(ball_entry, True, note)
                    return _envelope(
                        {
                            "available": False,
                            "reason": note,
                            "items": [],
                            "innings": [],
                        },
                        None,
                        True,
                        "cache",
                        note,
                    )
                if not budget.reserve_call():
                    note = "API quota limit reached; serving cached ball data."
                    if ball_entry:
                        return _cached_feed_response(ball_entry, True, note)
                    return _envelope(
                        {
                            "available": False,
                            "reason": note,
                            "items": [],
                            "innings": [],
                        },
                        None,
                        True,
                        "cache",
                        note,
                    )
                try:
                    raw_match = api_provider.fetch_match(match_id)
                    source = "api"
                except (RuntimeError, ValueError, TimeoutError, OSError) as error:
                    logger.warning("API.SH ball data request failed: %s", error)
                    note = "Provider request failed; serving cached ball data."
                    if ball_entry:
                        return _cached_feed_response(ball_entry, True, note)
                    return _envelope(
                        {
                            "available": False,
                            "reason": note,
                            "items": [],
                            "innings": [],
                        },
                        None,
                        True,
                        "cache",
                        note,
                    )

        if raw_match is None or str(raw_match.get("id")) != match_id:
            if ball_entry:
                return _cached_feed_response(
                    ball_entry,
                    True,
                    "Provider returned no matching detail; serving cached ball data.",
                )
            return _not_found(
                source,
                "Match is not available in the verified match data.",
            )
        eligible, _ = filter_mens_full_member_t20is([raw_match])
        if not eligible:
            return _not_found(
                source,
                "Match is not a verified Men's Full Member T20I.",
            )
        try:
            normalized = normalize_match(eligible[0])
        except ValueError:
            return _not_found(
                source,
                "Match metadata is insufficient to verify this T20I.",
            )

        fetched_at = fetched_at or _now()
        payload = _ball_result(raw_match)
        cache.put(
            cache_key,
            payload,
            fetched_at,
            _ball_cache_ttl(normalized["status"]),
        )
        if source == "api":
            detail_ttl = 600 if normalized["status"] == "live" else 86400
            cache.put(
                f"match:{match_id}",
                {
                    "match": normalized,
                    "raw": _debug_safe(raw_match),
                },
                fetched_at,
                detail_ttl,
            )
        return _envelope(
            payload,
            fetched_at.isoformat(timespec="seconds"),
            False,
            source,
        )


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _now_iso() -> str:
    return _now().isoformat(timespec="seconds")


def _quota() -> dict[str, int]:
    return budget.snapshot()


def _public_payload(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in payload.items()
        if not key.startswith("_")
    }


def _debug_safe(value: Any) -> Any:
    if isinstance(value, str):
        return None if _PLACEHOLDER_PATTERN.search(value) else value
    if isinstance(value, list):
        return [_debug_safe(item) for item in value]
    if isinstance(value, dict):
        return {key: _debug_safe(item) for key, item in value.items()}
    return value


def _envelope(
    payload: dict[str, Any],
    last_updated: str | None,
    stale: bool,
    source: str,
    error_note: str | None = None,
) -> dict[str, Any]:
    response = {
        **payload,
        "last_updated": last_updated or _now_iso(),
        "stale": stale,
        "source": source,
        "quota": _quota(),
    }
    if error_note:
        response["error_note"] = error_note
    return response


def _normalize_feed(
    feed: str,
    matches: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    eligible, report = filter_mens_full_member_t20is(matches)
    normalized = []
    normalization_drops: dict[str, int] = {}
    expected_status = {
        "live": "live",
        "upcoming": "upcoming",
        "results": "completed",
    }[feed]
    feed_state_drops = 0
    for match in eligible:
        try:
            item = normalize_match(match)
        except ValueError as error:
            reason = str(error)
            normalization_drops[reason] = normalization_drops.get(reason, 0) + 1
            continue
        if item["status"] != expected_status:
            feed_state_drops += 1
            continue
        normalized.append(item)
    report["dropped"] += sum(normalization_drops.values()) + feed_state_drops
    report["kept"] = len(normalized)
    if feed_state_drops:
        report["not_matching_feed_state"] = feed_state_drops
    report.update(
        {
            f"normalization_{reason}": count
            for reason, count in normalization_drops.items()
        }
    )
    logger.info(
        "feed=%s kept=%d dropped=%d reasons=%s",
        feed,
        len(normalized),
        report["dropped"],
        {key: value for key, value in report.items() if key not in {"kept", "dropped"}},
    )
    return normalized


def _feed_ttl(feed: str, items: list[dict[str, Any]]) -> int:
    if feed == "live":
        return 300 if any(item["status"] == "live" for item in items) else 3600
    return 21600


def _cached_feed_response(
    entry: Any,
    stale: bool,
    error_note: str | None = None,
) -> dict[str, Any]:
    return _envelope(
        _public_payload(entry.payload),
        entry.fetched_at.isoformat(timespec="seconds"),
        stale,
        "cache",
        error_note,
    )


def _load_feed(feed: str) -> dict[str, Any]:
    cache_key = f"feed:{feed}"
    if settings.use_sample_data:
        sample = sample_provider.fetch_feed(feed)
        matches = sample["matches"]
        items = _normalize_feed(feed, matches)
        fetched_at = _parse_datetime(sample.get("fetched_at")) or _now()
        cache.put(
            cache_key,
            {"items": items, "_origin": "sample"},
            fetched_at,
            _feed_ttl(feed, items),
        )
        return _envelope(
            {"items": items},
            sample.get("fetched_at"),
            False,
            "sample",
        )

    entry = cache.get(cache_key)
    if entry and entry.is_fresh():
        return _cached_feed_response(entry, False)

    with single_flight(cache_key):
        entry = cache.get(cache_key)
        if entry and entry.is_fresh():
            return _cached_feed_response(entry, False)
        if not settings.api_key:
            note = "API key is not configured; serving cached data."
            if entry:
                return _cached_feed_response(entry, True, note)
            return _envelope({"items": []}, None, True, "cache", note)
        if not budget.reserve_call():
            note = "API quota limit reached; serving cached data."
            if entry:
                return _cached_feed_response(entry, True, note)
            return _envelope({"items": []}, None, True, "cache", note)

        try:
            raw_matches = api_provider.fetch_feed(feed)
            items = _normalize_feed(feed, raw_matches)
            fetched_at = _now()
            payload = {"items": items, "_origin": "api"}
            cache.put(cache_key, payload, fetched_at, _feed_ttl(feed, items))
            return _envelope(
                {"items": items},
                fetched_at.isoformat(timespec="seconds"),
                False,
                "api",
            )
        except (RuntimeError, ValueError, TimeoutError, OSError) as error:
            logger.warning("API.SH %s feed failed: %s", feed, error)
            note = "Provider request failed; serving cached data."
            if entry:
                return _cached_feed_response(entry, True, note)
            return _envelope({"items": []}, None, True, "cache", note)


def _status_response() -> dict[str, Any]:
    return _envelope(
        {
            "cache": cache.info(),
            "sample_mode": settings.use_sample_data,
        },
        _now_iso(),
        False,
        "cache",
    )


def _analytics_error(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content=_envelope(
            {"error": code},
            _now_iso(),
            False,
            "cache",
            message,
        ),
    )


@app.get("/api/teams/compare", response_model=None)
def team_comparison(a: str, b: str) -> dict[str, Any] | JSONResponse:
    try:
        payload = compare_teams(a, b, ANALYTICS_DB_PATH)
    except ValueError as error:
        return _analytics_error(400, "invalid_teams", str(error))
    except FileNotFoundError as error:
        return _analytics_error(503, "analytics_dataset_not_built", str(error))
    return _envelope(payload, _now_iso(), False, "cache")


@app.get("/api/players/search", response_model=None)
def player_search(q: str = "") -> dict[str, Any] | JSONResponse:
    try:
        items = search_players(q, ANALYTICS_DB_PATH)
    except FileNotFoundError as error:
        return _analytics_error(503, "analytics_dataset_not_built", str(error))
    return _envelope({"items": items, "count": len(items)}, _now_iso(), False, "cache")


@app.get("/api/players/{player_id}", response_model=None)
def player_detail(player_id: str) -> dict[str, Any] | JSONResponse:
    try:
        payload = player_stats(player_id, ANALYTICS_DB_PATH)
    except FileNotFoundError as error:
        return _analytics_error(503, "analytics_dataset_not_built", str(error))
    if payload is None:
        return _analytics_error(404, "player_not_found", "Player not found.")
    return _envelope(payload, _now_iso(), False, "cache")


@app.get("/api/venues", response_model=None)
def venue_list() -> dict[str, Any] | JSONResponse:
    try:
        items = dataset_venues(ANALYTICS_DB_PATH)
    except FileNotFoundError as error:
        return _analytics_error(503, "analytics_dataset_not_built", str(error))
    return _envelope({"items": items, "count": len(items)}, _now_iso(), False, "cache")


@app.get("/api/venues/{venue_name}", response_model=None)
def venue_detail(venue_name: str) -> dict[str, Any] | JSONResponse:
    try:
        payload = venue_stats(venue_name, ANALYTICS_DB_PATH)
    except FileNotFoundError as error:
        return _analytics_error(503, "analytics_dataset_not_built", str(error))
    if payload is None:
        return _analytics_error(
            404,
            "venue_not_found",
            "No dataset venue matched the requested name.",
        )
    return _envelope(payload, _now_iso(), False, "cache")


@app.get("/api/replay/matches", response_model=None)
def replay_match_list(
    team: str | None = None,
    q: str = "",
    limit: int = 20,
) -> dict[str, Any] | JSONResponse:
    try:
        items = replay_matches(team, q, limit, ANALYTICS_DB_PATH)
    except ValueError as error:
        return _analytics_error(400, "invalid_team_filter", str(error))
    except FileNotFoundError as error:
        return _analytics_error(503, "analytics_dataset_not_built", str(error))
    return _envelope({"items": items, "count": len(items)}, _now_iso(), False, "cache")


@app.get("/api/replay/{match_id}", response_model=None)
def replay_match_detail(match_id: str) -> dict[str, Any] | JSONResponse:
    try:
        payload = replay_match(match_id, ANALYTICS_DB_PATH)
    except FileNotFoundError as error:
        return _analytics_error(503, "replay_not_ready", str(error))
    except ValueError as error:
        return _analytics_error(503, "replay_model_invalid", str(error))
    if payload is None:
        return _analytics_error(404, "replay_match_not_found", "Replay match not found.")
    return _envelope(payload, _now_iso(), False, "cache")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(settings.static_dir / "index.html")


@app.get("/api/live")
def live_matches() -> dict[str, Any]:
    return _load_feed("live")


@app.get("/api/upcoming")
def upcoming_matches() -> dict[str, Any]:
    return _load_feed("upcoming")


@app.get("/api/results")
def recent_results() -> dict[str, Any]:
    return _load_feed("results")


@app.get("/api/status")
def status() -> dict[str, Any]:
    return _status_response()


@app.post("/api/chat/new", response_model=None)
def new_chat_thread() -> dict[str, Any]:
    from src.agent import new_thread_id

    return _envelope(
        {"thread_id": new_thread_id()},
        _now_iso(),
        False,
        "cache",
    )


@app.post("/api/chat", response_model=None)
def chat(request: ChatRequest) -> dict[str, Any]:
    if not request.thread_id.strip():
        return _analytics_error(
            400,
            "invalid_thread",
            "A valid thread_id is required.",
        )
    if not request.message.strip():
        return _analytics_error(
            400,
            "empty_message",
            "Message cannot be empty.",
        )
    from src.agent import invoke_agent

    try:
        payload = invoke_agent(request.message, request.thread_id)
    except Exception as error:
        payload = {
            "reply": "The AI Analyst encountered an unexpected error.",
            "tool_names": [],
            "error": str(error),
        }
    return _envelope(
        {
            "reply": payload["reply"],
            "tool_names": payload.get("tool_names", []),
        },
        _now_iso(),
        False,
        "cache",
    )


@app.get("/api/meta", response_model=None)
def analytics_meta() -> dict[str, Any] | JSONResponse:
    try:
        payload = dataset_metadata(ANALYTICS_DB_PATH)
    except FileNotFoundError as error:
        note = str(error)
        return JSONResponse(
            status_code=503,
            content=_envelope(
                {"error": "analytics_dataset_not_built"},
                _now_iso(),
                False,
                "cache",
                note,
            ),
        )
    return _envelope(payload, _now_iso(), False, "cache")


@app.post("/api/simulate", response_model=None)
def simulate_tournament(request: TournamentRequest) -> dict[str, Any] | JSONResponse:
    if request.format == "round_robin_knockout" and not 4 <= len(request.teams) <= 12:
        return _analytics_error(
            400,
            "invalid_team_count",
            "Round-robin knockout requires between 4 and 12 teams.",
        )
    if request.format == "best_of_series" and len(request.teams) != 2:
        return _analytics_error(
            400,
            "invalid_team_count",
            "Best-of-series requires exactly two teams.",
        )
    try:
        service = _prediction_service()
        teams, matrix = pairwise_probabilities(
            request.teams,
            service.predict_match_with_features,
            predict_probabilities,
        )
        if request.format == "best_of_series":
            payload = simulate_best_of_series(
                teams,
                matrix,
                request.series_length,
                request.n_sims,
            )
        else:
            payload = simulate_round_robin_knockout(
                teams,
                matrix,
                request.n_sims,
            )
        payload["format"] = request.format
        return _envelope(payload, _now_iso(), False, "cache")
    except (ValueError, KeyError, AttributeError) as error:
        return _analytics_error(400, "invalid_simulation", str(error))


@app.post("/api/tracker/sync", response_model=None)
def sync_tracker_results() -> dict[str, Any]:
    entry = cache.get("feed:results")
    if entry and (_now() - entry.fetched_at).total_seconds() < 21600:
        payload = _load_feed("results")
        payload["synced"] = False
        return payload
    payload = _load_feed("results")
    payload["synced"] = True
    return payload


@app.get("/api/fixtures/cached", response_model=None)
def cached_upcoming_fixtures() -> dict[str, Any]:
    entry = cache.get("feed:upcoming")
    items = entry.payload.get("items", []) if entry else []
    predictions: dict[str, dict[str, Any]] = {}
    if items:
        create_phase4_tables(settings.sqlite_path)
        with closing(sqlite3.connect(settings.sqlite_path)) as connection:
            connection.row_factory = sqlite3.Row
            ids = [str(item["id"]) for item in items]
            placeholders = ",".join("?" for _ in ids)
            if placeholders:
                rows = connection.execute(
                    "SELECT match_id, team1, team2, p_team1, predicted_winner "
                    "FROM predictions WHERE match_id IN ({})".format(placeholders),
                    ids,
                ).fetchall()
                predictions = {
                    row["match_id"]: dict(row)
                    for row in rows
                }
    payload_items = [
        {
            **item,
            "stored_prediction": predictions.get(str(item["id"])),
        }
        for item in items
        if item.get("status") == "upcoming"
    ]
    return _envelope(
        {"items": payload_items, "count": len(payload_items)},
        entry.fetched_at.isoformat(timespec="seconds") if entry else _now_iso(),
        entry is None,
        "cache" if entry else "cache",
    )


@app.get("/api/tracker", response_model=None)
def prediction_tracker() -> dict[str, Any] | JSONResponse:
    try:
        create_phase4_tables(settings.sqlite_path)
        results_payload = cache.get("feed:results")
        cached_results = (
            results_payload.payload.get("items", [])
            if results_payload is not None
            else []
        )
        live = reconcile_predictions(
            settings.sqlite_path,
            cached_results,
        )
        service = _prediction_service()
        backtest = historical_backtest(
            settings.sqlite_path,
            service.predict_match_with_features,
            predict_probabilities,
        )
    except FileNotFoundError as error:
        return _analytics_error(503, "analytics_dataset_not_built", str(error))
    decided = [item for item in live if item["correct"] is not None]
    live_section = {
        "predictions": live,
        "total": len(live),
        "decided": len(decided),
        "correct": sum(int(item["correct"]) for item in decided),
    }
    payload = {
        "live": live_section,
        "backtest": backtest,
    }
    return _envelope(payload, _now_iso(), False, "cache")


@app.get("/api/home", response_model=None)
def home_dashboard() -> dict[str, Any] | JSONResponse:
    try:
        service = _prediction_service()
        backtest = historical_backtest(
            settings.sqlite_path,
            service.predict_match_with_features,
            predict_probabilities,
        )
        metadata = dataset_metadata(ANALYTICS_DB_PATH)
    except FileNotFoundError as error:
        return _analytics_error(503, "analytics_dataset_not_built", str(error))

    live_entry = cache.get("feed:live")
    live_items = live_entry.payload.get("items", []) if live_entry else []
    upcoming_entry = cache.get("feed:upcoming")
    upcoming_items = (
        upcoming_entry.payload.get("items", []) if upcoming_entry else []
    )
    upcoming_items = [
        item for item in upcoming_items
        if item.get("status") == "upcoming"
    ]
    with closing(sqlite3.connect(settings.sqlite_path)) as connection:
        prediction_count = connection.execute(
            "SELECT COUNT(*) FROM predictions"
        ).fetchone()[0]
    payload = {
        "model_accuracy": backtest["accuracy"],
        "dataset_match_count": metadata["match_count"],
        "live_match_count": len(live_items),
        "live_preview": live_items[:3],
        "predictions_tracked": prediction_count,
        "next_3_fixtures": upcoming_items[:3],
        "accuracy_trend": [
            {"month": item["month"], "accuracy": item["accuracy"]}
            for item in backtest["accuracy_by_month"][-12:]
        ],
    }
    return _envelope(payload, _now_iso(), False, "cache")


def _not_found(source: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=404,
        content=_envelope(
            {"match": None},
            _now_iso(),
            False,
            source,
            message,
        ),
    )


def _detail_fallback(entry: Any, message: str) -> dict[str, Any]:
    return _cached_feed_response(entry, True, message)


@app.get("/api/match/{match_id}", response_model=None)
def match_detail(match_id: str) -> dict[str, Any] | JSONResponse:
    if not match_id.strip() or len(match_id) > 80:
        return _not_found("cache", "A valid match ID is required.")

    cache_key = f"match:{match_id}"
    entry = cache.get(cache_key)
    if entry and entry.is_fresh():
        return _cached_feed_response(entry, False)

    with single_flight(cache_key):
        entry = cache.get(cache_key)
        if entry and entry.is_fresh():
            return _cached_feed_response(entry, False)

        if settings.use_sample_data:
            raw_match = sample_provider.fetch_match(match_id)
            source = "sample"
        else:
            if not settings.api_key:
                note = "API key is not configured; serving cached data."
                if entry:
                    return _detail_fallback(entry, note)
                return _envelope(
                    {"match": None},
                    None,
                    True,
                    "cache",
                    note,
                )
            if not budget.reserve_call():
                note = "API quota limit reached; serving cached data."
                if entry:
                    return _detail_fallback(entry, note)
                return _envelope(
                    {"match": None},
                    None,
                    True,
                    "cache",
                    note,
                )
            try:
                raw_match = api_provider.fetch_match(match_id)
                source = "api"
            except (RuntimeError, ValueError, TimeoutError, OSError) as error:
                logger.warning("API.SH match detail failed: %s", error)
                note = "Provider request failed; serving cached data."
                if entry:
                    return _detail_fallback(entry, note)
                return _envelope(
                    {"match": None},
                    None,
                    True,
                    "cache",
                    note,
                )

        if raw_match is None or str(raw_match.get("id")) != match_id:
            return _not_found(
                source,
                "Match is not available in the verified match data.",
            )

        eligible, report = filter_mens_full_member_t20is([raw_match])
        logger.info("detail id=%s filter=%s", match_id, report)
        if not eligible:
            return _not_found(
                source,
                "Match is not a verified Men's Full Member T20I.",
            )
        try:
            normalized = normalize_match(eligible[0])
        except ValueError:
            return _not_found(
                source,
                "Match metadata is insufficient to verify this T20I.",
            )

        fetched_at = _now()
        payload = {"match": normalized, "raw": _debug_safe(raw_match)}
        ttl = 600 if normalized["status"] == "live" else 86400
        cache.put(cache_key, payload, fetched_at, ttl)
        return _envelope(
            payload,
            fetched_at.isoformat(timespec="seconds"),
            False,
            source,
        )
