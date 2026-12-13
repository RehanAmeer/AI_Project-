import os
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from backend.main import ChatRequest, chat, new_chat_thread
from src.agent import invoke_agent, new_thread_id


def test_chat_new_returns_unique_thread_id() -> None:
    first = new_chat_thread()["thread_id"]
    second = new_chat_thread()["thread_id"]
    assert first
    assert second
    assert first != second
    assert new_thread_id() != new_thread_id()


def test_chat_without_groq_key_is_friendly_and_local() -> None:
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("GROQ_API_KEY", None)
        response = invoke_agent("Compare India and Australia", "test-thread")
    assert "temporarily unavailable" in response["reply"]
    assert response["tool_names"] == []


def test_chat_endpoint_rejects_empty_input() -> None:
    response = chat(ChatRequest(thread_id=" ", message="Compare teams"))
    assert response.status_code == 400

    response = chat(ChatRequest(thread_id="thread-1", message=" "))
    assert response.status_code == 400


def test_chat_request_rejects_oversized_input() -> None:
    with pytest.raises(ValidationError):
        ChatRequest(thread_id="thread-1", message="x" * 4001)

    with pytest.raises(ValidationError):
        ChatRequest(thread_id="x" * 129, message="hello")


def test_agent_feed_reads_cache_without_loading_provider(monkeypatch, tmp_path) -> None:
    from datetime import datetime, timezone

    import backend.main as main
    from backend.cache import SQLiteCache
    from src.tools import _cached_feed

    cache = SQLiteCache(tmp_path / "cache.sqlite")
    monkeypatch.setattr(main, "cache", cache)
    monkeypatch.setattr(
        main,
        "_load_feed",
        lambda feed: pytest.fail("Agent feed tools must not refresh a feed."),
    )

    assert "No cached upcoming matches" in _cached_feed("upcoming")
    cache.put(
        "feed:upcoming",
        {
            "items": [
                {
                    "team1": "India",
                    "team2": "Australia",
                    "summary_text": "Starts soon",
                }
            ]
        },
        datetime.now(timezone.utc),
        3600,
    )
    assert "India vs Australia" in _cached_feed("upcoming")
