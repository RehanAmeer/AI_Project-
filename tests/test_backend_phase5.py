import os
from unittest.mock import patch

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
    response = chat(ChatRequest(thread_id="", message="Compare teams"))
    assert response.status_code == 400

    response = chat(ChatRequest(thread_id="thread-1", message=""))
    assert response.status_code == 400
