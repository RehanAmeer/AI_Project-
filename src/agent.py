import os
import sqlite3
import uuid
from typing import Any, Iterable

from dotenv import load_dotenv


load_dotenv()

SYSTEM_PROMPT = """
You are CricIntelAI, an AI analyst for men's T20 International cricket and this application only.
Use tools for live scores, fixtures, results, team, player, venue, prediction, replay, tracker, and tournament information.
Never invent statistics or scores. If a tool returns missing or unavailable data, say that clearly.
Do not present manual predictions as verified official fixture classifications.
Keep responses concise and distinguish historical facts from model predictions.
"""


def new_thread_id() -> str:
    return str(uuid.uuid4())


def _tool_names() -> list[Any]:
    from src.tools import (
        predict_cricket_match,
        compare_team_statistics,
        get_team_elo,
        get_team_comparison,
        get_player_stats,
        get_venue_stats,
        get_live_scores,
        get_upcoming_fixtures,
        get_recent_results,
        predict_upcoming_match,
        explain_prediction,
        simulate_tournament,
    )

    return [
        predict_cricket_match,
        compare_team_statistics,
        get_team_elo,
        get_team_comparison,
        get_player_stats,
        get_venue_stats,
        get_live_scores,
        get_upcoming_fixtures,
        get_recent_results,
        predict_upcoming_match,
        explain_prediction,
        simulate_tournament,
    ]


def _build_agent() -> Any:
    try:
        from langchain.agents import create_agent
        from langchain_groq import ChatGroq
        from langgraph.checkpoint.sqlite import SqliteSaver
    except ImportError as error:
        raise RuntimeError(
            "The AI Analyst dependencies are not installed."
        ) from error
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not configured. The AI Analyst is unavailable."
        )
    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.3,
        streaming=True,
        api_key=api_key,
    )
    os.makedirs("data", exist_ok=True)
    connection = sqlite3.connect(
        "data/cricintelai_memory.sqlite",
        check_same_thread=False,
    )
    checkpointer = SqliteSaver(connection)
    checkpointer.setup()
    return create_agent(
        model=llm,
        tools=_tool_names(),
        system_prompt=SYSTEM_PROMPT,
        checkpointer=checkpointer,
    )


def _extract_reply_and_tools(chunks: Iterable[Any]) -> tuple[str, list[str]]:
    reply_parts: list[str] = []
    tool_names: list[str] = []
    for chunk in chunks:
        if isinstance(chunk, tuple):
            chunk = chunk[-1]
        if isinstance(chunk, dict):
            for value in chunk.values():
                if isinstance(value, dict):
                    value = value
                else:
                    continue
                messages = value.get("messages", [])
                if isinstance(messages, list):
                    for message in messages:
                        name = getattr(message, "name", None)
                        if name:
                            tool_names.append(str(name))
                        content = getattr(message, "content", None)
                        if isinstance(content, str) and content:
                            reply_parts.append(content)
                        tool_calls = getattr(message, "tool_calls", None)
                        if tool_calls:
                            for call in tool_calls:
                                if isinstance(call, dict) and call.get("name"):
                                    tool_names.append(str(call["name"]))
        else:
            content = getattr(chunk, "content", None)
            if isinstance(content, str) and content:
                reply_parts.append(content)
    unique_tools = list(dict.fromkeys(tool_names))
    reply = "".join(reply_parts).strip()
    return reply or "No response was returned by the AI Analyst.", unique_tools


def invoke_agent(message: str, thread_id: str) -> dict[str, Any]:
    if not message.strip():
        raise ValueError("Message cannot be empty.")
    if not thread_id.strip():
        raise ValueError("Thread ID cannot be empty.")
    if not os.getenv("GROQ_API_KEY"):
        return {
            "reply": "The AI Analyst is temporarily unavailable because GROQ_API_KEY is not configured.",
            "tool_names": [],
            "error": "GROQ_API_KEY missing",
        }
    try:
        agent = _build_agent()
        config = {"configurable": {"thread_id": thread_id}}
        chunks = agent.stream(
            {"messages": [{"role": "user", "content": message}]},
            config=config,
            stream_mode="updates",
        )
        reply, tools = _extract_reply_and_tools(chunks)
        return {"reply": reply, "tool_names": tools}
    except (RuntimeError, TimeoutError, ConnectionError) as error:
        return {
            "reply": "The AI Analyst is temporarily unavailable. Please try again shortly.",
            "tool_names": [],
            "error": str(error),
        }
    except Exception as error:
        text = str(error).casefold()
        if "rate" in text or "429" in text or "timeout" in text:
            return {
                "reply": "Groq is busy or timed out. Please try again in a moment.",
                "tool_names": [],
                "error": str(error),
            }
        return {
            "reply": "The AI Analyst encountered an unexpected error. No external service was retried.",
            "tool_names": [],
            "error": str(error),
        }


def stream_agent(message: str, thread_id: str = "cricintelai-demo") -> Iterable[str]:
    result = invoke_agent(message, thread_id)
    yield result["reply"]
