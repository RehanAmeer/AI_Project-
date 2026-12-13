import re
from collections.abc import Callable
import logging
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolMessage
from langgraph.types import Command

from backend.teams import canonical_team


MAX_CONTEXT_MESSAGES = 20
MAX_RESPONSE_LENGTH = 8000
MAX_SIMULATIONS = 10000
logger = logging.getLogger("cricintel.agent.middleware")
_FACTUAL_QUERY = re.compile(
    r"\b(score|stats|statistics|player|venue|prediction|predict|result|"
    r"fixture|match|winner|elo|form|tournament|head.to.head|"
    r"india|australia|england|pakistan|south africa|new zealand|"
    r"sri lanka|west indies|bangladesh|zimbabwe|afghanistan|ireland)\b",
    re.IGNORECASE,
)


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            str(block.get("text", ""))
            for block in content
            if isinstance(block, dict) and isinstance(block.get("text"), str)
        )
    return ""


def _last_user_index(messages: list[Any]) -> int:
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], HumanMessage):
            return index
    return -1


def _replacement(message: AIMessage, content: str) -> dict[str, Any]:
    if message.id:
        return {
            "messages": [
                RemoveMessage(id=message.id),
                AIMessage(content=content, id=message.id),
            ]
        }
    return {"messages": [AIMessage(content=content)]}


class CricketAgentMiddleware(AgentMiddleware):
    def __init__(self, allowed_tools: set[str]) -> None:
        super().__init__()
        self.allowed_tools = frozenset(allowed_tools)

    def before_model(
        self,
        state: dict[str, Any],
        runtime: Any,
    ) -> dict[str, Any] | None:
        messages = state.get("messages", [])
        if len(messages) <= MAX_CONTEXT_MESSAGES:
            return None
        cutoff = len(messages) - MAX_CONTEXT_MESSAGES
        while cutoff < len(messages) and not isinstance(
            messages[cutoff],
            HumanMessage,
        ):
            cutoff += 1
        removals = [
            RemoveMessage(id=message.id)
            for message in messages[:cutoff]
            if getattr(message, "id", None)
        ]
        return {"messages": removals} if removals else None

    def after_model(
        self,
        state: dict[str, Any],
        runtime: Any,
    ) -> dict[str, Any] | None:
        messages = state.get("messages", [])
        if not messages or not isinstance(messages[-1], AIMessage):
            return None
        response = messages[-1]
        if response.tool_calls:
            return None
        content = _content_text(response.content)
        user_index = _last_user_index(messages[:-1])
        user_text = (
            _content_text(messages[user_index].content)
            if user_index >= 0
            else ""
        )
        turn_messages = messages[user_index + 1 :] if user_index >= 0 else []
        has_tool_result = any(
            isinstance(message, ToolMessage)
            for message in turn_messages
        )
        if _FACTUAL_QUERY.search(user_text) and not has_tool_result:
            return _replacement(
                response,
                "I could not verify that from CricIntel's available data tools.",
            )
        if not content.strip():
            return _replacement(
                response,
                "I could not produce a verified response. Please try again.",
            )
        if len(content) > MAX_RESPONSE_LENGTH:
            return _replacement(
                response,
                content[: MAX_RESPONSE_LENGTH - 3].rstrip() + "...",
            )
        return None

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        tool_call = request.tool_call
        tool_name = str(tool_call.get("name", ""))
        tool_call_id = str(tool_call.get("id", ""))
        args = tool_call.get("args", {})
        if tool_name not in self.allowed_tools:
            return ToolMessage(
                content="This tool is not permitted in CricIntel AI.",
                tool_call_id=tool_call_id,
                status="error",
            )
        if not isinstance(args, dict):
            return ToolMessage(
                content="Tool arguments must be a valid object.",
                tool_call_id=tool_call_id,
                status="error",
            )
        for key in ("team", "team1", "team2", "toss_winner"):
            value = args.get(key)
            if value and canonical_team(str(value)) is None:
                return ToolMessage(
                    content=(
                        f"{key} must identify an ICC Full Member team. "
                        "No tool was run."
                    ),
                    tool_call_id=tool_call_id,
                    status="error",
                )
        if "n_sims" in args:
            try:
                simulations = int(args["n_sims"])
            except (TypeError, ValueError):
                simulations = MAX_SIMULATIONS + 1
            if not 1 <= simulations <= MAX_SIMULATIONS:
                return ToolMessage(
                    content=(
                        f"Chat simulations must be between 1 and "
                        f"{MAX_SIMULATIONS}."
                    ),
                    tool_call_id=tool_call_id,
                    status="error",
                )
        for key in ("venue", "player_id", "start_time", "prediction_date"):
            value = args.get(key)
            if value is not None and len(str(value)) > 200:
                return ToolMessage(
                    content=f"{key} is too long.",
                    tool_call_id=tool_call_id,
                    status="error",
                )
        try:
            return handler(request)
        except Exception as error:
            logger.warning(
                "Agent tool %s failed: %s",
                tool_name,
                type(error).__name__,
            )
            return ToolMessage(
                content=(
                    "The requested cricket data tool failed. "
                    "No verified result is available."
                ),
                tool_call_id=tool_call_id,
                status="error",
            )
