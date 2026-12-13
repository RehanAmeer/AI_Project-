from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolMessage

from src.agent_middleware import (
    CricketAgentMiddleware,
    MAX_RESPONSE_LENGTH,
    MAX_SIMULATIONS,
)


def _request(name: str, args: dict[str, object] | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        tool_call={"name": name, "args": args or {}, "id": "tool-call-1"}
    )


def test_context_pruning_keeps_latest_complete_user_turn() -> None:
    middleware = CricketAgentMiddleware({"allowed"})
    messages = []
    for index in range(24):
        message_type = HumanMessage if index % 2 == 0 else AIMessage
        messages.append(message_type(content=str(index), id=f"message-{index}"))

    update = middleware.before_model({"messages": messages}, None)

    assert update is not None
    removals = update["messages"]
    assert all(isinstance(message, RemoveMessage) for message in removals)
    assert [message.id for message in removals] == [
        f"message-{index}" for index in range(4)
    ]


def test_tool_allowlist_and_full_member_validation_block_before_execution() -> None:
    middleware = CricketAgentMiddleware({"approved"})
    called = False

    def handler(request: object) -> ToolMessage:
        nonlocal called
        called = True
        return ToolMessage(content="ran", tool_call_id="tool-call-1")

    denied = middleware.wrap_tool_call(_request("unapproved"), handler)
    assert isinstance(denied, ToolMessage)
    assert denied.status == "error"
    assert not called

    non_member = middleware.wrap_tool_call(
        _request("approved", {"team": "Mali"}),
        handler,
    )
    assert isinstance(non_member, ToolMessage)
    assert non_member.status == "error"
    assert not called


def test_simulation_limit_and_tool_failures_are_safe() -> None:
    middleware = CricketAgentMiddleware({"simulate"})
    blocked = middleware.wrap_tool_call(
        _request("simulate", {"n_sims": MAX_SIMULATIONS + 1}),
        lambda request: ToolMessage(
            content="ran",
            tool_call_id="tool-call-1",
        ),
    )
    assert isinstance(blocked, ToolMessage)
    assert blocked.status == "error"

    failed = middleware.wrap_tool_call(
        _request("simulate"),
        lambda request: (_ for _ in ()).throw(RuntimeError("private detail")),
    )
    assert isinstance(failed, ToolMessage)
    assert failed.status == "error"
    assert "private detail" not in failed.content


def test_unverified_factual_response_is_replaced() -> None:
    middleware = CricketAgentMiddleware({"approved"})
    response = AIMessage(content="India scored 200 runs.")
    update = middleware.after_model(
        {
            "messages": [
                HumanMessage(content="What was the score?"),
                response,
            ]
        },
        None,
    )

    assert update is not None
    assert update["messages"][-1].content == (
        "I could not verify that from CricIntel's available data tools."
    )


def test_tool_grounded_response_is_preserved() -> None:
    middleware = CricketAgentMiddleware({"approved"})
    update = middleware.after_model(
        {
            "messages": [
                HumanMessage(content="What was the score?"),
                ToolMessage(content="India scored 200", tool_call_id="call-1"),
                AIMessage(content="India scored 200."),
            ]
        },
        None,
    )

    assert update is None


def test_response_validation_caps_oversized_output() -> None:
    middleware = CricketAgentMiddleware({"approved"})
    update = middleware.after_model(
        {
            "messages": [
                HumanMessage(content="Hello"),
                AIMessage(content="x" * (MAX_RESPONSE_LENGTH + 1)),
            ]
        },
        None,
    )

    assert update is not None
    assert len(update["messages"][-1].content) == MAX_RESPONSE_LENGTH
