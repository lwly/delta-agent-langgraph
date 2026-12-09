"""基础类型字段/别名单测（逐字段对齐旧版 types.py）。"""

from __future__ import annotations

from typing import get_args

from delta_agent_langgraph_shared.types import (
    AgentError,
    ConfirmRequest,
    Message,
    ToolCall,
    ToolResult,
    Usage,
    UsageSummary,
)


def test_camel_case_aliases_and_required_defaults() -> None:
    assert ToolCall(id="c1", name="read_file", arguments="{}").model_dump(by_alias=True) == {
        "id": "c1",
        "name": "read_file",
        "arguments": "{}",
    }
    assert ToolResult(call_id="c1", ok=True, output="x").model_dump(by_alias=True) == {
        "callId": "c1",
        "ok": True,
        "output": "x",
        "error": None,
    }
    assert Message(role="user", content="hi").model_dump(by_alias=True) == {
        "role": "user",
        "content": "hi",
        "toolCalls": None,
        "toolCallId": None,
    }
    assert Usage(input_tokens=1, output_tokens=2).model_dump(by_alias=True) == {
        "inputTokens": 1,
        "outputTokens": 2,
        "costUsd": None,
    }
    assert UsageSummary(input_tokens=1, output_tokens=2, cost=0.0).model_dump(by_alias=True) == {
        "inputTokens": 1,
        "outputTokens": 2,
        "cost": 0.0,
    }
    assert AgentError(message="x").model_dump(by_alias=True) == {
        "message": "x",
        "retriable": False,
        "fatal": False,
    }
    assert ConfirmRequest(id="q1", tool="write_file", args={"path": "a"}, reason="r").model_dump(
        by_alias=True
    ) == {"id": "q1", "tool": "write_file", "args": {"path": "a"}, "reason": "r"}


def test_engine_mode_and_session_kind_literals() -> None:
    from delta_agent_langgraph_shared.types import EngineMode, SessionKind

    assert get_args(EngineMode) == ("react", "plan_execute", "multi_agent")
    assert get_args(SessionKind) == ("interactive", "headless", "cron")
