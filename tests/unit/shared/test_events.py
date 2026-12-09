"""AgentEvent 逐字段快照：与旧版 delta_agent_shared/events.py 完全一致。

本模块的「快照」指的是字段名/顺序/别名/默认值/type 字面量集合的契约断言，
不是运行时事件流的快照（后者属 T04）。

M3（T09）：``AgentEvent`` 末尾追加文档化可选字段 ``agent``（缺省 None，子图事件
由桥接层注入；主图事件恒 None，缺省序列化与旧版逐字段一致）。
"""

from __future__ import annotations

from typing import get_args

import pytest

from delta_agent_langgraph_shared.events import AgentEvent, StreamEvent

LEGACY_AGENT_EVENT_FIELDS = [
    "type",
    "turn",
    "text",
    "call",
    "result",
    "ms",
    "request",
    "used_pct",
    "before_tokens",
    "after_tokens",
    "usage",
    "error",
    # M3 新增（可选，末位）：子图事件 agent 标签；不在旧版 12 字段基线内。
    "agent",
]
LEGACY_AGENT_EVENT_TYPES = (
    "text_delta",
    "thinking_delta",
    "tool_call_start",
    "tool_result",
    "confirm_request",
    "budget_warning",
    "compact_start",
    "compact_done",
    "usage_summary",
    "error",
    "done",
)
LEGACY_STREAM_EVENT_TYPES = (
    "text_delta",
    "thinking_delta",
    "tool_call_delta",
    "tool_call_done",
    "usage",
    "done",
    "error",
)


def test_agent_event_field_names_and_order_match_legacy() -> None:
    assert list(AgentEvent.model_fields) == LEGACY_AGENT_EVENT_FIELDS


def test_agent_event_type_literals_are_exactly_eleven() -> None:
    assert get_args(AgentEvent.model_fields["type"].annotation) == LEGACY_AGENT_EVENT_TYPES
    assert len(get_args(AgentEvent.model_fields["type"].annotation)) == 11


@pytest.mark.parametrize("event_type", LEGACY_AGENT_EVENT_TYPES)
def test_each_type_constructs_with_only_type_and_dumps_all_none_fields(event_type: str) -> None:
    event = AgentEvent(type=event_type)  # type: ignore[arg-type]
    dumped = event.model_dump(by_alias=True)
    assert dumped == {
        "type": event_type,
        "turn": None,
        "text": None,
        "call": None,
        "result": None,
        "ms": None,
        "request": None,
        "usedPct": None,
        "beforeTokens": None,
        "afterTokens": None,
        "usage": None,
        "error": None,
        "agent": None,
    }


def test_agent_event_required_defaults_and_aliases_match_legacy() -> None:
    for name in LEGACY_AGENT_EVENT_FIELDS:
        field = AgentEvent.model_fields[name]
        if name == "type":
            assert field.is_required() is True
        else:
            assert field.is_required() is False
            assert field.default is None

    aliases = {name: AgentEvent.model_fields[name].alias for name in LEGACY_AGENT_EVENT_FIELDS}
    assert aliases == {
        "type": "type",
        "turn": "turn",
        "text": "text",
        "call": "call",
        "result": "result",
        "ms": "ms",
        "request": "request",
        "used_pct": "usedPct",
        "before_tokens": "beforeTokens",
        "after_tokens": "afterTokens",
        "usage": "usage",
        "error": "error",
        "agent": "agent",
    }


def test_agent_event_full_payload_snapshot_by_alias() -> None:
    event = AgentEvent(
        type="tool_result",
        turn=2,
        text="done",
        call={"id": "call-1", "name": "read_file", "arguments": '{"path":"a.txt"}'},
        result={"callId": "call-1", "ok": True, "output": "content", "error": None},
        ms=12,
        request={"id": "q-1", "tool": "write_file", "args": {"path": "a.txt"}, "reason": "高危"},
        used_pct=0.8,
        before_tokens=100,
        after_tokens=60,
        usage={"inputTokens": 10, "outputTokens": 5, "cost": 0.0},
        error={"message": "boom", "retriable": True, "fatal": False},
    )
    assert event.model_dump(by_alias=True) == {
        "type": "tool_result",
        "turn": 2,
        "text": "done",
        "call": {"id": "call-1", "name": "read_file", "arguments": '{"path":"a.txt"}'},
        "result": {"callId": "call-1", "ok": True, "output": "content", "error": None},
        "ms": 12,
        "request": {"id": "q-1", "tool": "write_file", "args": {"path": "a.txt"}, "reason": "高危"},
        "usedPct": 0.8,
        "beforeTokens": 100,
        "afterTokens": 60,
        "usage": {"inputTokens": 10, "outputTokens": 5, "cost": 0.0},
        "error": {"message": "boom", "retriable": True, "fatal": False},
        "agent": None,
    }


def test_agent_event_optional_agent_field_roundtrip() -> None:
    """M3：agent 字段缺省 None；显式子图标签可往返。"""
    default = AgentEvent(type="done").model_dump(by_alias=True)
    assert default["agent"] is None
    tagged = AgentEvent(type="text_delta", text="hi", agent="plan-execute:1")
    dumped = tagged.model_dump(by_alias=True)
    assert dumped["agent"] == "plan-execute:1"
    assert AgentEvent.model_validate(dumped).agent == "plan-execute:1"


def test_stream_event_types_match_legacy() -> None:
    assert get_args(StreamEvent.model_fields["type"].annotation) == LEGACY_STREAM_EVENT_TYPES
