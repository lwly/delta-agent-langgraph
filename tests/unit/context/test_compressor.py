"""T12 验收：80% 触发 / <55% 目标 / 保留 6 轮 / 轮次边界 / compact_* 事件。

本模块的「快照」指的是 ``tests/fixtures/snapshots/compact.json`` 中的确定性压缩结果，
不是运行时事件流快照（后者属 T04/T14）。
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from delta_agent_langgraph_core.context import (
    ContextCompressor,
    TokenEstimator,
    project_working_set,
)
from delta_agent_langgraph_core.graph.nodes.compact import run_compaction
from delta_agent_langgraph_shared import AgentEvent, Message

_SNAPSHOT = Path(__file__).parents[2] / "fixtures" / "snapshots" / "compact.json"


def user(text: str) -> Message:
    return Message(role="user", content=text)


def _is_turn_boundary(message: Message) -> bool:
    return (message.role == "user" and message.tool_call_id is None) or (
        message.role == "assistant" and bool(message.tool_calls)
    )


def test_token_estimator_legacy_rule() -> None:
    estimator = TokenEstimator()
    assert estimator.estimate("你好") == 2
    assert estimator.estimate("abcd") == 2  # ceil(4/3)
    assert estimator.estimate("你好abcd") == 4  # 2 CJK + ceil(4/3)
    assert estimator.estimate_messages([user("你好")]) == 6  # +4
    with_call = Message(
        role="assistant",
        content="",
        tool_calls=[],
    )
    assert estimator.estimate_messages([with_call]) == 4


async def test_no_trigger_below_threshold() -> None:
    compressor = ContextCompressor(window_tokens=1000)
    messages = [user("a" * 300)]
    snapshot = copy.deepcopy(messages)
    result = await compressor.maybe_compact(messages)
    assert result.triggered is False
    assert result.compacted is messages
    assert messages == snapshot
    assert compressor.compactions == []


async def test_trigger_keeps_recent_six_turns_and_originals_untouched() -> None:
    compressor = ContextCompressor(window_tokens=2400, trigger_pct=0.8, target_pct=0.55)
    messages = [user("a" * 6000)] + [user(f"turn {i}") for i in range(10)]
    snapshot = copy.deepcopy(messages)
    result = await compressor.maybe_compact(messages)

    assert result.triggered is True
    assert result.before_tokens >= 0.8 * compressor.window_tokens
    assert messages == snapshot
    assert result.compacted[0].role == "user"
    assert result.compacted[0].content.startswith("【历史压缩摘要】")
    kept = result.compacted[1:]
    assert [m.content for m in kept] == [f"turn {i}" for i in range(4, 10)]
    assert "a" * 200 in result.compacted[0].content
    assert result.summary_upto == len(messages) - len(kept) == 5
    assert _is_turn_boundary(messages[result.summary_upto])
    assert project_working_set(messages, result.summary, result.summary_upto) == result.compacted
    assert len(compressor.compactions) == 1
    assert compressor.compactions[0].summary_upto == result.summary_upto


async def test_target_pct_trims_oldest_kept_turns_at_boundary() -> None:
    compressor = ContextCompressor(window_tokens=1000, trigger_pct=0.8, target_pct=0.55)
    messages = [user("a" * 297) for _ in range(8)]
    result = await compressor.maybe_compact(messages)
    assert result.triggered is True
    assert result.after_tokens < result.before_tokens
    kept = result.compacted[1:]
    assert result.summary_upto == len(messages) - len(kept)
    if result.summary_upto < len(messages):
        assert _is_turn_boundary(messages[result.summary_upto])
    assert len(kept) == 1 or result.after_tokens < 0.55 * compressor.window_tokens


async def test_rolling_summary_carries_forward() -> None:
    compressor = ContextCompressor(window_tokens=2400, trigger_pct=0.8)
    first = [user("a" * 6000)] + [user(f"early {i}") for i in range(10)]
    result1 = await compressor.maybe_compact(first)
    assert result1.triggered is True
    second = [*result1.compacted, user("b" * 6000), user("newest turn")]
    result2 = await compressor.maybe_compact(second)
    assert result2.triggered is True
    assert "early 4" in result2.summary
    assert "b" * 200 in result2.summary


async def test_tool_messages_do_not_start_new_turn() -> None:
    compressor = ContextCompressor(window_tokens=500, trigger_pct=0.8)
    messages = [
        user("a" * 1200),
        Message(role="assistant", content="", tool_calls=[]),
        Message(role="tool", content="obs1", tool_call_id="c1"),
        user("最后一条用户消息"),
    ]
    result = await compressor.maybe_compact(messages)
    assert result.triggered is True
    assert result.compacted[-1].content == "最后一条用户消息"
    assert _is_turn_boundary(messages[result.summary_upto])


async def test_compact_node_emits_legacy_aligned_events() -> None:
    events: list[dict[str, Any]] = []
    messages = [user("a" * 6000)] + [user(f"turn {i}") for i in range(10)]
    original = copy.deepcopy(messages)
    update = await run_compaction(
        {"messages": messages, "turn": 7},
        compressor=ContextCompressor(window_tokens=2400),
        emit=lambda event: events.append(event.model_dump(by_alias=True)),
    )
    assert set(update) == {"summary", "summary_upto"}
    assert messages == original  # messages 通道不删不改
    assert [event["type"] for event in events] == ["compact_start", "compact_done"]
    assert events[0]["turn"] == 7
    assert isinstance(events[0]["beforeTokens"], int)
    assert isinstance(events[1]["afterTokens"], int)
    assert events[1]["text"] == update["summary"]
    # 载荷字段别名集合与 AgentEvent 完全一致，无新增类型/字段。
    aliases = {field.alias for field in AgentEvent.model_fields.values()}
    assert set(events[0]) == aliases
    assert set(events[1]) == aliases
    assert {event["type"] for event in events} <= {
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
    }


async def test_compact_snapshot_matches_golden() -> None:
    golden = json.loads(_SNAPSHOT.read_text(encoding="utf-8"))
    messages = [user(golden["input"]["early"]) ] + [
        user(f"turn {i}") for i in range(golden["input"]["recent_turns"])
    ]
    # M3：agent 为文档化可选字段（compact 事件恒 None），与 golden 比对时剔除。
    events: list[dict[str, Any]] = []
    update = await run_compaction(
        {"messages": messages, "turn": golden["input"]["turn"]},
        compressor=ContextCompressor(
            window_tokens=golden["input"]["window_tokens"],
            trigger_pct=golden["input"]["trigger_pct"],
            target_pct=golden["input"]["target_pct"],
            keep_recent_turns=golden["input"]["keep_recent_turns"],
        ),
        emit=lambda event: events.append(
            {k: v for k, v in event.model_dump(by_alias=True).items() if k != "agent"}
        ),
    )
    assert update == {
        "summary": golden["result"]["summary"],
        "summary_upto": golden["result"]["summary_upto"],
    }
    assert events == golden["events"]
    kept = messages[update["summary_upto"] :]
    assert [message.content for message in kept] == golden["result"]["kept"]
