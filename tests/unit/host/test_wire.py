"""WireAdapter 16 规则整形单测（M4/T10-4，A0.5 表逐项验收）。"""

from __future__ import annotations

import json
from typing import Any

from delta_agent_langgraph_host.wire import (
    WireAdapter,
    budget_exhausted_summary,
    usage_to_ts,
)
from delta_agent_langgraph_shared import (
    AgentError,
    AgentEvent,
    ConfirmRequest,
    ToolCall,
    ToolResult,
    UsageSummary,
)


async def _collect(events: list[AgentEvent]) -> list[dict[str, Any]]:
    async def _gen():
        for event in events:
            yield event

    return [item async for item in WireAdapter().translate(_gen())]


def test_usage_to_ts_cost_rename() -> None:
    """规则 10 辅函数：cost → costUsd；None → 零值兜底。"""
    assert usage_to_ts(UsageSummary(input_tokens=10, output_tokens=5, cost=0.25)) == {
        "inputTokens": 10,
        "outputTokens": 5,
        "costUsd": 0.25,
    }
    assert usage_to_ts(None) == {"inputTokens": 0, "outputTokens": 0, "costUsd": 0.0}


def test_rule1_synthetic_turn_start() -> None:
    """规则 1：turn 变化 → 合成 turn_start（同 turn 不重复）。"""
    events = [
        AgentEvent(type="text_delta", turn=1, text="a"),
        AgentEvent(type="text_delta", turn=1, text="b"),
        AgentEvent(type="text_delta", turn=2, text="c"),
    ]
    out = _sync_collect(events)
    assert out[0] == {"type": "turn_start", "turn": 1}
    assert out[1] == {"type": "text_delta", "text": "a"}
    assert out[3] == {"type": "turn_start", "turn": 2}


def _sync_collect(events: list[AgentEvent]) -> list[dict[str, Any]]:
    """同步收集（单事件无批拆时与 translate 等价）。"""
    out: list[dict[str, Any]] = []
    adapter = WireAdapter()
    for event in events:
        out.extend(adapter.translate_one(event))
    return out


def test_rule23_deltas_drop_turn() -> None:
    """规则 2/3：text_delta / thinking_delta 只留 text。"""
    out = _sync_collect(
        [
            AgentEvent(type="text_delta", turn=1, text="你好"),
            AgentEvent(type="thinking_delta", turn=1, text="想"),
        ]
    )
    assert out[1] == {"type": "text_delta", "text": "你好"}
    assert out[2] == {"type": "thinking_delta", "text": "想"}


def test_rule4_tool_call_start_args_json() -> None:
    """规则 4：arguments → argsJson + 解析成功附 args + 簿记（供规则 5 回填）。"""
    out = _sync_collect(
        [AgentEvent(
            type="tool_call_start",
            call=ToolCall(id="c1", name="read_file", arguments='{"path":"a.txt"}'),
        )]
    )
    call = out[0]["call"]
    assert call == {"id": "c1", "name": "read_file", "argsJson": '{"path":"a.txt"}',
                    "args": {"path": "a.txt"}}
    # 非法 JSON：args 省略，不炸流
    out2 = _sync_collect(
        [AgentEvent(
            type="tool_call_start",
            call=ToolCall(id="c2", name="run_command", arguments="{bad json"),
        )]
    )
    assert "args" not in out2[0]["call"]


def test_rule5_tool_result_content_and_bookkeeping() -> None:
    """规则 5：output → content；name/call 由簿记回填；meta 省略。"""
    adapter = WireAdapter()
    adapter.translate_one(AgentEvent(
        type="tool_call_start",
        call=ToolCall(id="c1", name="read_file", arguments="{}"),
    ))
    out = adapter.translate_one(AgentEvent(
        type="tool_result",
        result=ToolResult(call_id="c1", ok=True, output="文件内容"),
    ))[0]
    assert out["type"] == "tool_result"
    assert out["call"]["name"] == "read_file"
    assert out["result"] == {
        "callId": "c1", "name": "read_file", "ok": True, "content": "文件内容",
    }
    assert isinstance(out["ms"], int) and out["ms"] >= 0
    # 未簿记的孤立 result：name 空、ms=0、不炸流
    out2 = adapter.translate_one(AgentEvent(
        type="tool_result",
        result=ToolResult(call_id="ghost", ok=False, output="x", error="不存在"),
    ))[0]
    assert out2["result"]["name"] == "" and out2["ms"] == 0
    assert out2["result"]["error"] == "不存在"


def test_rule6_confirm_request_shape() -> None:
    """规则 6：去 turn，request 四字段同形（id/tool/args/reason）。"""
    out = _sync_collect([AgentEvent(
        type="confirm_request",
        request=ConfirmRequest(id="r1", tool="run_command", args={"cmd": "ls"}, reason="危险"),
    )])
    assert out[0] == {
        "type": "confirm_request",
        "request": {"id": "r1", "tool": "run_command", "args": {"cmd": "ls"}, "reason": "危险"},
    }


def test_rule7_budget_warning_split() -> None:
    """规则 7：≥0.8 → alert(0.8)；≥1.0 → alert(1.0)+exhausted；usedCostPct 恒 0（A5-3）。"""
    out = _sync_collect([AgentEvent(type="budget_warning", used_pct=0.9)])
    assert out == [{
        "type": "budget_alert", "level": 0.8, "usedTokenPct": 0.9, "usedCostPct": 0.0,
    }]
    out2 = _sync_collect([AgentEvent(type="budget_warning", used_pct=1.2)])
    assert out2[0]["level"] == 1.0 and out2[0]["usedTokenPct"] == 1.0
    assert out2[1] == {
        "type": "budget_exhausted", "summary": budget_exhausted_summary(),
    }
    assert budget_exhausted_summary() == "预算耗尽，任务已安全停止。"


def test_rule89_compact_payloads() -> None:
    """规则 8/9：compact_start 载荷丢弃；compact_done 只留 beforeTokens/afterTokens。"""
    out = _sync_collect(
        [
            AgentEvent(type="compact_start"),
            AgentEvent(type="compact_done", before_tokens=9000, after_tokens=3000),
        ]
    )
    assert out[0] == {"type": "compact_start"}
    assert out[1] == {"type": "compact_done", "beforeTokens": 9000, "afterTokens": 3000}


def test_rule10_usage_summary() -> None:
    """规则 10：usage_summary → usage（cost → costUsd）。"""
    out = _sync_collect([AgentEvent(
        type="usage_summary",
        usage=UsageSummary(input_tokens=100, output_tokens=20, cost=0.5),
    )])
    assert out == [{
        "type": "usage", "usage": {"inputTokens": 100, "outputTokens": 20, "costUsd": 0.5},
    }]


def test_rule11_error_flattened() -> None:
    """规则 11：嵌套 error 拍平 {message, fatal}；retriable 丢弃。"""
    out = _sync_collect([AgentEvent(
        type="error", error=AgentError(message="上游失败", fatal=False, retriable=True),
    )])
    assert out == [{"type": "error", "message": "上游失败", "fatal": False}]


def test_rule12_done_usage_and_subagents() -> None:
    """规则 12：done 带 usage；agent 字段丢弃只计数；react 不带 subagents、模式图带。"""
    done = AgentEvent(type="done", usage=UsageSummary(input_tokens=1, output_tokens=1, cost=0.0))
    assert _sync_collect([done]) == [{
        "type": "done", "usage": {"inputTokens": 1, "outputTokens": 1, "costUsd": 0.0},
    }]
    # react 模式：即便观测到 agent 也不带 subagents
    react = WireAdapter()
    react.translate_one(AgentEvent(type="text_delta", turn=1, text="x", agent="sub:1"))
    out = react.translate_one(done)
    assert "subagents" not in out[0]
    # 模式图 run：done.subagents = 观测到的去重 agent 数（A5-8 仅模式图）
    mode = WireAdapter(mode_run=True)
    mode.translate_one(AgentEvent(type="text_delta", turn=1, text="x", agent="plan-execute:1"))
    mode.translate_one(AgentEvent(type="text_delta", turn=1, text="y", agent="plan-execute:1"))
    mode.translate_one(AgentEvent(type="text_delta", turn=1, text="z", agent="plan-execute:2"))
    out2 = mode.translate_one(done)
    assert out2[0]["subagents"] == 2


def test_rule16_agent_field_dropped() -> None:
    """规则 16：agent 字段不出现在任何线上事件（text_delta 仅 text）。"""
    out = _sync_collect([AgentEvent(type="text_delta", turn=1, text="x", agent="plan-execute:1")])
    assert out[1] == {"type": "text_delta", "text": "x"}
    assert json.dumps(out) .count("plan-execute") == 0


def test_confirm_index_batching() -> None:
    """confirm_index：连续 confirm_request 递增；非确认事件后新批归零。"""
    adapter = WireAdapter()
    request = ConfirmRequest(id="r1", tool="run_command", args={}, reason="r")
    confirm_event = AgentEvent(type="confirm_request", request=request)
    # hub._handle_event：每张 confirm_request 整形后取一次批内序号
    adapter.translate_one(confirm_event)
    assert adapter.confirm_index("confirm_request") == 0
    adapter.translate_one(confirm_event)
    assert adapter.confirm_index("confirm_request") == 1
    # 新批判定由 translate_one 驱动（非确认事件后归零）
    adapter.translate_one(AgentEvent(type="text_delta", text="x"))
    assert adapter.confirm_index("confirm_request") == 0


async def test_translate_async_passthrough() -> None:
    """translate：AsyncIterator 逐事件整形（与 translate_one 同口径）。"""
    events = [AgentEvent(type="text_delta", turn=1, text="a"), AgentEvent(type="done", turn=1)]
    out = await _collect(events)
    assert [item["type"] for item in out] == ["turn_start", "text_delta", "done"]
