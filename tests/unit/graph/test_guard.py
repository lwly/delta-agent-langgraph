"""T04：guard 预算边界 / 轮次上限 / 内部标记（§2.3）。"""

from __future__ import annotations

from delta_agent_langgraph_core.graph.nodes.guard import guard_node
from delta_agent_langgraph_core.graph.state import RunLimits, initial_state
from delta_agent_langgraph_shared import AgentEvent


async def _guard_state(**budget: object) -> dict:
    """构造 guard 输入 state。"""
    state = initial_state("test")
    state["turn"] = 1
    state["budget"] = {
        "input_tokens": int(budget.get("input_tokens", 0)),
        "output_tokens": int(budget.get("output_tokens", 0)),
        "cost": float(budget.get("cost", 0.0)),
        "warned": bool(budget.get("warned", False)),
    }
    return dict(state)


async def test_guard_warns_at_80_percent() -> None:
    """80% 预警边界：used_pct >= 0.8 且未 warned 时发 budget_warning。"""
    state = await _guard_state(input_tokens=160_000, output_tokens=0)
    result = await guard_node(state, limits=RunLimits(token_budget=200_000))  # type: ignore[arg-type]
    assert result["turn"] == 2
    assert result["budget"]["warned"] is True
    assert result.get("stop_reason", "") == ""


async def test_guard_exhausted_at_100_percent() -> None:
    """100% 耗尽边界：stop_reason=budget 且 note 与旧版一致。"""
    state = await _guard_state(input_tokens=200_000, output_tokens=0)
    result = await guard_node(state, limits=RunLimits(token_budget=200_000))  # type: ignore[arg-type]
    assert result["stop_reason"] == "budget"
    assert result["stop_note"] == "Token 预算耗尽：已用 200000/200000"


async def test_guard_no_warning_below_80_percent() -> None:
    """79% 不触发预警。"""
    state = await _guard_state(input_tokens=158_000, output_tokens=0)
    result = await guard_node(state, limits=RunLimits(token_budget=200_000))  # type: ignore[arg-type]
    assert result["budget"]["warned"] is False


async def test_guard_max_turns() -> None:
    """turn+1 > max_turns → stop_reason=max_turns + stop_error（退出码 3 依据）。"""
    state = await _guard_state()
    state["turn"] = 2
    result = await guard_node(state, limits=RunLimits(max_turns=2))  # type: ignore[arg-type]
    assert result["stop_reason"] == "max_turns"
    assert result["stop_note"] == "已达最大轮次上限"
    assert result["stop_error"]["message"] == "已达最大轮次上限 2，终止运行"


def test_turn_marker_is_internal_not_agent_event() -> None:
    """turn 内部标记 type='turn' 不在 11 类内（桥接层不泄漏）。"""
    allowed = set(AgentEvent.model_fields["type"].annotation.__args__)  # type: ignore[attr-defined]
    assert "turn" not in allowed
    assert "usage" not in allowed
