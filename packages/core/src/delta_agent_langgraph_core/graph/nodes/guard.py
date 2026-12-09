"""guard 节点：预算守卫 + 轮次 +1（§2.3，纯计算可安全重跑）。

本模块的「守卫」指的是每轮开始前的预算/轮次判定，
不是工具权限网关（后者属 tools/permissions.py）。

发射顺序（供 EventBridge 维护 current_turn）：
    内部 turn 标记 → budget_warning（若触发）。
"""

from __future__ import annotations

from typing import Any

from ...context.budget import BudgetPolicy
from ..emit import emit_agent_bind, emit_kind, emit_turn
from ..state import AgentState, RunLimits, error_payload

__all__ = ["guard_node", "make_guard_node"]


async def guard_node(state: AgentState, *, limits: RunLimits) -> dict[str, Any]:
    """轮前守卫：耗尽/预警判定 + 轮次递增。

    Args:
        state: 当前图状态。
        limits: 运行限制（闭包注入）。

    Returns:
        需写入 state 的通道增量（turn / budget / stop_*）。
    """
    # M3：worker 子图（agent 标签非空）先发一次 agent_bind 内部标记，
    # 桥接层按当前子图 ns 登记 ns→agent 映射（主图运行 agent 恒空，不发）。
    agent = str(state.get("agent") or "")
    if agent:
        emit_agent_bind(agent)

    turn = int(state.get("turn", 0)) + 1
    emit_turn(turn)

    # D-1：新一轮开一个在途调用槽（上一轮已结算标记不得跨轮复用导致跳过本轮模型调用）。
    in_flight = dict(state.get("in_flight", {}))
    in_flight["llm_call_id"] = None
    in_flight["llm_settled"] = False

    budget = dict(state.get("budget", {}))
    verdict = BudgetPolicy.check(budget, limits, warned=bool(budget.get("warned", False)))
    if verdict.exhausted:
        budget["warned"] = True
        emit_kind("budget_warning", turn=turn, used_pct=verdict.pct)
        return {
            "turn": turn,
            "budget": budget,
            "stop_reason": "budget",
            "stop_note": verdict.message,
            "in_flight": in_flight,
        }

    if verdict.warn:
        budget["warned"] = True
        emit_kind("budget_warning", turn=turn, used_pct=verdict.pct)

    if turn > limits.max_turns:
        return {
            "turn": turn,
            "budget": budget,
            "stop_reason": "max_turns",
            # 对齐旧版 react.py：max_turns 走 error 事件（退出码 3 的判定依据）
            "stop_error": error_payload(f"已达最大轮次上限 {limits.max_turns}，终止运行"),
            "stop_note": "已达最大轮次上限",
            "in_flight": in_flight,
        }

    return {"turn": turn, "budget": budget, "in_flight": in_flight}


def make_guard_node(limits: RunLimits):
    """把 limits 绑定到 guard_node（供 builder 注册）。"""
    from functools import partial

    return partial(guard_node, limits=limits)
