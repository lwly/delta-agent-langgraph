"""finish 节点：终止序列（§2.6 表尾，逐条对齐旧版 _finish L213–222）。

本模块的「收口」指的是成功/预算耗尽/轮次上限/上游失败四条路径的
text_delta → usage_summary → done 事件序列，不是图结束本身（边指向 END）。

事件顺序：error（若有）→ text_delta(note，若有) → usage_summary → done；
任何路径 done 唯一且为最后一个事件。
"""

from __future__ import annotations

from typing import Any

from delta_agent_langgraph_shared import AgentError, UsageSummary

from ..emit import emit_kind
from ..state import AgentState

__all__ = ["finish_node", "make_finish_node"]


def _usage_of(state: AgentState) -> UsageSummary:
    """从 state.budget 构造累计用量（cost 恒 0.0，旧版口径）。"""
    budget = state.get("budget", {})
    return UsageSummary(
        input_tokens=int(budget.get("input_tokens", 0)),
        output_tokens=int(budget.get("output_tokens", 0)),
        cost=float(budget.get("cost", 0.0)),
    )


async def finish_node(state: AgentState) -> dict[str, Any]:
    """按 stop_* 通道发射终止序列。

    Args:
        state: 当前图状态（含 stop_reason / stop_note / stop_error / budget）。
    """
    turn = int(state.get("turn", 0))
    stop_error = state.get("stop_error")
    if stop_error:
        emit_kind(
            "error",
            turn=turn,
            error=AgentError(
                message=str(stop_error.get("message") or "unknown error"),
                retriable=bool(stop_error.get("retriable", False)),
                fatal=bool(stop_error.get("fatal", False)),
            ),
        )

    note = str(state.get("stop_note") or "")
    if note:
        emit_kind("text_delta", turn=turn, text=note)

    usage = _usage_of(state)
    emit_kind("usage_summary", turn=turn, usage=usage)
    emit_kind("done", turn=turn, usage=usage)
    return {}


def make_finish_node():
    """finish 节点无外部依赖，直接返回函数本身。"""
    return finish_node
