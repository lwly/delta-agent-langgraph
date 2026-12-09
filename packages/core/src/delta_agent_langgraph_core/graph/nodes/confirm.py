"""confirm 节点：单 interrupt 携带 N 个 ConfirmRequest（§2.4/K3/D-2/D-3）。

本模块的「确认」指的是高危工具执行前的用户裁决中断，不是 ask_user 提问通道
（D-3：ask_user 由工具自身在 headless 下返回 fail，绝不进入本节点）。

红线（§8 红线 3）：interrupt() 必须是节点首条语句；之前零工作、零 custom 事件、
零副作用；不在 try/except 中包裹；不在循环内调用。resume 时节点从头重跑，
interrupt 直接返回 Command(resume=[...]) 的载荷列表，按索引映射回 plan。
"""

from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from delta_agent_langgraph_shared import ConfirmRequest, ToolResult

from ...tools.base import ToolPlan
from ...tools.registry import ToolRegistry
from ..state import AgentState

__all__ = ["confirm_node", "make_confirm_node", "build_confirm_requests"]


def build_confirm_requests(state: AgentState) -> list[ConfirmRequest]:
    """按 plan 顺序构造待确认请求（id 为 1-based 序号，稳定可重放）。"""
    requests: list[ConfirmRequest] = []
    for entry in state.get("plan", []):
        if not entry.get("confirm_request"):
            continue
        requests.append(
            ConfirmRequest(
                id=f"r{len(requests) + 1}",
                tool=entry["name"],
                args=dict(entry.get("confirm_args") or {}),
                reason=str(entry.get("confirm_reason") or "高危操作需要确认"),
            )
        )
    return requests


def _answer_value(answer: Any, key: str, default: Any = None) -> Any:
    """兼容 ConfirmResult（pydantic）/ dict 两种 resume 载荷。"""
    if hasattr(answer, key):
        return getattr(answer, key)
    if isinstance(answer, dict):
        return answer.get(key, default)
    return default


def _revalidate(entry: ToolPlan, args: dict[str, Any], registry: ToolRegistry) -> bool:
    """编辑参数后复验 required；缺字段则就地标记 invalid_args。"""
    tool = registry.get(entry["name"])
    required = list((tool.schema if tool else {}).get("required", []))
    missing = [key for key in required if key not in args]
    if missing:
        output = (
            f"invalid arguments for {entry['name']}: "
            f"missing required: {', '.join(missing)}"
        )
        entry["action"] = "resolved"
        entry["resolved"] = ToolResult(
            call_id=entry["call_id"], ok=False, output=output, error="invalid_args"
        ).model_dump(by_alias=True)
        return False
    entry["args"] = args
    return True


async def confirm_node(state: AgentState, *, registry: ToolRegistry) -> dict[str, Any]:
    """interrupt 首句 → 按序把裁决写回 plan。

    Args:
        state: 当前图状态（plan 含 gate 写入的 confirm_* 标记）。
        registry: 工具注册表（编辑参数后复验 required）。
    """
    requests = [
        request.model_dump(by_alias=True) for request in build_confirm_requests(state)
    ]
    answers = interrupt({"kind": "delta_confirm", "requests": requests})

    plan = [dict(entry) for entry in state.get("plan", [])]
    answer_list = list(answers or [])
    cursor = 0
    for entry in plan:
        if not entry.get("confirm_request"):
            continue
        answer = answer_list[cursor] if cursor < len(answer_list) else None
        cursor += 1
        approved = bool(_answer_value(answer, "approved", False))
        if not approved:
            entry["action"] = "resolved"
            entry["resolved"] = ToolResult(
                call_id=entry["call_id"],
                ok=False,
                output=f"用户拒绝了工具 {entry['name']} 的执行",
                error="rejected_by_user",
            ).model_dump(by_alias=True)
            continue
        edited = _answer_value(answer, "args", None)
        if isinstance(edited, dict):
            if not _revalidate(entry, edited, registry):
                continue
        entry["action"] = "execute"
        entry.pop("confirm_request", None)

    return {"plan": plan, "needs_input": False}


def make_confirm_node(registry: ToolRegistry):
    """把 registry 绑定到 confirm_node（供 builder 注册）。"""
    from functools import partial

    return partial(confirm_node, registry=registry)
