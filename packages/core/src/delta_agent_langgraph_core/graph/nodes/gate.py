"""gate 节点：tool_call_start ×N + 参数解析 + 权限三档判定（§2.3/N9）。

本模块的「闸门」指的是模型产出 tool_calls 后、confirm/tools 之前的纯判定：
先按序发射 tool_call_start（N9，保证 resume 不重跑 gate 时事件不重复），
再解析参数、识别未知工具、按 PermissionState 判定 allow/confirm/deny。

无 interrupt、无副作用；ask_user 一律 allow 直达 tools（D-3，不进 confirm）。
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage

from delta_agent_langgraph_shared import ToolCall, ToolResult

from ...tools.base import ToolPlan
from ...tools.permissions import PermissionGateway
from ...tools.registry import ToolRegistry
from ..emit import emit_kind
from ..state import AgentState

__all__ = ["gate_node", "make_gate_node"]


def _arguments_text(parsed: dict[str, Any] | None, raw: Any) -> str:
    """事件载荷的 arguments：合法 JSON 对象归一为稳定序列化串。"""
    if parsed is not None:
        return json.dumps(parsed, ensure_ascii=False)
    if isinstance(raw, str):
        return raw
    if isinstance(raw, dict):
        return json.dumps(raw, ensure_ascii=False)
    return json.dumps(raw or {}, ensure_ascii=False)


def _resolved(plan: ToolPlan, output: str, error: str) -> None:
    """把一条计划就地标记为已裁决（resolved）。"""
    plan["action"] = "resolved"
    plan["resolved"] = ToolResult(
        call_id=plan["call_id"], ok=False, output=output, error=error
    ).model_dump(by_alias=True)


async def gate_node(
    state: AgentState,
    *,
    registry: ToolRegistry,
    gateway: PermissionGateway,
) -> dict[str, Any]:
    """解析最新 AIMessage.tool_calls 并产出执行计划。

    Args:
        state: 当前图状态（含 messages / permission / turn）。
        registry: 工具注册表（判定未知工具）。
        gateway: 权限网关（读 state.permission，不依赖 resume 参数）。

    Returns:
        plan / needs_input 通道增量。
    """
    turn = int(state.get("turn", 0))
    latest = next(
        (m for m in reversed(state.get("messages", [])) if isinstance(m, AIMessage)),
        None,
    )
    calls = list(getattr(latest, "tool_calls", None) or [])
    plan: list[ToolPlan] = []
    needs_input = False
    permission = state.get("permission") or {
        "mode": "default",
        "yolo_armed": False,
        "allowlist": [],
    }

    for call in calls:
        call_id = str(call.get("id") or "")
        name = str(call.get("name") or "")
        raw_args = call.get("args")
        if isinstance(raw_args, dict):
            args: dict[str, Any] | None = raw_args
        elif isinstance(raw_args, str):
            try:
                loaded = json.loads(raw_args)
                args = loaded if isinstance(loaded, dict) else None
            except (TypeError, ValueError):
                args = None
        else:
            args = None

        arguments = _arguments_text(args, raw_args)
        emit_kind(
            "tool_call_start",
            turn=turn,
            call=ToolCall(id=call_id, name=name, arguments=arguments),
        )

        entry: ToolPlan = {
            "call_id": call_id,
            "name": name,
            "arguments": arguments,
            "args": args,
            "action": "execute",
            "resolved": None,
        }

        tool = registry.get(name)
        if tool is None:
            _resolved(
                entry,
                f"unknown tool: {name}. Available: {', '.join(registry.names())}",
                "unknown_tool",
            )
            plan.append(entry)
            continue
        if args is None:
            _resolved(
                entry,
                f"invalid arguments for {name}: arguments is not valid JSON object",
                "invalid_args",
            )
            plan.append(entry)
            continue

        decision = gateway.check(tool, args, state=permission)
        if decision.action == "deny":
            _resolved(
                entry, decision.reason or f"permission denied for {name}", "permission_denied"
            )
            plan.append(entry)
            continue
        if decision.action == "confirm":
            entry["confirm_request"] = True
            entry["confirm_reason"] = decision.reason or f"工具 {name} 需要确认"
            entry["confirm_args"] = args
            needs_input = True
        plan.append(entry)

    return {"plan": plan, "needs_input": needs_input}


def make_gate_node(registry: ToolRegistry, gateway: PermissionGateway):
    """把运行时依赖绑定到 gate_node（供 builder 注册）。"""
    from functools import partial

    return partial(gate_node, registry=registry, gateway=gateway)
