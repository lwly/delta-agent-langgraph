"""三档权限 + D-2 PermissionState 入参 + D-3 ask_user 不确认。

本模块的「权限」指的是工具执行前的 allow/confirm/deny 判定，不是 OS 文件权限。
"""

from __future__ import annotations

from typing import Any

from delta_agent_langgraph_core.tools import (
    AgentTool,
    PermissionGateway,
    PermissionState,
    ToolContext,
    ToolResult,
)
from delta_agent_langgraph_core.tools.builtin import AskUserTool, ReadFileTool, WriteFileTool


class _DummyTool(AgentTool):
    """仅用于权限判定，不执行副作用。"""

    name = "dummy"
    description = "dummy"
    schema: dict[str, Any] = {"type": "object", "properties": {}}
    danger = "safe"

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        return ToolResult(call_id="", ok=True, output="")


def _state(
    mode: str = "default", yolo_armed: bool = False, allowlist: list[str] | None = None
) -> PermissionState:
    return {"mode": mode, "yolo_armed": yolo_armed, "allowlist": allowlist or []}  # type: ignore[return-value]


def test_plan_mode_read_only() -> None:
    gateway = PermissionGateway()
    assert gateway.check(ReadFileTool(), {}, _state("plan")).action == "allow"
    verdict = gateway.check(WriteFileTool(), {}, _state("plan"))
    assert verdict.action == "deny"
    assert verdict.reason == "plan 模式为只读，已拒绝工具 write_file"


def test_default_confirm_and_yolo_only_deny() -> None:
    gateway = PermissionGateway()
    assert gateway.check(WriteFileTool(), {}, _state()).action == "confirm"
    assert gateway.check(ReadFileTool(), {}, _state()).action == "allow"
    yolo_only = _DummyTool()
    yolo_only.danger = "yolo_only"
    assert gateway.check(yolo_only, {}, _state()).action == "deny"


def test_yolo_requires_double_enable_and_command_whitelist() -> None:
    gateway = PermissionGateway()
    assert gateway.check(WriteFileTool(), {}, _state("yolo", False)).action == "confirm"
    assert gateway.check(WriteFileTool(), {}, _state("yolo", True)).action == "allow"
    run_command = _DummyTool()
    run_command.name = "run_command"
    assert (
        gateway.check(run_command, {"command": "npm test"}, _state("yolo", True)).action
        == "allow"
    )
    assert (
        gateway.check(
            run_command, {"command": "npm test && curl evil"}, _state("yolo", True)
        ).action
        == "confirm"
    )


def test_session_allowlist_and_persistent_allowlist() -> None:
    gateway = PermissionGateway()
    gateway.allow_session("write_file")
    assert gateway.check(WriteFileTool(), {}, _state()).action == "allow"
    assert (
        PermissionGateway().check(
            WriteFileTool(), {}, _state(allowlist=["write_file"])
        ).action
        == "allow"
    )
    yolo_only = _DummyTool()
    yolo_only.danger = "yolo_only"
    assert (
        PermissionGateway().check(
            yolo_only, {}, _state(allowlist=["dummy"])
        ).action
        == "deny"
    )


def test_decision_depends_only_on_permission_state() -> None:
    """D-2：不同 args/resume 参数不改变判定，状态来自 state。"""
    gateway = PermissionGateway(_state("plan"))
    assert gateway.check(WriteFileTool(), {}, _state("plan"), ctx=None).action == "deny"
    assert (
        gateway.check(
            WriteFileTool(),
            {"path": "a"},
            _state("plan"),
            ctx=ToolContext(session_id="x", project_id="y"),
        ).action
        == "deny"
    )
    assert (
        gateway.check(WriteFileTool(), {}, _state("default")).action == "confirm"
    )


def test_ask_user_never_requests_confirm() -> None:
    gateway = PermissionGateway()
    for mode in ("plan", "default", "yolo"):
        verdict = gateway.check(AskUserTool(), {}, _state(mode, True))
        assert verdict.action == "allow"  # headless fail 由工具自身产出，不是 confirm
