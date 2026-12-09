"""未登记 MCP 工具按 exec 档判定（§8 红线 7，T07 权限口径）。"""

from __future__ import annotations

from delta_agent_langgraph_core.tools.base import AgentTool, ToolContext
from delta_agent_langgraph_core.tools.permissions import (
    TOOL_CAPABILITY,
    PermissionGateway,
    PermissionState,
)


class StubMcpTool(AgentTool):
    """模拟未登记的 MCP 工具（桥接后按名判定，无 TOOL_CAPABILITY 表项）。"""

    name = "mcp__srv__echo"
    description = "mcp stub"
    schema: dict = {"type": "object", "properties": {}}

    async def execute(self, args: dict, ctx: ToolContext) -> object:  # noqa: D102
        raise NotImplementedError


def make_state(mode: str, armed: bool = False) -> PermissionState:
    return {"mode": mode, "yolo_armed": armed, "allowlist": []}  # type: ignore[dict-item]


def test_mcp_tool_not_in_capability_table() -> None:
    """MCP 契约名不在内置能力表中 → 走未登记回退 exec。"""
    assert "mcp__srv__echo" not in TOOL_CAPABILITY
    assert TOOL_CAPABILITY.get("mcp__srv__echo", "exec") == "exec"


def test_plan_mode_denies_mcp_tool() -> None:
    """plan 模式：exec 档 → deny（MCP 工具视为非只读）。"""
    gateway = PermissionGateway(make_state("plan"))
    decision = gateway.check(
        StubMcpTool(), {}, make_state("plan"), ToolContext(session_id="t", project_id="t")
    )
    assert decision.action == "deny"
    assert decision.reason is not None and "plan" in decision.reason


def test_default_mode_allows_mcp_tool() -> None:
    """default 模式：exec 档但 danger=safe → allow（执行期不强制确认）。"""
    gateway = PermissionGateway(make_state("default"))
    decision = gateway.check(
        StubMcpTool(), {}, make_state("default"), ToolContext(session_id="t", project_id="t")
    )
    assert decision.action == "allow"


def test_yolo_mode_allows_mcp_tool() -> None:
    """yolo 武装：非 run_command 的 MCP 工具直接 allow。"""
    gateway = PermissionGateway(make_state("yolo", armed=True))
    decision = gateway.check(
        StubMcpTool(),
        {},
        make_state("yolo", True),
        ToolContext(session_id="t", project_id="t"),
    )
    assert decision.action == "allow"
