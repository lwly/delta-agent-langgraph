"""权限网关：plan / default / yolo 三档判定（D-2 入 state，D-3 ask_user 口径）。

本模块的「权限」指的是工具执行前的 allow/confirm/deny 判定，
不是操作系统文件权限，也不是 interrupt 机制本身（confirm 节点属 T04）。

D-2：`check()` 只读 ``PermissionState``（图状态的一部分，随检查点恢复），
不读 resume 参数；会话级「本会话不再询问」为网关实例内可变状态。
D-3：`ask_user` 不复用 ``confirm_request``；headless 无提问通道时由工具自身
返回旧版同款 fail 错误，本网关不对其发 confirm。
"""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from delta_agent_langgraph_shared.types import CamelModel

from .base import AgentTool, ToolContext
from .sandbox import command_allowlist

Capability = Literal["read", "write", "exec"]
PermissionMode = Literal["plan", "default", "yolo"]


class PermissionState(TypedDict):
    """图状态中的权限镜像（D-2：随检查点恢复，resume 参数不覆盖）。"""

    mode: PermissionMode
    yolo_armed: bool
    allowlist: list[str]


#: 工具 → 能力档；未登记工具一律按最严格的 exec 处理（MCP 接入 T07 同口径）。
TOOL_CAPABILITY: dict[str, Capability] = {
    "read_file": "read",
    "list_dir": "read",
    "glob_search": "read",
    "grep_search": "read",
    "web_fetch": "read",
    "todo_write": "read",
    "ask_user": "read",
    "write_file": "write",
    "edit_file": "write",
    "run_command": "exec",
    "run_tests": "exec",
}


class Decision(CamelModel):
    """判定结果：allow / confirm / deny。"""

    action: Literal["allow", "confirm", "deny"]
    reason: str | None = None


class PermissionGateway:
    """纯函数式权限判定 + 会话级白名单（不执行确认流）。"""

    def __init__(self, state: PermissionState | None = None) -> None:
        self.state: PermissionState = state or {
            "mode": "default",
            "yolo_armed": False,
            "allowlist": [],
        }
        self._session_allowed: set[str] = set()

    def allow_session(self, tool: str) -> None:
        """「本会话不再询问」：记入会话白名单。"""
        self._session_allowed.add(tool)

    def check(
        self,
        tool: AgentTool,
        args: dict[str, Any],
        state: PermissionState | None = None,
        ctx: ToolContext | None = None,
    ) -> Decision:
        """按传入的 PermissionState 判定；与任何 resume 参数无关。

        Args:
            tool: 待执行工具（name / danger 参与判定）。
            args: 已解析参数（仅 run_command 的 command 参与白名单判定）。
            state: D-2 入参；缺省用网关构造时的状态（测试/兜底用）。
            ctx: 保留签名对齐旧版，当前判定不依赖它（D-2 明确排除 resume 参数）。
        """
        del ctx
        effective = state or self.state
        capability = TOOL_CAPABILITY.get(tool.name, "exec")
        mode = effective["mode"]

        if mode == "plan":
            if capability == "read":
                return Decision(action="allow")
            return Decision(action="deny", reason=f"plan 模式为只读，已拒绝工具 {tool.name}")

        if mode == "yolo" and effective["yolo_armed"]:
            if tool.name == "run_command" and not command_allowlist(
                str(args.get("command", ""))
            ):
                return Decision(
                    action="confirm", reason="yolo 模式下白名单外命令仍需确认"
                )
            return Decision(action="allow")

        # default（含未武装的 yolo 降级）。yolo_only 拒绝先于白名单豁免。
        if tool.danger == "yolo_only":
            return Decision(action="deny", reason=f"工具 {tool.name} 需 yolo 双重开启后使用")
        if tool.name in self._session_allowed or tool.name in effective["allowlist"]:
            return Decision(action="allow")
        if tool.danger == "confirm":
            return Decision(action="confirm", reason=f"工具 {tool.name} 属高危操作，需要确认")
        return Decision(action="allow")
