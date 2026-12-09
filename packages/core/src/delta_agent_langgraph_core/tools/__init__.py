"""tools —— 内置工具、权限网关、路径沙箱与并行执行器。

本模块的「工具」指的是暴露给 LLM 的 11 个内置能力（read_file … ask_user），
不是 LangGraph 节点，也不是 MCP 服务器进程（MCP 接入属 T07）。
"""

from delta_agent_langgraph_shared import ToolResult

from .base import AgentTool, ConfirmResult, ToolContext, ToolDanger, ToolPlan, fail, ok
from .permissions import Decision, PermissionGateway, PermissionState
from .registry import CMD_CONCURRENCY, ToolRegistry
from .sandbox import SANDBOX, PathSandbox

__all__ = [
    "CMD_CONCURRENCY",
    "SANDBOX",
    "AgentTool",
    "ConfirmResult",
    "Decision",
    "PathSandbox",
    "PermissionGateway",
    "PermissionState",
    "ToolContext",
    "ToolDanger",
    "ToolPlan",
    "ToolRegistry",
    "ToolResult",
    "fail",
    "ok",
]
