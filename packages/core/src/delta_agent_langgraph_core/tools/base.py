"""AgentTool 抽象、ToolContext、ToolPlan 与工具结果助手。

本模块的「工具上下文」指的是执行期注入的会话标识、取消信号、工作目录与待办清单，
不是图 state 的运行时通道（后者必须可序列化，运行时对象不入 state，§8 红线 4）。

失败不抛出中断主循环：统一以 ``fail(...) → ToolResult(ok=False)`` 回喂 Observation。
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict

from pydantic import ConfigDict, Field

from delta_agent_langgraph_shared import ConfirmRequest, ToolResult
from delta_agent_langgraph_shared.types import CamelModel

ToolDanger = Literal["safe", "confirm", "yolo_only"]
ConfirmResponder = Callable[[ConfirmRequest], Awaitable["ConfirmResult"]]
AskUserResponder = Callable[[str, list[str] | None], Awaitable[str]]


class ConfirmResult(CamelModel):
    """确认恢复载荷：approved=False 拒绝；args 有值表示编辑参数后批准。"""

    approved: bool
    reason: str | None = None
    args: dict[str, Any] | None = None


class ToolContext(CamelModel):
    """工具执行上下文（运行时对象经闭包注入，不入 state）。

    M4（T10-2）新增 ``memory`` / ``skills`` 两个可选运行时句柄：save_memory /
    recall_memory / load_skill / unload_skill 四工具执行依赖；缺省 None = 未接入
    （headless / 旧调用方行为不变，四工具返回旧版同款 fail 文案）。
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    session_id: str
    project_id: str
    project_root: Path = Path(".")
    abort: asyncio.Event = Field(default_factory=asyncio.Event)
    todos: list[dict[str, str]] = Field(default_factory=list)
    ask_user: AskUserResponder | None = None
    confirm: ConfirmResponder | None = None
    default_timeout_ms: int | None = None
    memory: Any | None = None
    skills: Any | None = None


class ToolPlan(TypedDict):
    """gate 节点产出的单条执行计划（对齐设计 §2.2）。

    ``confirm_request`` / ``confirm_reason`` / ``confirm_args`` 为 T04 confirm 节点
    所需的 D-2 判定载荷，随检查点序列化；用 ``NotRequired`` 保持 T03 构造点兼容。
    """

    call_id: str
    name: str
    arguments: str
    args: dict[str, Any] | None
    action: Literal["execute", "resolved"]
    resolved: dict[str, Any] | None
    confirm_request: NotRequired[bool]
    confirm_reason: NotRequired[str]
    confirm_args: NotRequired[dict[str, Any] | None]


class AgentTool(ABC):
    """工具抽象基类：内置与后续 MCP 工具统一实现 execute。"""

    name: str
    description: str
    schema: dict[str, Any]
    danger: ToolDanger = "safe"

    @abstractmethod
    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        """执行工具；失败以 ToolResult(ok=False) 返回，不抛异常中断主循环。"""


def ok(output: str) -> ToolResult:
    """成功结果（call_id 由 registry 回填）。"""
    return ToolResult(call_id="", ok=True, output=output)


def fail(output: str, error: str | None = None) -> ToolResult:
    """失败结果：error 缺省取 output 全文（对齐旧版 fail 行为）。"""
    return ToolResult(call_id="", ok=False, output=output, error=error or output)
