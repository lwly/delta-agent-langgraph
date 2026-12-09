"""ModeGraphFactory：按模式编译模式图（T09-3）。

本模块的「模式图工厂」指的是把七节点 ReAct 编译产物注册为 worker 执行单元并
按 ``mode`` 装配 planner/dispatch/collect/checker/finish 的入口，不是多引擎
（MVP 图完全复用），也不是 CLI 命令工厂。

红线：仅使用 LangGraph 低阶原语（StateGraph/Send/Command/checkpointer）；
worker 为预案形态（wrapper ``ainvoke`` + 手动 checkpoint_ns，spike (m)）。
"""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver

from delta_agent_langgraph_shared import DeltaError, EngineMode

from ...context import ContextCompressor
from ...prompts import PromptAssembler
from ...session.tasks import PlanTaskStore
from ...tools.permissions import PermissionGateway
from ...tools.registry import ToolRegistry
from ..builder import build_react_graph
from ..nodes.tools import ResultStore
from ..state import RunLimits
from .multi_agent import build_multi_agent_graph
from .plan_execute import build_plan_execute_graph

__all__ = ["build_mode_graph"]


def build_mode_graph(
    mode: EngineMode,
    *,
    model: BaseChatModel,
    registry: ToolRegistry,
    limits: RunLimits,
    assembler: PromptAssembler,
    compressor: ContextCompressor,
    checkpointer: BaseCheckpointSaver,
    tasks: PlanTaskStore,
    gateway: PermissionGateway | None = None,
    result_store: ResultStore | None = None,
    ask_user_responder: Any | None = None,
    ask_user_factory: Any | None = None,
    memory_factory: Any | None = None,
    skill_factory: Any | None = None,
    project_id_provider: Any | None = None,
) -> Any:
    """按模式编译模式图（react 模式不走本工厂，由 runner 直接使用 MVP 图）。

    Args:
        mode: ``plan_execute`` / ``multi_agent``。
        model / registry / limits / assembler / compressor: 与 MVP 图同一套运行时依赖。
        checkpointer: 共享检查点（worker 子图 ns = worker:{agent}:{nonce}）。
        tasks: tasks 表产品记录 store（Send 模型不需要 claim/租约）。
        gateway / result_store / ask_user_responder: 透传给 MVP 图。
        ask_user_factory / memory_factory / skill_factory / project_id_provider:
            M4 会话级运行时句柄工厂（透传给 MVP 图）。

    Raises:
        DeltaError: mode 未知或 tasks 缺失。
    """
    builder_missing = mode not in ("plan_execute", "multi_agent")
    if builder_missing:
        raise DeltaError(f"未知执行模式: {mode}", code="unknown_mode")
    if tasks is None:
        raise DeltaError("模式图需要 tasks store", code="tasks_required")
    react_compiled = build_react_graph(
        model,
        registry,
        limits,
        assembler,
        compressor,
        checkpointer=checkpointer,
        gateway=gateway,
        result_store=result_store,
        ask_user_responder=ask_user_responder,
        ask_user_factory=ask_user_factory,
        memory_factory=memory_factory,
        skill_factory=skill_factory,
        project_id_provider=project_id_provider,
    )
    if mode == "multi_agent":
        return build_multi_agent_graph(
            model=model,
            limits=limits,
            assembler=assembler,
            tasks=tasks,
            react_compiled=react_compiled,
            checkpointer=checkpointer,
        )
    return build_plan_execute_graph(
        model=model,
        limits=limits,
        assembler=assembler,
        tasks=tasks,
        react_compiled=react_compiled,
        checkpointer=checkpointer,
    )
