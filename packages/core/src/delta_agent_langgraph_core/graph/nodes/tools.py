"""tools 节点：并行执行 + tool_result ×N + todos 回写（§2.3/N10/D-1）。

本模块的「工具执行」指的是 interrupt 之后由 ToolRegistry.execute_batch 统一调度
的副作用点（文件写入/子进程/网络），不是 gate 的判定或 confirm 的裁决。

D-1 幂等：执行前按 in_flight.tool_call_ids + ResultStore 查已落库结果，命中则回放
不重跑；执行后写回 ResultStore 供断点恢复。ask_user 的 fail 也在此节点产出
（D-3：图侧不拦截、不转 confirm_request）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Protocol

from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig

from ...tools.base import ToolContext, ToolPlan
from ...tools.registry import ToolRegistry
from ..emit import emit_kind
from ..state import AgentState, RunLimits

__all__ = ["InMemoryResultStore", "ResultStore", "make_tools_node", "tools_node"]


class ResultStore(Protocol):
    """D-1 工具结果落库口（T08 由 SessionResultStore 持久化，跨进程回放）。"""

    async def get_result(self, call_id: str) -> dict[str, Any] | None:
        """按 call_id 取已落库结果；未命中返回 None。"""
        ...

    async def put_result(self, call_id: str, result: dict[str, Any]) -> None:
        """写入工具结果（应立即持久化，覆盖 kill 窗口）。"""
        ...


class InMemoryResultStore:
    """进程内结果存储（测试/无库兜底；生产用 SessionResultStore）。"""

    def __init__(self) -> None:
        self._results: dict[str, dict[str, Any]] = {}

    async def get_result(self, call_id: str) -> dict[str, Any] | None:
        """取结果；未命中返回 None。"""
        return self._results.get(call_id)

    async def put_result(self, call_id: str, result: dict[str, Any]) -> None:
        """写入结果。"""
        self._results[call_id] = result


async def tools_node(
    state: AgentState,
    *,
    registry: ToolRegistry,
    limits: RunLimits,
    result_store: ResultStore,
    ask_user_responder: Any | None = None,
    # langgraph 节点 config 注入要求字面注解 "Optional[RunnableConfig]"（PEP 604 不识别）
    config: Optional[RunnableConfig] = None,  # noqa: UP045
    ask_user_factory: Any | None = None,
    memory_factory: Any | None = None,
    skill_factory: Any | None = None,
    project_id_provider: Any | None = None,
) -> dict[str, Any]:
    """执行 plan 中的工具并回喂 ToolMessage。

    Args:
        state: 当前图状态（plan / todos / permission）。
        registry: 工具注册表。
        limits: 运行限制（提供 session_id / project_root 兜底口径）。
        result_store: D-1 结果存储（回放已落库调用）。
        ask_user_responder: 交互式提问通道（无会话上下文口径）；headless=None 时工具返回旧版 fail。
        config: LangGraph 注入的运行配置（M4：configurable.session_id 优先）。
        ask_user_factory: 按会话 id 解析提问通道（host 多会话口径；与 responder 二选一）。
        memory_factory: 按 session_id 解析 MemoryStore（M4 四记忆工具依赖）。
        skill_factory: 按 session_id 解析 SkillState（M4 两 Skill 工具依赖）。
        project_id_provider: 按 session_id 解析项目 id（记忆 scope）。

    Returns:
        messages（ToolMessage×N）/ todos / in_flight 通道增量。
    """
    turn = int(state.get("turn", 0))
    plan: list[ToolPlan] = [dict(entry) for entry in state.get("plan", [])]
    in_flight = dict(state.get("in_flight", {}))
    settled = list(in_flight.get("tool_call_ids", []))

    # D-1：已落库的结果直接回放，不重跑副作用。
    for entry in plan:
        if entry["call_id"] in settled:
            stored = await result_store.get_result(entry["call_id"])
            if stored is not None:
                entry["action"] = "resolved"
                entry["resolved"] = stored

    # M4：session 上下文解析（configurable.session_id 由 runner.config 注入）。
    session_id = str(
        (config or {}).get("configurable", {}).get("session_id") or limits.session_id
    )
    project_id = (
        str(project_id_provider(session_id))
        if project_id_provider is not None
        else limits.project_id
    ) or limits.project_id
    effective_ask_user = ask_user_responder
    if effective_ask_user is None and ask_user_factory is not None:
        effective_ask_user = ask_user_factory(session_id)

    ctx = ToolContext(
        session_id=session_id,
        project_id=project_id,
        project_root=Path(limits.project_root),
        todos=list(state.get("todos", [])),
        ask_user=effective_ask_user,
        memory=memory_factory(session_id) if memory_factory is not None else None,
        skills=skill_factory(session_id) if skill_factory is not None else None,
    )
    results = await registry.execute_batch(plan, ctx)

    tool_messages: list[ToolMessage] = []
    executed_ids: list[str] = []
    for result in results:
        emit_kind("tool_result", turn=turn, result=result)
        await result_store.put_result(result.call_id, result.model_dump(by_alias=True))
        if result.call_id not in settled:
            executed_ids.append(result.call_id)
        tool_messages.append(ToolMessage(content=result.output, tool_call_id=result.call_id))

    in_flight["tool_call_ids"] = list(dict.fromkeys([*settled, *executed_ids]))
    return {
        "messages": tool_messages,
        "todos": list(ctx.todos),
        "in_flight": in_flight,
    }


def make_tools_node(
    registry: ToolRegistry,
    limits: RunLimits,
    result_store: ResultStore,
    ask_user_responder: Any | None = None,
    *,
    ask_user_factory: Any | None = None,
    memory_factory: Any | None = None,
    skill_factory: Any | None = None,
    project_id_provider: Any | None = None,
):
    """把运行时依赖绑定到 tools_node（供 builder 注册）。"""
    from functools import partial

    return partial(
        tools_node,
        registry=registry,
        limits=limits,
        result_store=result_store,
        ask_user_responder=ask_user_responder,
        ask_user_factory=ask_user_factory,
        memory_factory=memory_factory,
        skill_factory=skill_factory,
        project_id_provider=project_id_provider,
    )
