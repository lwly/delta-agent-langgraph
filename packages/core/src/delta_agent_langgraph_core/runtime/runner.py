"""AgentRunner：图运行编排（thread config、hydrate、run / resume / continue）。

本模块的「运行器」指的是把编译图包装为会话级运行入口（run/resume/continue_run），
不是 LangGraph 内部执行器，也不是 CLI 的 REPL 循环。

硬契约：``thread_id = sessionId``（checkpoint_ns = ""）；``aget_state`` 可读
next/messages（US-L04）。D-2：权限状态随检查点恢复 —— ``run`` 的 permission
参数仅在**空线程首次运行**时写入初始 state；``continue_run`` 无任何权限覆写入口。

M3（T09）：``run`` / ``continue_run`` 按 ``mode`` 选图 —— react 走 MVP 七节点图，
plan_execute / multi_agent 经 ``build_mode_graph`` 惰性编译并缓存；``astream``
恒开 ``subgraphs=True``（唯一开启位置，红线 B3-2）；模式图桥接上下文
``suppress_subgraph_terminal=True``（worker 级 done/usage_summary 抑制）。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Command

from delta_agent_langgraph_shared import AgentEvent, ConfirmRequest, DeltaError, UsageSummary

if TYPE_CHECKING:
    from ..session.tasks import PlanTaskStore

from ..context import ContextCompressor
from ..graph import BridgeContext, EventBridge, RunLimits, build_react_graph, initial_state
from ..graph.nodes.tools import InMemoryResultStore, ResultStore
from ..prompts import PromptAssembler
from ..tools.permissions import PermissionGateway, PermissionState
from ..tools.registry import ToolRegistry

__all__ = ["AgentRunner", "PendingRun"]

_STREAM_MODE = ["messages", "custom", "updates"]


@dataclass
class PendingRun:
    """未完成运行快照：待确认请求 + 下一步节点。"""

    next_nodes: tuple[str, ...] = ()
    requests: list[ConfirmRequest] = field(default_factory=list)
    checkpoint_id: str | None = None


class AgentRunner:
    """图运行入口（惰性编译并缓存；实例级复用检查点）。"""

    def __init__(
        self,
        model: BaseChatModel,
        registry: ToolRegistry,
        limits: RunLimits,
        assembler: PromptAssembler,
        compressor: ContextCompressor,
        checkpointer: BaseCheckpointSaver,
        *,
        gateway: PermissionGateway | None = None,
        result_store: ResultStore | None = None,
        ask_user_responder: Any | None = None,
        ask_user_factory: Any | None = None,
        memory_factory: Any | None = None,
        skill_factory: Any | None = None,
        project_id_provider: Any | None = None,
        tasks: PlanTaskStore | None = None,
    ) -> None:
        self._limits = limits
        self._registry = registry
        self._gateway = gateway or PermissionGateway()
        self._result_store = result_store or InMemoryResultStore()
        self._ask_user = ask_user_responder
        self._tasks = tasks
        # M4（T10-2）：会话级运行时句柄工厂（host 多会话口径；缺省 None = M3 行为）。
        self._ask_user_factory = ask_user_factory
        self._memory_factory = memory_factory
        self._skill_factory = skill_factory
        self._project_id_provider = project_id_provider
        self._graph = build_react_graph(
            model,
            registry,
            limits,
            assembler,
            compressor,
            checkpointer=checkpointer,
            gateway=self._gateway,
            result_store=self._result_store,
            ask_user_responder=ask_user_responder,
            ask_user_factory=ask_user_factory,
            memory_factory=memory_factory,
            skill_factory=skill_factory,
            project_id_provider=project_id_provider,
        )
        # 模式图缓存（惰性编译；key = EngineMode）
        self._mode_graphs: dict[str, Any] = {}
        self._model = model
        self._assembler = assembler
        self._compressor = compressor
        self._checkpointer = checkpointer

    @property
    def gateway(self) -> PermissionGateway:
        """权限网关（host 会话级 allow_session 白名单经此登记）。"""
        return self._gateway

    def graph_for(self, mode: str = "react") -> Any:
        """按模式取编译图（react 直接复用 MVP 图；模式图惰性编译缓存）。"""
        if mode in ("", "react"):
            return self._graph
        if mode not in ("plan_execute", "multi_agent"):
            raise DeltaError(f"未知执行模式: {mode}", code="unknown_mode")
        if mode not in self._mode_graphs:
            # 惰性导入（避免 runner → factory → session.tasks ↔ session.service 导入环）
            from ..graph.modes.factory import build_mode_graph

            self._mode_graphs[mode] = build_mode_graph(
                mode,  # type: ignore[arg-type]
                model=self._model,
                registry=self._registry,
                limits=self._limits,
                assembler=self._assembler,
                compressor=self._compressor,
                checkpointer=self._checkpointer,
                tasks=self._tasks,
                gateway=self._gateway,
                result_store=self._result_store,
                ask_user_responder=self._ask_user,
                ask_user_factory=self._ask_user_factory,
                memory_factory=self._memory_factory,
                skill_factory=self._skill_factory,
                project_id_provider=self._project_id_provider,
            )
        return self._mode_graphs[mode]

    def config(self, thread_id: str) -> dict[str, Any]:
        """LangGraph 运行配置（thread_id 即 sessionId，硬契约）。

        ``session_id`` 同步写入 configurable：模式图节点（dispatch/collect/
        checker）经运行时解析真实会话 id 落 tasks 表（Bug-2 修复：limits
        在服务装配期构建，session_id 不能编译期烘焙进缓存图）。
        """
        return {"configurable": {"thread_id": thread_id, "session_id": thread_id}}

    async def state_of(self, session_id: str, *, mode: str = "react") -> dict[str, Any]:
        """读取当前线程状态快照值（aget_state，US-L04）。"""
        snapshot = await self.snapshot(session_id, mode=mode)
        return dict(snapshot.values or {})

    async def snapshot(self, session_id: str, *, mode: str = "react") -> Any:
        """读取原始 StateSnapshot（含 next/tasks，aget_state 可读契约）。"""
        graph = self.graph_for(mode)
        return await graph.aget_state(self.config(session_id))

    async def run(
        self,
        session_id: str,
        text: str,
        *,
        history: list[AnyMessage] | None = None,
        permission: PermissionState | None = None,
        budget: UsageSummary | None = None,
        mode: str = "react",
    ) -> AsyncIterator[AgentEvent]:
        """一次新输入的运行（hydrate 空线程 / 续聊既有线程）。

        Args:
            session_id: 会话 id（thread_id）。
            text: 本轮用户输入。
            history: 业务库历史（仅空线程 hydrate 时注入，add_messages id 去重）。
            permission: 权限初始值（仅空线程生效；D-2 不做 resume 覆写）。
            budget: 预算重建值（react 模式 hydrate 路径；模式图 worker 预算独立）。
            mode: 执行模式（react / plan_execute / multi_agent，取 sessions.mode）。
        """
        config = self.config(session_id)
        graph = self.graph_for(mode)
        snapshot = await graph.aget_state(config)
        has_state = bool((snapshot.values or {}).get("messages"))
        if mode in ("", "react"):
            if has_state:
                input_state: Any = _continue_input(text)
            else:
                input_state = initial_state(text, history=history, permission=permission)
                if budget is not None:
                    input_state["budget"] = {
                        "input_tokens": budget.input_tokens,
                        "output_tokens": budget.output_tokens,
                        "cost": budget.cost,
                        "warned": False,
                    }
        else:
            input_state = _mode_input(text, permission, history=None if has_state else history)
        stream = graph.astream(
            input_state,
            config=config,
            stream_mode=_STREAM_MODE,
            subgraphs=True,
            version="v2",
        )
        context = BridgeContext(suppress_subgraph_terminal=(mode not in ("", "react")))
        async for event in EventBridge.translate(stream, ctx=context):
            yield event

    async def resume_pending(
        self, session_id: str, *, mode: str = "react"
    ) -> PendingRun | None:
        """查询未完成运行；无则返回 None（含子图中断，spike (l)）。"""
        graph = self.graph_for(mode)
        snapshot = await graph.aget_state(self.config(session_id))
        if not snapshot.next:
            return None
        requests: list[ConfirmRequest] = []
        for task in snapshot.tasks or ():
            for interrupt in task.interrupts or ():
                value = getattr(interrupt, "value", None)
                if not isinstance(value, dict):
                    continue
                for raw in value.get("requests") or []:
                    request = ConfirmRequest.model_validate(raw)
                    if request.tool == "ask_user":  # D-3：不复用 confirm_request
                        continue
                    requests.append(request)
        snapshot_config = getattr(snapshot, "config", None)
        checkpoint_id = (
            str(snapshot_config.get("configurable", {}).get("checkpoint_id"))
            if isinstance(snapshot_config, dict)
            else None
        )
        return PendingRun(
            next_nodes=tuple(snapshot.next),
            requests=requests,
            checkpoint_id=checkpoint_id,
        )

    async def continue_run(
        self, session_id: str, resume: Command, *, mode: str = "react"
    ) -> AsyncIterator[AgentEvent]:
        """确认后继续运行（D-2：resume 不携带任何权限覆写）。"""
        graph = self.graph_for(mode)
        stream = graph.astream(
            resume,
            config=self.config(session_id),
            stream_mode=_STREAM_MODE,
            subgraphs=True,
            version="v2",
        )
        context = BridgeContext(suppress_subgraph_terminal=(mode not in ("", "react")))
        async for event in EventBridge.translate(stream, ctx=context):
            yield event


def _continue_input(text: str) -> dict[str, Any]:
    """续聊输入：只追加用户消息并清终止态；turn/budget/summary/permission 随检查点延续。"""
    return {
        "messages": [HumanMessage(content=text)],
        "plan": [],
        "needs_input": False,
        "stop_reason": "",
        "stop_note": "",
        "stop_error": None,
        "heals": 0,
        "in_flight": {"llm_call_id": None, "llm_settled": False, "tool_call_ids": []},
    }


def _mode_input(
    text: str,
    permission: PermissionState | None,
    history: list[AnyMessage] | None,
) -> dict[str, Any]:
    """模式图运行输入（清终止态；历史随检查点延续，hydrate 仅空线程注入）。"""
    return {
        "messages": [*(history or []), HumanMessage(content=text)],
        "input_text": text,
        "permission": permission
        or {"mode": "default", "yolo_armed": False, "allowlist": []},
        "plan_text": "",
        "plan_items": [],
        "node_results": [],
        "mode_usage": {},
        "layer": 0,
        "pending": [],
        "verdict": "",
        "rework_rounds": 0,
        "usage_totals": {},
        "stop_reason": "",
        "stop_note": "",
        "stop_error": None,
    }
