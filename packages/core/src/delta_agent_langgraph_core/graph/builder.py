"""build_react_graph：七节点线性图 + 3 条条件边（§2.1）。

本模块的「图」指的是 LangGraph StateGraph 编译产物（CompiledStateGraph），
不是 UML 图或会话消息树。节点函数经 functools.partial 绑定运行时依赖闭包
（模型 / 注册表 / 限制 / 提示词 / 压缩器 / 结果存储），这些对象不入 state（§8 红线 4）。

边：START→guard；guard→{finish,llm}；llm→{finish,gate}；gate→{confirm,tools}；
confirm→tools；tools→compact；compact→guard；finish→END。
"""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from ..context import ContextCompressor
from ..prompts import PromptAssembler
from ..tools.permissions import PermissionGateway
from ..tools.registry import ToolRegistry
from .nodes.compact import run_compaction
from .nodes.confirm import make_confirm_node
from .nodes.finish import make_finish_node
from .nodes.gate import make_gate_node
from .nodes.guard import make_guard_node
from .nodes.llm import make_llm_node
from .nodes.tools import ResultStore, make_tools_node
from .state import AgentState, RunLimits

__all__ = ["build_react_graph", "route_after_gate", "route_after_guard", "route_after_llm"]


def route_after_guard(state: AgentState) -> str:
    """guard 后：stop_reason 非空 → finish，否则 → llm。"""
    return "finish" if state.get("stop_reason") else "llm"


def route_after_llm(state: AgentState) -> str:
    """llm 后：stop_reason / 无 tool_calls → finish，否则 → gate。"""
    if state.get("stop_reason"):
        return "finish"
    latest = next(
        (m for m in reversed(state.get("messages", [])) if isinstance(m, AIMessage)),
        None,
    )
    if latest is None or not list(getattr(latest, "tool_calls", None) or []):
        return "finish"
    return "gate"


def route_after_gate(state: AgentState) -> str:
    """gate 后：needs_input → confirm，否则 → tools。"""
    return "confirm" if state.get("needs_input") else "tools"


def build_react_graph(
    model: BaseChatModel,
    registry: ToolRegistry,
    limits: RunLimits,
    assembler: PromptAssembler,
    compressor: ContextCompressor,
    *,
    checkpointer: BaseCheckpointSaver | None = None,
    gateway: PermissionGateway | None = None,
    result_store: ResultStore | None = None,
    ask_user_responder: Any | None = None,
    ask_user_factory: Any | None = None,
    memory_factory: Any | None = None,
    skill_factory: Any | None = None,
    project_id_provider: Any | None = None,
):
    """编译 ReAct 状态图。

    Args:
        model: ChatModel（FakeChatModel 或真实 Provider）。
        registry: 工具注册表（同时提供 bind_tools 清单与 execute_batch）。
        limits: 运行限制（闭包注入，不入 state）。
        assembler: 提示词组装器。
        compressor: 自研压缩器（T12）。
        checkpointer: 检查点存储；M1 可传 InMemorySaver。
        gateway: 权限网关；缺省按 state.permission 构造。
        result_store: D-1 工具结果存储；缺省内存实现由调用方提供。
        ask_user_responder: 交互式提问通道（无会话上下文口径，CLI 单会话）；headless 传 None。
        ask_user_factory: 按会话 id 解析提问通道（host 多会话口径）；与 responder 二选一。
        memory_factory: 按 session_id 解析 MemoryStore（M4 记忆注入；缺省 None = M3 行为）。
        skill_factory: 按 session_id 解析 SkillState（M4 Skills 注入；缺省 None = M3 行为）。
        project_id_provider: 按 session_id 解析项目 id（记忆 scope；缺省回退 limits.project_id）。

    Returns:
        编译后的 CompiledStateGraph。
    """
    from .nodes.tools import InMemoryResultStore

    effective_gateway = gateway or PermissionGateway()
    effective_store = result_store or InMemoryResultStore()

    graph = StateGraph(AgentState)
    graph.add_node("guard", make_guard_node(limits))
    graph.add_node(
        "llm",
        make_llm_node(
            model,
            registry,
            limits,
            assembler,
            compressor,
            memory_factory=memory_factory,
            skill_factory=skill_factory,
            project_id_provider=project_id_provider,
        ),
    )
    graph.add_node("gate", make_gate_node(registry, effective_gateway))
    graph.add_node("confirm", make_confirm_node(registry))
    graph.add_node(
        "tools",
        make_tools_node(
            registry,
            limits,
            effective_store,
            ask_user_responder,
            ask_user_factory=ask_user_factory,
            memory_factory=memory_factory,
            skill_factory=skill_factory,
            project_id_provider=project_id_provider,
        ),
    )

    async def compact_with(state: AgentState) -> dict[str, Any]:
        """把 compressor 注入 compact 节点（T12 已有 run_compaction）。"""
        return await run_compaction(state, compressor=compressor)

    graph.add_node("compact", compact_with)
    graph.add_node("finish", make_finish_node())

    graph.add_edge(START, "guard")
    graph.add_conditional_edges(
        "guard", route_after_guard, {"finish": "finish", "llm": "llm"}
    )
    graph.add_conditional_edges(
        "llm", route_after_llm, {"finish": "finish", "gate": "gate"}
    )
    graph.add_conditional_edges(
        "gate", route_after_gate, {"confirm": "confirm", "tools": "tools"}
    )
    graph.add_edge("confirm", "tools")
    graph.add_edge("tools", "compact")
    graph.add_edge("compact", "guard")
    graph.add_edge("finish", END)

    return graph.compile(checkpointer=checkpointer)
