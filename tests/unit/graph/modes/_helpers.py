"""模式子图测试助手：构建模式图、收集事件（T09-3/T09-4 共用）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver

from delta_agent_langgraph_core.context import ContextCompressor
from delta_agent_langgraph_core.graph import BridgeContext, EventBridge, RunLimits
from delta_agent_langgraph_core.graph.modes.factory import build_mode_graph
from delta_agent_langgraph_core.graph.modes.state import initial_mode_state
from delta_agent_langgraph_core.llm.fake import FakeChatModel
from delta_agent_langgraph_core.prompts import PromptAssembler
from delta_agent_langgraph_core.session import PlanTaskStore
from delta_agent_langgraph_core.session.db import open_db
from delta_agent_langgraph_core.session.migrations import MigrationRunner
from delta_agent_langgraph_core.tools.registry import ToolRegistry

from .._helpers import StubTool

#: 两个相互独立的节点（Send 并行派发用例）。
PARALLEL_PLAN_JSON = json.dumps(
    [
        {"title": "节点一", "detail": "独立任务一", "depends_on": []},
        {"title": "节点二", "detail": "独立任务二", "depends_on": []},
    ],
    ensure_ascii=False,
)


async def make_mode_env(
    tmp_path: Path,
    mode: str,
    *,
    model: Any | None = None,
    budget: int = 100_000,
    max_turns: int = 50,
    tools: list[StubTool] | None = None,
):
    """构建模式图 + tasks store + 运行配置（隔离临时库）。"""
    conn = await open_db(tmp_path / "agent.db")
    await MigrationRunner(conn).apply_all()
    tasks = PlanTaskStore(conn)
    registry = ToolRegistry()
    for tool in tools or [StubTool()]:
        registry.register(tool)
    limits = RunLimits(
        max_turns=max_turns,
        token_budget=budget,
        project_root=tmp_path,
        session_id="s1",
        project_id="p1",
    )
    graph = build_mode_graph(
        mode,
        model=model or FakeChatModel(mode="scripted"),
        registry=registry,
        limits=limits,
        assembler=PromptAssembler(),
        compressor=ContextCompressor(window_tokens=10_000_000),
        checkpointer=InMemorySaver(),
        tasks=tasks,
    )
    config = {"configurable": {"thread_id": "t1"}}
    return graph, config, tasks, conn


async def run_mode(
    graph: Any,
    config: dict[str, Any],
    *,
    suppress_terminal: bool = True,
) -> tuple[list[Any], BridgeContext]:
    """以模式图口径运行并收集 AgentEvent（subgraphs=True + 终端抑制）。"""
    ctx = BridgeContext(suppress_subgraph_terminal=suppress_terminal)
    stream = graph.astream(
        initial_mode_state("读取 note.txt 并汇总"),
        config=config,
        stream_mode=["messages", "custom", "updates"],
        subgraphs=True,
        version="v2",
    )
    events = [event async for event in EventBridge.translate(stream, ctx=ctx)]
    return events, ctx
