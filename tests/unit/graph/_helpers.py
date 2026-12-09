"""T04 测试助手：构建最小图、收集事件、快照归一化。

本模块的「归一化」指的是把 FakeChatModel 的 8 字符分片 text_delta 合并为单条，
并把非契约字段（旧版 ToolResult.meta）补回，从而与 T14 golden 逐字段比对。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver

from delta_agent_langgraph_core.context import ContextCompressor
from delta_agent_langgraph_core.graph import (
    BridgeContext,
    EventBridge,
    RunLimits,
    build_react_graph,
)
from delta_agent_langgraph_core.graph.nodes.tools import InMemoryResultStore
from delta_agent_langgraph_core.llm.fake import FakeChatModel
from delta_agent_langgraph_core.prompts import PromptAssembler
from delta_agent_langgraph_core.tools.base import AgentTool, ok
from delta_agent_langgraph_core.tools.permissions import PermissionGateway
from delta_agent_langgraph_core.tools.registry import ToolRegistry


class StubTool(AgentTool):
    """确定性工具（输出固定，可计数）。"""

    def __init__(
        self,
        name: str = "read_file",
        output: str = "e2e note content",
        danger: str = "safe",
        counter: dict[str, int] | None = None,
    ) -> None:
        self.name = name
        self.description = f"测试工具 {name}"
        self.schema = {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        }
        self.danger = danger  # type: ignore[assignment]
        self.output = output
        self.counter = counter if counter is not None else {}

    async def execute(self, args: dict[str, Any], ctx: Any) -> Any:
        """计数并返回固定输出。"""
        del args, ctx
        self.counter["n"] = self.counter.get("n", 0) + 1
        return ok(self.output)


def build_graph(
    *,
    mode: str = "scripted",
    budget: int = 100_000,
    tools: list[AgentTool] | None = None,
    gateway: PermissionGateway | None = None,
    model: Any | None = None,
    thread_id: str = "test",
    store: InMemoryResultStore | None = None,
    compressor: ContextCompressor | None = None,
):
    """构建带内存检查点的最小图。"""
    registry = ToolRegistry()
    for tool in tools or [StubTool()]:
        registry.register(tool)
    limits = RunLimits(
        max_turns=50,
        token_budget=budget,
        project_root=Path("/tmp"),
        session_id="test",
        project_id="test",
    )
    app = build_react_graph(
        model or FakeChatModel(mode=mode),  # type: ignore[arg-type]
        registry,
        limits,
        PromptAssembler(),
        compressor or ContextCompressor(window_tokens=10_000_000),
        checkpointer=InMemorySaver(),
        gateway=gateway or PermissionGateway(),
        result_store=store or InMemoryResultStore(),
    )
    config = {"configurable": {"thread_id": thread_id}}
    return app, config, registry


async def collect_events(stream: Any, ctx: BridgeContext | None = None) -> list[Any]:
    """把 astream 流翻译为 AgentEvent 列表。"""
    return [event async for event in EventBridge.translate(stream, ctx=ctx)]


async def collect_dumps(stream: Any, ctx: BridgeContext | None = None) -> list[dict[str, Any]]:
    """把 astream 流翻译为 camelCase dump 列表。"""
    return [event.model_dump(by_alias=True) for event in await collect_events(stream, ctx)]


def normalize_for_snapshot(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """对齐 T14 golden 的合成口径：
    1. 合并同轮相邻 text_delta（Fake 8 字符分片 vs golden 单块）；
    2. 补回旧版 ToolResult.meta 非契约字段（新版有意裁剪）；
    3. 把 Fake 的 fake_call_N 归一为 golden 的 c1/c2 合成 id。
    """
    id_map: dict[str, str] = {}

    def canon(raw_id: str) -> str:
        if raw_id not in id_map:
            id_map[raw_id] = f"c{len(id_map) + 1}"
        return id_map[raw_id]

    out: list[dict[str, Any]] = []
    for raw in events:
        event = dict(raw)
        if event.get("type") == "tool_call_start" and event.get("call") is not None:
            call = dict(event["call"])
            call["id"] = canon(str(call.get("id") or ""))
            event["call"] = call
        if event.get("type") == "tool_result" and event.get("result") is not None:
            result = dict(event["result"])
            result["callId"] = canon(str(result.get("callId") or ""))
            result["meta"] = None
            event["result"] = result
        if (
            event.get("type") == "text_delta"
            and out
            and out[-1].get("type") == "text_delta"
            and out[-1].get("turn") == event.get("turn")
        ):
            out[-1]["text"] = (out[-1].get("text") or "") + (event.get("text") or "")
            continue
        out.append(event)
    return out
