"""T04 验收⑧：D-1 幂等判定（已结算 LLM 零重调 / 已落库工具零副作用）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from delta_agent_langgraph_core.context import ContextCompressor
from delta_agent_langgraph_core.graph import initial_state
from delta_agent_langgraph_core.graph.nodes.llm import llm_node
from delta_agent_langgraph_core.graph.nodes.tools import InMemoryResultStore, tools_node
from delta_agent_langgraph_core.graph.state import RunLimits
from delta_agent_langgraph_core.llm.fake import FakeChatModel
from delta_agent_langgraph_core.prompts import PromptAssembler
from delta_agent_langgraph_core.tools.registry import ToolRegistry

from ._helpers import StubTool


async def test_settled_llm_call_is_skipped() -> None:
    """预置已结算 llm_call_id → 模型调用计数 0。"""
    model = FakeChatModel(mode="scripted")
    registry = ToolRegistry()
    registry.register(StubTool())
    state = initial_state("test")
    state["in_flight"] = {
        "llm_call_id": "already-settled",
        "llm_settled": True,
        "tool_call_ids": [],
    }
    result = await llm_node(
        state,
        model=model,
        registry=registry,
        limits=RunLimits(project_root=Path("/tmp")),
        assembler=PromptAssembler(),
        compressor=ContextCompressor(),
    )
    assert result == {}
    assert model.calls == 0


async def test_settled_tool_call_is_replayed_not_executed() -> None:
    """预置已落库 tool_call_id → 工具 execute 计数 0，结果回放。"""
    counter: dict[str, int] = {}
    registry = ToolRegistry()
    registry.register(StubTool(name="read_file", counter=counter))
    store = InMemoryResultStore()
    stored = {
        "callId": "c1",
        "ok": True,
        "output": "replayed",
        "error": None,
    }
    await store.put_result("c1", stored)

    state = initial_state("test")
    state["turn"] = 1
    state["plan"] = [
        {
            "call_id": "c1",
            "name": "read_file",
            "arguments": '{"path":"note.txt"}',
            "args": {"path": "note.txt"},
            "action": "execute",
            "resolved": None,
        }
    ]
    state["in_flight"] = {
        "llm_call_id": None,
        "llm_settled": False,
        "tool_call_ids": ["c1"],
    }
    result = await tools_node(
        state,
        registry=registry,
        limits=RunLimits(project_root=Path("/tmp")),
        result_store=store,
    )
    assert counter.get("n", 0) == 0
    assert result["in_flight"]["tool_call_ids"] == ["c1"]


async def test_llm_node_sets_idempotency_keys() -> None:
    """正常调用后 llm_call_id/llm_settled 写入 state。"""
    model = FakeChatModel(mode="scripted")
    registry = ToolRegistry()
    registry.register(StubTool())
    state = initial_state("test")
    state["turn"] = 1
    result: dict[str, Any] = await llm_node(
        state,
        model=model,
        registry=registry,
        limits=RunLimits(project_root=Path("/tmp")),
        assembler=PromptAssembler(),
        compressor=ContextCompressor(),
    )
    assert result["in_flight"]["llm_settled"] is True
    assert result["in_flight"]["llm_call_id"]
    assert model.calls == 1
