"""T04 验收③：自愈重试（可重试 ≤2 且未流出帧；已流出帧不重试）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from delta_agent_langgraph_core.context import ContextCompressor
from delta_agent_langgraph_core.graph.nodes.llm import llm_node
from delta_agent_langgraph_core.graph.state import RunLimits
from delta_agent_langgraph_core.llm.fake import FakeChatModel
from delta_agent_langgraph_core.prompts import PromptAssembler
from delta_agent_langgraph_core.tools.registry import ToolRegistry
from delta_agent_langgraph_shared import ProviderError

from ._helpers import StubTool


class RetryThenSuccessModel(FakeChatModel):
    """首两次抛可重试错误，第三次正常产出。"""

    fail_times: int = 2
    attempts: int = 0

    def _check_error(self) -> None:
        """按 attempts 注入可重试错误（calls 只在成功时递增）。"""
        self.attempts += 1
        if self.attempts <= self.fail_times:
            error = ProviderError("transient upstream error")
            error.retriable = True  # type: ignore[attr-defined]
            raise error


async def test_retriable_error_retries_up_to_limit() -> None:
    """两次可重试错误 → 第三次成功；heals=2，无 stop_reason。"""
    model = RetryThenSuccessModel(mode="scripted", fail_times=2)
    registry = ToolRegistry()
    registry.register(StubTool())
    state = {
        "messages": [],
        "turn": 1,
        "budget": {"input_tokens": 0, "output_tokens": 0, "cost": 0.0, "warned": False},
        "todos": [],
        "summary": "",
        "summary_upto": 0,
        "in_flight": {"llm_call_id": None, "llm_settled": False, "tool_call_ids": []},
        "heals": 0,
    }
    result: dict[str, Any] = await llm_node(
        state,  # type: ignore[arg-type]
        model=model,
        registry=registry,
        limits=RunLimits(heal_retries=2, project_root=Path("/tmp")),
        assembler=PromptAssembler(),
        compressor=ContextCompressor(),
    )
    assert model.attempts == 3
    assert result["heals"] == 2
    assert result.get("stop_reason", "") == ""


async def test_retry_cap_stops_at_provider_error() -> None:
    """失败次数 > heal_retries → provider_error，调用次数 = 上限+1。"""
    model = RetryThenSuccessModel(mode="scripted", fail_times=10)
    registry = ToolRegistry()
    registry.register(StubTool())
    state = {
        "messages": [],
        "turn": 1,
        "budget": {"input_tokens": 0, "output_tokens": 0, "cost": 0.0, "warned": False},
        "todos": [],
        "summary": "",
        "summary_upto": 0,
        "in_flight": {"llm_call_id": None, "llm_settled": False, "tool_call_ids": []},
        "heals": 0,
    }
    result: dict[str, Any] = await llm_node(
        state,  # type: ignore[arg-type]
        model=model,
        registry=registry,
        limits=RunLimits(heal_retries=2, project_root=Path("/tmp")),
        assembler=PromptAssembler(),
        compressor=ContextCompressor(),
    )
    assert model.attempts == 3
    assert result["stop_reason"] == "provider_error"
    assert result["heals"] == 2
