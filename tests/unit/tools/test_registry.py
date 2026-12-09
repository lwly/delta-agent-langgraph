"""§2.7：execute_batch 顺序/互斥/并发上限/异常封装 + LangChain 工具适配。

本模块的「并发」指的是单轮工具调用的 TaskGroup 调度，不是多线程或图并行节点。
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from langchain_anthropic import ChatAnthropic

from delta_agent_langgraph_core.llm import FakeChatModel
from delta_agent_langgraph_core.tools import AgentTool, ToolContext, ToolPlan, ToolRegistry, ok
from delta_agent_langgraph_shared import ToolResult


def _plan(index: int, name: str, args: dict[str, Any] | None = None) -> ToolPlan:
    return {
        "call_id": f"c{index}",
        "name": name,
        "arguments": "",
        "args": args,
        "action": "execute",
        "resolved": None,
    }


class CountingTool(AgentTool):
    """记录并发峰值的测试工具。"""

    schema: dict[str, Any] = {"type": "object", "properties": {"path": {"type": "string"}}}

    def __init__(self, name: str) -> None:
        self.name = name
        self.description = f"counting {name}"
        self.danger = "safe"
        self.active = 0
        self.peak = 0

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        self.active += 1
        self.peak = max(self.peak, self.active)
        await asyncio.sleep(0.03)
        self.active -= 1
        return ok(f"done {args.get('path', '')}")


class BoomTool(AgentTool):
    """抛异常的测试工具（验证不中断兄弟任务）。"""

    name = "boom"
    description = "boom"
    schema: dict[str, Any] = {"type": "object", "properties": {}}

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        raise RuntimeError("boom")


def _ctx(tmp_path: Path) -> ToolContext:
    root = tmp_path / "project"
    if not root.exists():
        root.mkdir()
    return ToolContext(session_id="s", project_id="p", project_root=root)


async def test_execute_batch_preserves_input_order(tmp_path: Path) -> None:
    registry = ToolRegistry()
    registry.register(CountingTool("a"))
    registry.register(CountingTool("b"))
    results = await registry.execute_batch(
        [_plan(0, "b"), _plan(1, "a"), _plan(2, "b")], _ctx(tmp_path)
    )
    assert [result.call_id for result in results] == ["c0", "c1", "c2"]
    assert all(result.ok for result in results)


async def test_same_file_writes_are_serialized(tmp_path: Path) -> None:
    registry = ToolRegistry()
    same = CountingTool("write_file")
    registry.register(same)
    await registry.execute_batch(
        [_plan(0, "write_file", {"path": "a.txt"}), _plan(1, "write_file", {"path": "a.txt"})],
        _ctx(tmp_path),
    )
    assert same.peak == 1

    registry2 = ToolRegistry()
    different = CountingTool("write_file")
    registry2.register(different)
    await registry2.execute_batch(
        [_plan(0, "write_file", {"path": "a.txt"}), _plan(1, "write_file", {"path": "b.txt"})],
        _ctx(tmp_path),
    )
    assert different.peak == 2


async def test_run_command_concurrency_capped_at_two(tmp_path: Path) -> None:
    registry = ToolRegistry()
    tool = CountingTool("run_command")
    registry.register(tool)
    await registry.execute_batch(
        [
            _plan(0, "run_command", {"command": "a"}),
            _plan(1, "run_command", {"command": "b"}),
            _plan(2, "run_command", {"command": "c"}),
        ],
        _ctx(tmp_path),
    )
    assert tool.peak == 2


async def test_single_tool_exception_does_not_abort_batch(tmp_path: Path) -> None:
    registry = ToolRegistry()
    registry.register(BoomTool())
    registry.register(CountingTool("safe"))
    results = await registry.execute_batch(
        [_plan(0, "boom"), _plan(1, "safe"), _plan(2, "unknown")], _ctx(tmp_path)
    )
    assert results[0].ok is False and "boom" in (results[0].output or "")
    assert results[1].ok is True
    assert results[2].error == "unknown_tool"


async def test_resolved_plans_and_invalid_args(tmp_path: Path) -> None:
    registry = ToolRegistry()
    registry.register(CountingTool("write_file"))
    resolved: ToolPlan = {
        "call_id": "r1",
        "name": "write_file",
        "arguments": "",
        "args": None,
        "action": "resolved",
        "resolved": {"callId": "r1", "ok": True, "output": "cached", "error": None},
    }
    invalid = _plan(1, "write_file", None)
    invalid["arguments"] = "not-json"
    results = await registry.execute_batch([resolved, invalid], _ctx(tmp_path))
    assert results[0].output == "cached"
    assert results[1].error == "invalid_args"


def test_to_langchain_tools_are_bindable(tmp_path: Path) -> None:
    registry = ToolRegistry()
    registry.register_builtins()
    tools = registry.to_langchain_tools(_ctx(tmp_path))
    assert [tool.name for tool in tools] == registry.names()
    assert set(tools[0].args) == set(registry.get("read_file").schema["properties"])  # type: ignore[union-attr]
    fake = FakeChatModel()
    assert fake.bind_tools(tools) is fake
    anthropic = ChatAnthropic(model="claude-sonnet-4-5", api_key="test-key", max_tokens=16)
    assert anthropic.bind_tools(tools) is not None
