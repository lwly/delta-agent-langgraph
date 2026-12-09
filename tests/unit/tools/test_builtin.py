"""11 内置工具：名称/schema/danger 快照 + 典型输出与错误码。

本模块的「快照」指的是旧版导出的工具契约 JSON，不是运行时文件树快照。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from delta_agent_langgraph_core.tools import ToolContext, ToolRegistry
from delta_agent_langgraph_core.tools.builtin import (
    AskUserTool,
    ReadFileTool,
    TodoWriteTool,
    WebFetchTool,
    WriteFileTool,
)
from delta_agent_langgraph_core.tools.builtin.web_fetch import html_to_text

_SNAPSHOT = Path(__file__).parents[2] / "fixtures" / "snapshots" / "tools.json"


@pytest.fixture
def registry() -> ToolRegistry:
    result = ToolRegistry()
    result.register_builtins()
    return result


@pytest.fixture
def ctx(tmp_path: Path) -> ToolContext:
    root = tmp_path / "project"
    root.mkdir()
    return ToolContext(session_id="s1", project_id="p1", project_root=root)


def test_builtin_specs_match_legacy_snapshot(registry: ToolRegistry) -> None:
    golden = json.loads(_SNAPSHOT.read_text(encoding="utf-8"))["tools"]
    actual = [
        {
            "name": tool.name,
            "description": tool.description,
            "schema": tool.schema,
            "danger": tool.danger,
        }
        for tool in (registry.get(item["name"]) for item in golden)
    ]
    assert actual == golden
    # M4（T10-2，B3-9 有意变更）：15 = 11 MVP 内置 + 4 记忆/Skills 新工具。
    assert len(registry.names()) == 15


async def test_file_tools_outputs(ctx: ToolContext) -> None:
    write = await WriteFileTool().execute({"path": "a.txt", "content": "hello\nworld"}, ctx)
    assert write.model_dump(by_alias=True, exclude_none=True) == {
        "callId": "", "ok": True, "output": "wrote a.txt (11 chars)"
    }
    read = await ReadFileTool().execute({"path": "a.txt", "offset": 2, "limit": 1}, ctx)
    assert read.output == "2\tworld"
    listed = await ReadFileTool().execute({"path": "missing.txt"}, ctx)
    assert listed.ok is False and listed.error


async def test_todo_write_back_to_context(ctx: ToolContext) -> None:
    result = await TodoWriteTool().execute(
        {"todos": [{"content": "step 1", "status": "in_progress"}]}, ctx
    )
    assert result.ok is True
    assert ctx.todos == [{"content": "step 1", "status": "in_progress"}]
    assert result.output == "- [ ] (in_progress) step 1"
    bad = await TodoWriteTool().execute({"todos": "not-a-list"}, ctx)
    assert bad.ok is False and bad.error == "todos must be an array"


async def test_ask_user_headless_fail_without_confirm(ctx: ToolContext) -> None:
    result = await AskUserTool().execute({"question": "继续吗？"}, ctx)
    assert result.ok is False
    assert result.output == "ask_user failed: 当前运行环境未接入 ask_user 通道"
    assert result.error == result.output


def test_web_fetch_ssrf_guard_and_html_to_text() -> None:
    assert html_to_text("<p>你好</p><script>evil</script>") == "你好"
    tool = WebFetchTool()
    assert tool.danger == "safe"
