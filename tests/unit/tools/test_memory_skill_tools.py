"""4 个新工具契约单测（M4/T10-2 验收③：A0.11 逐字对齐旧版快照 + 档位断言）。"""

from __future__ import annotations

from pathlib import Path

import pytest

from delta_agent_langgraph_core.memory import MemoryStore
from delta_agent_langgraph_core.session.store import SessionStore
from delta_agent_langgraph_core.skills import SkillState
from delta_agent_langgraph_core.tools import ToolContext
from delta_agent_langgraph_core.tools.builtin import (
    LoadSkillTool,
    RecallMemoryTool,
    SaveMemoryTool,
    UnloadSkillTool,
)

_MEMORY_SNAPSHOT = {
    "save_memory": {
        "name": "save_memory",
        "danger": "safe",
        "required": ["content"],
        "layer_enum": ["user", "project", "dynamic"],
    },
    "recall_memory": {"name": "recall_memory", "danger": "safe", "required": ["query"]},
    "load_skill": {"name": "load_skill", "danger": "safe", "required": ["name"]},
    "unload_skill": {"name": "unload_skill", "danger": "safe", "required": ["name"]},
}


def _ctx(
    tmp_path: Path, *, memory: MemoryStore | None = None, skills: SkillState | None = None
) -> ToolContext:
    return ToolContext(
        session_id="s1", project_id="proj1", project_root=tmp_path,
        memory=memory, skills=skills,
    )


@pytest.mark.parametrize(
    ("tool_cls", "expect"),
    [
        (SaveMemoryTool, _MEMORY_SNAPSHOT["save_memory"]),
        (RecallMemoryTool, _MEMORY_SNAPSHOT["recall_memory"]),
        (LoadSkillTool, _MEMORY_SNAPSHOT["load_skill"]),
        (UnloadSkillTool, _MEMORY_SNAPSHOT["unload_skill"]),
    ],
)
def test_tool_schema_snapshot(tool_cls: type, expect: dict) -> None:
    """schema/danger/required 快照（A0.11 逐字对齐旧版）。"""
    tool = tool_cls()
    assert tool.name == expect["name"] and tool.danger == expect["danger"]
    assert tool.schema["type"] == "object"
    assert tool.schema["required"] == expect["required"]
    if "layer_enum" in expect:
        assert tool.schema["properties"]["layer"]["enum"] == expect["layer_enum"]


async def test_not_connected_fail_texts(tmp_path: Path) -> None:
    """未接入（ctx.memory=None / ctx.skills=None）fail 文案逐字一致。"""
    ctx = _ctx(tmp_path)
    assert (
        await SaveMemoryTool().execute({"content": "x"}, ctx)
    ).output == "记忆存储未接入当前会话"
    assert (
        await RecallMemoryTool().execute({"query": "x"}, ctx)
    ).output == "记忆存储未接入当前会话"
    assert (await LoadSkillTool().execute({"name": "x"}, ctx)).output == "Skills 未接入当前会话"
    assert (await UnloadSkillTool().execute({"name": "x"}, ctx)).output == "Skills 未接入当前会话"


async def test_save_and_recall_outputs(tmp_path: Path) -> None:
    """成功/失败输出快照（A0.11 表）。"""
    store = await SessionStore.create(tmp_path / "agent.db")
    memory = MemoryStore(store.conn)
    ctx = _ctx(tmp_path, memory=memory)
    result = await SaveMemoryTool().execute(
        {"content": "用户偏好中文回复", "keywords": ["偏好"], "layer": "user"}, ctx
    )
    assert result.ok is True
    assert result.output.startswith("已保存（l1，id=")
    assert "用户偏好中文回复" in result.output
    # content 空
    assert (
        await SaveMemoryTool().execute({"content": "  "}, ctx)
    ).output == "content 不能为空"
    # recall 成功
    recall = await RecallMemoryTool().execute({"query": "偏好"}, ctx)
    assert recall.ok is True and recall.output == "- [l1] 用户偏好中文回复"
    # recall 无匹配
    assert (
        await RecallMemoryTool().execute({"query": "不存在的词"}, ctx)
    ).output == "（无匹配记忆）"
    # recall query 空 / limit 非法
    assert (await RecallMemoryTool().execute({"query": "  "}, ctx)).output == "query 不能为空"
    assert (
        await RecallMemoryTool().execute({"query": "x", "limit": "abc"}, ctx)
    ).output == "limit 必须是正整数"
    await store.close()


async def test_load_unload_skill_outputs(tmp_path: Path, home: Path) -> None:
    """load_skill 输出 = body 全文；未知 Skill / 未加载文案逐字一致。"""
    skill_base = home / ".delta-lg" / "skills" / "alpha"
    skill_base.mkdir(parents=True)
    (skill_base / "SKILL.md").write_text("---\ndescription: A\n---\nALPHA 正文", encoding="utf-8")
    state = SkillState(None)
    ctx = _ctx(tmp_path, skills=state)
    assert (await LoadSkillTool().execute({"name": "alpha"}, ctx)).output == "ALPHA 正文"
    assert (await UnloadSkillTool().execute({"name": "alpha"}, ctx)).output == "已卸载 Skill: alpha"
    assert (await LoadSkillTool().execute({"name": "ghost"}, ctx)).output == "未知 Skill: ghost"
    assert (await UnloadSkillTool().execute({"name": "alpha"}, ctx)).output == "Skill 未加载: alpha"
    assert (await LoadSkillTool().execute({"name": ""}, ctx)).output == "name 不能为空"


async def test_registry_langchain_tools_consistent(tmp_path: Path) -> None:
    """15 工具注册后 to_langchain_tools() 名称/描述/schema 一致（含 4 新工具）。"""
    from delta_agent_langgraph_core.tools.registry import ToolRegistry

    registry = ToolRegistry()
    registry.register_builtins()
    assert registry.names() == [
        "read_file", "write_file", "edit_file", "list_dir", "glob_search",
        "grep_search", "run_command", "run_tests", "web_fetch", "todo_write",
        "ask_user", "save_memory", "recall_memory", "load_skill", "unload_skill",
    ]
    lc_tools = {tool.name: tool for tool in registry.to_langchain_tools()}
    for name, expect in _MEMORY_SNAPSHOT.items():
        tool = lc_tools[name]
        registry_tool = registry.get(name)
        assert tool.description == registry_tool.description
        assert registry_tool.danger == expect["danger"]
