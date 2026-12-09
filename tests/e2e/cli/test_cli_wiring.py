"""CLI 记忆/Skills 注入链端到端（QA Round1 Bug A：create_service 工厂接线生效）。"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from delta_agent_langgraph_cli.main import app
from delta_agent_langgraph_core.memory.store import MemoryStore
from delta_agent_langgraph_core.session.store import SessionStore

runner = CliRunner()


def test_run_save_memory_persists(monkeypatch: pytest.MonkeyPatch) -> None:
    """run --json + DELTA_FAKE_TOOL=save_memory → 记忆经注入链落业务库（user scope）。"""
    db_path = Path(os.environ["HOME"]) / ".delta-lg" / "agent.db"  # 缺省业务库（隔离 HOME）
    monkeypatch.setenv("DELTA_FAKE_TOOL", "save_memory")
    monkeypatch.setenv(
        "DELTA_FAKE_TOOL_ARGS",
        json.dumps({"content": "CLI端到端记忆", "keywords": ["端到端"], "layer": "user"}),
    )
    result = runner.invoke(
        app, ["run", "记住这条", "--json"], env={"DELTA_FAKE_PROVIDER": "scripted"}
    )
    assert result.exit_code == 0, result.output

    async def _check() -> None:
        store = await SessionStore.create(db_path)
        try:
            memory = MemoryStore(store.conn)
            entries = await memory.list_entries(project_id=None)  # None = 仅用户级
            assert any(entry.content == "CLI端到端记忆" for entry in entries)
        finally:
            await store.close()

    import asyncio

    asyncio.run(_check())


def test_run_load_skill_persists_wiring(monkeypatch: pytest.MonkeyPatch) -> None:
    """run --json + DELTA_FAKE_TOOL=load_skill → Skill 经注入链可加载（不再 fail 未接入）。

    用户级 Skill（隔离 HOME ~/.delta-lg/skills）；项目级 root 预热口径由
    unit/runtime/test_session_runtime.py 与 unit/host/test_wiring.py 覆盖
    （run 命令无 --project-root 选项，project_root=Path.cwd()）。
    """
    skill_dir = Path(os.environ["HOME"]) / ".delta-lg" / "skills" / "cli-probe"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\ndescription: 探针\n---\nCLI_SKILL_BODY", encoding="utf-8"
    )
    db_path = Path(os.environ["HOME"]) / ".delta-lg" / "agent.db"
    monkeypatch.setenv("DELTA_FAKE_TOOL", "load_skill")
    monkeypatch.setenv("DELTA_FAKE_TOOL_ARGS", json.dumps({"name": "cli-probe"}))
    result = runner.invoke(
        app,
        ["run", "加载 Skill", "--json"],
        env={"DELTA_FAKE_PROVIDER": "scripted"},
    )
    assert result.exit_code == 0, result.output
    assert '"name": "load_skill"' in result.output
    # tool_results 表持久化（D-1）→ 断言加载正文而非 "未接入当前会话" fail 文案
    import asyncio

    async def _check() -> None:
        store = await SessionStore.create(db_path)
        try:
            async with store.conn.execute(
                "SELECT ok, output FROM tool_results WHERE output LIKE '%CLI_SKILL_BODY%'"
            ) as cursor:
                row = await cursor.fetchone()
            assert row is not None and row["ok"] == 1
        finally:
            await store.close()

    asyncio.run(_check())


def test_chat_save_memory_persists(monkeypatch: pytest.MonkeyPatch) -> None:
    """CLI chat 路径（非交互 `chat <task> --json`）同样接通注入链并落库。"""
    import asyncio

    db_path = Path(os.environ["HOME"]) / ".delta-lg" / "agent.db"
    monkeypatch.setenv("DELTA_FAKE_TOOL", "save_memory")
    monkeypatch.setenv(
        "DELTA_FAKE_TOOL_ARGS",
        json.dumps({"content": "CHAT路径记忆", "layer": "user"}),
    )
    result = runner.invoke(
        app, ["chat", "记住这条", "--json"], env={"DELTA_FAKE_PROVIDER": "scripted"}
    )
    assert result.exit_code == 0, result.output

    async def _check() -> None:
        store = await SessionStore.create(db_path)
        try:
            memory = MemoryStore(store.conn)
            entries = await memory.list_entries(project_id=None)
            assert any(entry.content == "CHAT路径记忆" for entry in entries)
        finally:
            await store.close()

    asyncio.run(_check())
