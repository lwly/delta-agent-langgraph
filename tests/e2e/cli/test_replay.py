"""CLI replay / serve 命令 E2E（M4/T10-3：F-23 回放口径 + serve 入口冒烟）。"""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from delta_agent_langgraph_cli.main import app
from delta_agent_langgraph_core.session.store import SessionStore
from delta_agent_langgraph_shared import Message, ToolCall

runner = CliRunner()


async def _seed_db(db_path: Path) -> str:
    """落库两个任务段（含 tool 行）供回放渲染。"""
    store = await SessionStore.create(db_path)
    try:
        project = await store.create_project("回放项目", "/tmp/replay")
        session = await store.create_session(project.id)
        rows = [
            Message(role="user", content="第一个任务"),
            Message(role="assistant", content="", tool_calls=[
                ToolCall(id="c1", name="read_file", arguments='{"path":"a.txt"}'),
            ]),
            Message(role="tool", content="a.txt 内容" * 50, tool_call_id="c1"),
            Message(role="assistant", content="第一个任务完成"),
            Message(role="user", content="第二个任务"),
            Message(role="assistant", content="直接回答"),
        ]
        for message in rows:
            await store.append_message(session.id, message)
        return session.id
    finally:
        await store.close()


def test_replay_renders_task_segments(tmp_path: Path) -> None:
    """replay：按 user 边界切分渲染，tool 行截断 200 字，段数收尾。"""
    import asyncio

    db_path = tmp_path / "agent.db"
    session_id = asyncio.run(_seed_db(db_path))
    result = runner.invoke(app, ["replay", session_id, "--db", str(db_path)])
    assert result.exit_code == 0, result.output
    assert "任务 1" in result.output and "任务 2" in result.output
    assert "第一个任务" in result.output and "第二个任务" in result.output
    assert "调用工具" in result.output and "read_file" in result.output
    # tool 行 200 字截断（"a.txt 内容"×50 = 500 字 → 全量 50 次不可能出现）
    assert result.output.count("a.txt 内容") < 40
    assert "a.txt 内容" * 10 not in result.output
    assert "共 2 个任务段" in result.output


def test_replay_missing_session(tmp_path: Path) -> None:
    """未知会话 → 退出码 1 + stderr 文案（CliRunner 合并输出）。"""
    result = runner.invoke(
        app, ["replay", "sess_ghost", "--db", str(tmp_path / "agent.db")]
    )
    assert result.exit_code == 1
    assert "会话不存在" in result.output


def test_replay_project_mismatch(tmp_path: Path) -> None:
    """--project 与会话所属项目不符 → 退出码 1。"""
    import asyncio

    db_path = tmp_path / "agent.db"
    session_id = asyncio.run(_seed_db(db_path))
    result = runner.invoke(
        app, ["replay", session_id, "--project", "proj_ghost", "--db", str(db_path)]
    )
    assert result.exit_code == 1
    assert "会话不属于指定项目" in result.output


def test_serve_help_and_options() -> None:
    """serve 入口冒烟：--help 列出关键选项（真实启动见 test_serve_boot.py）。"""
    result = runner.invoke(app, ["serve", "--help"])
    assert result.exit_code == 0
    for option in ("--port", "--db", "--web-dist", "--permission", "--max-turns"):
        assert option in result.output


def test_resolve_web_dist_candidate_chain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """dist 候选链（B3-4）：显式 > ./web-dist（需 index.html）> None。"""
    from delta_agent_langgraph_cli.commands.serve import resolve_web_dist

    missing = tmp_path / "no-such-dist"
    assert resolve_web_dist(str(missing)) is None  # 显式但不存在 → None
    # 显式目录即取（index.html 校验只作用于缺省探测分支）
    dist = tmp_path / "dist"
    dist.mkdir()
    assert resolve_web_dist(str(dist)) == dist
    (dist / "index.html").write_text("<html/>", encoding="utf-8")
    assert resolve_web_dist(str(dist)) == dist
    # 缺省探测：./web-dist 且含 index.html
    monkeypatch.chdir(tmp_path)
    assert resolve_web_dist(None) is None  # 无 web-dist → None
    default = tmp_path / "web-dist"
    default.mkdir()
    (default / "index.html").write_text("<html/>", encoding="utf-8")
    assert resolve_web_dist(None) == default
