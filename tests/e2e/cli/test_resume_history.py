"""E2E：thread_id == sessionId、aget_state 可读；headless 确认自动拒绝与 D-3。"""

from __future__ import annotations

import os
from pathlib import Path

from typer.testing import CliRunner

from delta_agent_langgraph_cli.main import app
from delta_agent_langgraph_cli.runtime import RunOptions, create_service

runner = CliRunner()


async def _service(tmp_path: Path, **kw: object):
    """构建 E2E 服务（独立 DB + 内存检查点）。"""
    options = RunOptions(
        provider=kw.get("provider", "scripted"),
        project_root=tmp_path,
        db_path=tmp_path / "agent.db",
    )
    service, _registry, _runtime = await create_service(options)
    return service, _registry


async def test_headless_auto_rejects_confirm(tmp_path: Path) -> None:
    """headless 高危确认自动拒绝：write_file 不执行，流仍以 done 收尾。"""
    service, _registry = await _service(tmp_path)
    try:
        project_id = await service.ensure_project(str(tmp_path))
        handle = await service.open_session(project_id)
        os.environ["DELTA_FAKE_TOOL"] = "write_file"
        try:
            types = []
            async for event in service.send(handle.id, "写 a.txt"):
                types.append(event.type)
            # headless 收到 confirm_request（流止于 interrupt），随后自动拒绝
            assert types == ["tool_call_start", "confirm_request"]
            pending = await service.resume_pending(handle.id)
            assert pending is not None and pending.requests
            assert pending.next_nodes == ("confirm",)
            from langgraph.types import Command

            from delta_agent_langgraph_core.tools.base import ConfirmResult

            answers = [ConfirmResult(approved=False) for _ in pending.requests]
            follow_up = []
            async for event in service.continue_run(handle.id, Command(resume=answers)):
                follow_up.append(event.type)
            assert follow_up[0] == "tool_result"
            assert follow_up[-1] == "done"
        finally:
            os.environ.pop("DELTA_FAKE_TOOL", None)
    finally:
        await service.close()


async def test_headless_ask_user_fail_not_confirm(tmp_path: Path) -> None:
    """D-3：headless ask_user 产出 fail 错误，无 confirm_request、无自动应答。"""
    service, _registry = await _service(tmp_path)
    try:
        project_id = await service.ensure_project(str(tmp_path))
        handle = await service.open_session(project_id)
        os.environ["DELTA_FAKE_TOOL"] = "ask_user"
        os.environ["DELTA_FAKE_TOOL_ARGS"] = '{"question":"?"}'
        try:
            types = []
            async for event in service.send(handle.id, "提问"):
                types.append(event.type)
            assert "confirm_request" not in types
            assert types[-1] == "done"
            pending = await service.resume_pending(handle.id)
            assert pending is None
        finally:
            os.environ.pop("DELTA_FAKE_TOOL", None)
            os.environ.pop("DELTA_FAKE_TOOL_ARGS", None)
    finally:
        await service.close()


async def test_thread_id_equals_session_id_and_aget_state(tmp_path: Path) -> None:
    """thread_id == sessionId 硬契约；aget_state 可读 next/messages。"""
    service, _registry = await _service(tmp_path)
    try:
        project_id = await service.ensure_project(str(tmp_path))
        handle = await service.open_session(project_id)
        async for _ in service.send(handle.id, "读取 note.txt"):
            pass
        config = service.runner.config(handle.id)
        assert config["configurable"]["thread_id"] == handle.id
        snapshot = await service.runner.snapshot(handle.id)
        assert not snapshot.next
        messages = snapshot.values.get("messages", [])
        assert messages and str(messages[0].content).startswith("读取")
    finally:
        await service.close()


def test_resume_list_lists_sessions() -> None:
    """resume --list 输出会话表格（先跑一次 run 造数据）。"""
    os.environ["DELTA_FAKE_PROVIDER"] = "scripted"
    try:
        runner.invoke(app, ["run", "读取 note.txt", "--json"])
        result = runner.invoke(app, ["resume", "--list"])
    finally:
        os.environ.pop("DELTA_FAKE_PROVIDER", None)
    assert result.exit_code == 0
    assert "sess_" in result.output


def test_resume_unknown_session_fails() -> None:
    """resume <未知 id> → 退出码 1。"""
    result = runner.invoke(app, ["resume", "sess_missing"])
    assert result.exit_code == 1
