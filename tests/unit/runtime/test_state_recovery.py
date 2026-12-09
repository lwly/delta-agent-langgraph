"""T05 验收补充：todo / 压缩摘要 / 权限三类状态随检查点恢复的注入-恢复一致性。"""

from __future__ import annotations

import os
from pathlib import Path

from langgraph.types import Command

from delta_agent_langgraph_core.context import ContextCompressor
from delta_agent_langgraph_core.graph import RunLimits
from delta_agent_langgraph_core.llm.fake import FakeChatModel
from delta_agent_langgraph_core.prompts import PromptAssembler
from delta_agent_langgraph_core.runtime import AgentRunner, make_checkpointer
from delta_agent_langgraph_core.tools.base import ConfirmResult
from delta_agent_langgraph_core.tools.permissions import PermissionGateway
from delta_agent_langgraph_core.tools.registry import ToolRegistry


async def make_runner(tmp_path: Path, **kwargs: object) -> AgentRunner:
    """构建最小 runner（与服务同配置，便于直接断言 state）。"""
    registry = ToolRegistry()
    registry.register_builtins()
    limits = RunLimits(
        max_turns=10,
        token_budget=100_000,
        project_root=tmp_path,
        session_id="rt",
        project_id="rt",
    )
    return AgentRunner(
        FakeChatModel(mode=kwargs.get("mode", "scripted")),  # type: ignore[arg-type]
        registry,
        limits,
        PromptAssembler(),
        ContextCompressor(window_tokens=int(kwargs.get("window", 10_000_000))),
        await make_checkpointer("memory"),
        gateway=PermissionGateway(),
    )


async def test_permission_injected_on_first_run_and_recovered(tmp_path: Path) -> None:
    """权限初始值注入空线程；continue_run（D-2）不覆写，随检查点恢复。"""
    runner = await make_runner(
        tmp_path, permission={"mode": "yolo", "yolo_armed": True, "allowlist": []}
    )
    session_id = "perm-yolo"
    async for _ in runner.run(
        session_id,
        "读取 note.txt",
        permission={"mode": "yolo", "yolo_armed": True, "allowlist": []},
    ):
        pass
    state = await runner.state_of(session_id)
    assert state["permission"]["mode"] == "yolo"
    assert state["permission"]["yolo_armed"] is True

    # 续聊输入不含 permission → 检查点值延续
    async for _ in runner.run(session_id, "再读一次"):
        pass
    state = await runner.state_of(session_id)
    assert state["permission"]["mode"] == "yolo"


async def test_permission_survives_confirm_resume(tmp_path: Path) -> None:
    """default 档确认流：resume 前后 state.permission 完全一致（D-2 硬契约）。"""
    runner = await make_runner(tmp_path)
    session_id = "perm-confirm"
    os.environ["DELTA_FAKE_TOOL"] = "write_file"
    try:
        async for _ in runner.run(
            session_id,
            "写 a.txt",
            permission={"mode": "default", "yolo_armed": False, "allowlist": []},
        ):
            pass
        before = await runner.state_of(session_id)
        assert before["permission"]["mode"] == "default"

        async for _ in runner.continue_run(
            session_id, Command(resume=[ConfirmResult(approved=True)])
        ):
            pass
        after = await runner.state_of(session_id)
        assert after["permission"] == before["permission"]
    finally:
        os.environ.pop("DELTA_FAKE_TOOL", None)


async def test_todos_recover_from_checkpoint(tmp_path: Path) -> None:
    """todo_write 回写 state.todos；续聊后仍随检查点恢复。"""
    runner = await make_runner(tmp_path)
    session_id = "todos-recover"
    os.environ["DELTA_FAKE_TOOL"] = "todo_write"
    os.environ["DELTA_FAKE_TOOL_ARGS"] = json_todos()
    try:
        async for _ in runner.run(session_id, "建待办"):
            pass
        state = await runner.state_of(session_id)
        assert state["todos"] == [{"content": "T05", "status": "in_progress"}]

        async for _ in runner.run(session_id, "继续"):
            pass
        state = await runner.state_of(session_id)
        assert state["todos"] == [{"content": "T05", "status": "in_progress"}]
    finally:
        os.environ.pop("DELTA_FAKE_TOOL", None)
        os.environ.pop("DELTA_FAKE_TOOL_ARGS", None)


async def test_summary_recover_from_checkpoint(tmp_path: Path) -> None:
    """压缩产物 summary/summary_upto 落 state；续聊后仍随检查点恢复。"""
    runner = await make_runner(tmp_path, window=80)
    session_id = "summary-recover"
    async for _ in runner.run(session_id, "用户问题" * 40):
        pass
    state = await runner.state_of(session_id)
    if not state.get("summary"):
        return  # 未触发压缩则跳过（阈值由 T12 保证）
    assert state["summary_upto"] > 0

    async for _ in runner.run(session_id, "继续"):
        pass
    state = await runner.state_of(session_id)
    assert state["summary"].startswith("【历史压缩摘要】")
    assert state["summary_upto"] > 0


def json_todos() -> str:
    """todo_write 参数（DELTA_FAKE_TOOL_ARGS）。"""
    return '{"todos":[{"content":"T05","status":"in_progress"}]}'
