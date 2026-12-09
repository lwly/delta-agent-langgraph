"""SessionHub 编排单测（M4/T10-4：202 后台跑 / 订阅广播 / abort·pause / confirm·ask 语义）。"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from delta_agent_langgraph_core.context import ContextCompressor
from delta_agent_langgraph_core.graph import RunLimits
from delta_agent_langgraph_core.llm.fake import FakeChatModel
from delta_agent_langgraph_core.prompts import PromptAssembler
from delta_agent_langgraph_core.runtime import make_checkpointer
from delta_agent_langgraph_core.runtime.session_runtime import SessionRuntime
from delta_agent_langgraph_core.session import AgentService
from delta_agent_langgraph_core.tools.base import ConfirmResult
from delta_agent_langgraph_core.tools.registry import ToolRegistry
from delta_agent_langgraph_host.hub import AskTimeoutError, SessionHub, default_ask_timeout_s


async def make_service(tmp_path: Path, **kwargs: object) -> AgentService:
    """最小服务（fake 模型 + 内存检查点 + 独立 DB；口径同 test_service.py）。"""
    registry = ToolRegistry()
    registry.register_builtins()
    limits = RunLimits(
        max_turns=10, token_budget=100_000, project_root=tmp_path,
        session_id="svc", project_id="svc",
    )
    return await AgentService.create(
        model=FakeChatModel(mode=kwargs.get("mode", "scripted")),  # type: ignore[arg-type]
        registry=registry,
        limits=limits,
        assembler=PromptAssembler(),
        compressor=ContextCompressor(window_tokens=10_000_000),
        checkpointer=await make_checkpointer("memory"),
        db_path=tmp_path / "agent.db",
    )


@pytest.fixture
async def hub(tmp_path: Path) -> SessionHub:
    service = await make_service(tmp_path)
    runtime = SessionRuntime(service.store)
    yield SessionHub(service, runtime, ask_timeout_s=5.0)
    await service.close()


async def _open_session(hub: SessionHub, tmp_path: Path) -> str:
    project_id = await hub._service.ensure_project(str(tmp_path))
    handle = await hub._service.open_session(project_id)
    return handle.id


def test_default_ask_timeout_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """A5-2：默认 600s；DELTA_LG_ASK_TIMEOUT_S 覆盖；非法值回默认。"""
    monkeypatch.delenv("DELTA_LG_ASK_TIMEOUT_S", raising=False)
    assert default_ask_timeout_s() == 600.0
    monkeypatch.setenv("DELTA_LG_ASK_TIMEOUT_S", "3")
    assert default_ask_timeout_s() == 3.0
    monkeypatch.setenv("DELTA_LG_ASK_TIMEOUT_S", "abc")
    assert default_ask_timeout_s() == 600.0
    monkeypatch.setenv("DELTA_LG_ASK_TIMEOUT_S", "0.5")
    assert default_ask_timeout_s() == 1.0  # 下限 1s


async def test_subscribe_publish_unsubscribe(hub: SessionHub) -> None:
    channel = hub.subscribe("s1")
    hub.publish("s1", {"type": "text_delta", "text": "a"})
    assert channel.queue.qsize() == 1
    hub.unsubscribe("s1", channel)
    hub.publish("s1", {"type": "text_delta", "text": "b"})  # 退订后不接收
    assert channel.queue.qsize() == 1 and channel.closed is True


async def test_send_run_lifecycle(hub: SessionHub, tmp_path: Path) -> None:
    """send → 202 后台跑：state(running) → 事件广播 → done → state(收尾)；落库一致。"""
    session_id = await _open_session(hub, tmp_path)
    channel = hub.subscribe(session_id)
    assert await hub.send(session_id, "读取 note.txt") is True
    task = hub._tasks[session_id]
    await asyncio.wait_for(asyncio.shield(task), timeout=30)
    types = []
    while channel.queue.qsize():
        types.append(channel.queue.get_nowait()["type"])
    assert types[0] == "state" and types[-1] == "state"
    assert hub.is_running(session_id) is False
    messages = await hub._service.store.list_messages(session_id)
    assert [message.role for message in messages] == ["user", "assistant", "tool", "assistant"]
    # 二次 send：运行已结束 → 可再次发起
    assert await hub.send(session_id, "继续") is True


async def test_send_conflict_when_running(hub: SessionHub, tmp_path: Path,
                                          monkeypatch: pytest.MonkeyPatch) -> None:
    """同会话运行中二次 send → False（路由层 409）。"""
    monkeypatch.setenv("DELTA_FAKE_CHUNK_DELAY_MS", "20")
    session_id = await _open_session(hub, tmp_path)
    assert await hub.send(session_id, "第一句") is True
    assert await hub.send(session_id, "第二句") is False
    hub.abort(session_id)


async def test_abort_mid_run(hub: SessionHub, tmp_path: Path,
                             monkeypatch: pytest.MonkeyPatch) -> None:
    """abort：任务取消收尾 → state{running:false}；无未决确认 → 直接终态。"""
    monkeypatch.setenv("DELTA_FAKE_CHUNK_DELAY_MS", "20")
    session_id = await _open_session(hub, tmp_path)
    channel = hub.subscribe(session_id)
    assert await hub.send(session_id, "长回复") is True
    while not hub.is_running(session_id) or channel.queue.qsize() == 0:
        await asyncio.sleep(0.01)  # 等协程真正开跑（首帧 state 广播）
    assert hub.abort(session_id) is True
    task = hub._tasks[session_id]
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(asyncio.shield(task), timeout=15)
    types = []
    while channel.queue.qsize():
        types.append(channel.queue.get_nowait()["type"])
    assert types[-1] == "state"
    # abort 非运行会话 → False
    assert hub.abort("ghost-session") is False


async def test_pause_sets_status(hub: SessionHub, tmp_path: Path,
                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """A5-1：pause = abort + status=paused + 终态 paused:true。"""
    monkeypatch.setenv("DELTA_FAKE_CHUNK_DELAY_MS", "20")
    session_id = await _open_session(hub, tmp_path)
    channel = hub.subscribe(session_id)
    assert await hub.send(session_id, "长回复") is True
    while not hub.is_running(session_id) or channel.queue.qsize() == 0:
        await asyncio.sleep(0.01)  # 等协程真正开跑（首帧 state 广播）
    assert await hub.pause(session_id) is True
    task = hub._tasks[session_id]
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(asyncio.shield(task), timeout=15)
    row = await hub._service.store.get_session(session_id)
    assert row is not None and row.status == "paused"
    assert hub.is_paused(session_id) is True
    # 终态 paused:true（排空订阅队列）
    last = None
    while channel.queue.qsize():
        last = channel.queue.get_nowait()
    assert last == {"type": "state", "running": False, "paused": True}


async def test_permission_mode(hub: SessionHub, tmp_path: Path) -> None:
    """权限模式：hub 覆盖优先；缺省 service 初始值；写入同步 service.permission。"""
    session_id = await _open_session(hub, tmp_path)
    assert hub.permission_mode(session_id) == "default"
    hub.set_permission_mode(session_id, "yolo")
    assert hub.permission_mode(session_id) == "yolo"
    assert hub._service.permission["mode"] == "yolo"
    assert hub._service.permission["yolo_armed"] is True


async def test_decision_to_result_mapping() -> None:
    """A0.6 映射：allow/allow_session → approved；reject → reason；edit → args。"""
    assert SessionHub._decision_to_result({"kind": "allow"}) == ConfirmResult(approved=True)
    assert SessionHub._decision_to_result(
        {"kind": "allow_session", "tool": "run_command"}
    ) == ConfirmResult(approved=True)
    assert SessionHub._decision_to_result(
        {"kind": "reject", "reason": "不行"}
    ) == ConfirmResult(approved=False, reason="不行")
    assert SessionHub._decision_to_result(
        {"kind": "edit", "args": {"path": "b.txt"}}
    ) == ConfirmResult(approved=True, args={"path": "b.txt"})


async def test_ask_responder_answer_and_timeout(tmp_path: Path) -> None:
    """ask_user 通道：answer 回填 Future；超时 → AskTimeoutError（工具侧 fail Observation）。"""
    service = await make_service(tmp_path)
    try:
        hub = SessionHub(service, SessionRuntime(service.store), ask_timeout_s=0.05)
        responder = hub.ask_responder_for("s9")
        pending = asyncio.create_task(responder("选择方案", ["A", "B"]))
        while not hub._pending_asks:
            await asyncio.sleep(0.005)
        ((key, _future),) = hub._pending_asks.items()
        ask_session_id, request_id = key
        assert ask_session_id == "s9"
        assert hub.answer("s9", request_id, "方案A") is True
        assert await asyncio.wait_for(pending, timeout=5) == "方案A"
        assert hub.answer("s9", request_id, "重复回填") is False  # 已弹出
        # 超时路径
        with pytest.raises(AskTimeoutError):
            await responder("无人应答", None)
    finally:
        await service.close()


async def test_running_sessions_registry(hub: SessionHub, tmp_path: Path,
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """running_sessions：仅 in-process 运行中会话（GET /api/running-sessions 载荷）。"""
    monkeypatch.setenv("DELTA_FAKE_CHUNK_DELAY_MS", "20")
    session_id = await _open_session(hub, tmp_path)
    assert hub.running_sessions() == {"ids": [], "projects": {}}
    await hub.send(session_id, "长回复")
    while not hub.is_running(session_id):
        await asyncio.sleep(0.01)
    assert hub.running_sessions() == {"ids": [session_id], "projects": {}}
    hub.abort(session_id)
