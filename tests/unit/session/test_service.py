"""AgentService：send 落库时序（assistant(tool_calls) → tool）/ usage / 压缩记录。"""

from __future__ import annotations

from pathlib import Path

from delta_agent_langgraph_core.context import ContextCompressor
from delta_agent_langgraph_core.graph import RunLimits
from delta_agent_langgraph_core.llm.fake import FakeChatModel
from delta_agent_langgraph_core.prompts import PromptAssembler
from delta_agent_langgraph_core.runtime import make_checkpointer
from delta_agent_langgraph_core.session import AgentService
from delta_agent_langgraph_core.tools.registry import ToolRegistry


async def make_service(tmp_path: Path, **kwargs: object) -> AgentService:
    """构建最小服务（fake 模型 + 内存检查点 + 独立 DB）。"""
    registry = ToolRegistry()
    registry.register_builtins()
    limits = RunLimits(
        max_turns=10,
        token_budget=100_000,
        project_root=tmp_path,
        session_id="svc",
        project_id="svc",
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


async def test_send_persists_user_assistant_tool_pairing(tmp_path: Path) -> None:
    """send 后 DB 序列：user → assistant(tool_calls) → tool → assistant(终答案)。"""
    service = await make_service(tmp_path)
    try:
        project_id = await service.ensure_project(str(tmp_path))
        handle = await service.open_session(project_id)
        events = [event async for event in service.send(handle.id, "读取 note.txt")]
        assert events[-1].type == "done"

        messages = await service.store.list_messages(handle.id)
        roles = [message.role for message in messages]
        assert roles == ["user", "assistant", "tool", "assistant"]
        # assistant(tool_calls) 行先于 tool 行（Provider 配对约束）
        assert messages[1].tool_calls is not None
        assert messages[1].tool_calls[0].name == "read_file"
        assert messages[2].tool_call_id == messages[1].tool_calls[0].id

        usage = await service.store.sum_usage(handle.id)
        assert usage.input_tokens == 200 and usage.output_tokens == 40
    finally:
        await service.close()


async def test_error_scene_persists_no_usage(tmp_path: Path) -> None:
    """error 剧本：user + 无 assistant 配对；usage 0/0。"""
    service = await make_service(tmp_path, mode="error")
    try:
        project_id = await service.ensure_project(str(tmp_path))
        handle = await service.open_session(project_id)
        events = [event async for event in service.send(handle.id, "hi")]
        assert events[0].type == "error"
        messages = await service.store.list_messages(handle.id)
        # 终止 note（上游调用失败，终止）落为 assistant 行（对齐旧版 _finish 落库）
        assert [m.role for m in messages] == ["user", "assistant"]
        assert messages[1].content == "上游调用失败，终止"
        usage = await service.store.sum_usage(handle.id)
        assert usage.input_tokens == 0
    finally:
        await service.close()


async def test_budget_rebuilt_from_usage_on_hydrate(tmp_path: Path) -> None:
    """空线程 hydrate：预算由 usage 表求和重建（隔离内存检查点模拟重启）。"""
    service = await make_service(tmp_path)
    session_id = ""
    try:
        project_id = await service.ensure_project(str(tmp_path))
        handle = await service.open_session(project_id)
        session_id = handle.id
        async for _ in service.send(handle.id, "第一轮"):
            pass
        first_usage = await service.store.sum_usage(handle.id)
        assert first_usage.input_tokens == 200
    finally:
        await service.close()

    # 模拟重启：全新服务/内存检查点，同 DB hydrate（send 时重建预算并注入历史）
    service2 = await make_service(tmp_path)
    try:
        handle = await service2.open_session("reopened", session_id=session_id)
        async for _ in service2.send(handle.id, "第二轮"):
            pass
        state = await service2.runner.state_of(handle.id)
        # hydrate 后预算 = usage 表求和（第一轮 200/40）+ 第二轮模型调用（100/20）
        assert state["budget"]["input_tokens"] == 300
        assert state["budget"]["output_tokens"] == 60
        messages = await service2.store.list_messages(handle.id)
        # 第一轮 4 条 + 第二轮 user/assistant 终答案（fake 见 tool 结果直接终答）
        assert len(messages) == 6
    finally:
        await service2.close()
