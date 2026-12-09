"""T13：D-1 幂等 harness（服务级）—— 预置已结算 / 预置已落库 / 四态恢复 / D-2。"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

_YOLO = {"mode": "yolo", "yolo_armed": True, "allowlist": []}
_DEFAULT = {"mode": "default", "yolo_armed": False, "allowlist": []}


async def make_harness(
    tmp_path: Path, idempotency_harness: Any, *, permission: dict[str, Any] | None = None
) -> Any:
    """构建隔离 harness（tmp 业务库 + 内存检查点 + 计数器）。"""
    return await idempotency_harness.create(tmp_path, permission=permission)


async def test_preset_settled_llm_zero_recall(tmp_path: Path, idempotency_harness: Any) -> None:
    """kill 点②预置：已结算 llm_call_id → 零重调（模型调用增量 == 0）。"""
    harness = await make_harness(tmp_path, idempotency_harness)
    try:
        session_id = "sess-idem-llm"
        os.environ["DELTA_FAKE_TOOL"] = "read_file"
        try:
            await harness.run_to_completion(session_id, "第一轮")
            baseline = harness.model_calls
            recall = await harness.preset_settled_llm(session_id)
        finally:
            os.environ.pop("DELTA_FAKE_TOOL", None)
        assert recall == 0  # 预置已结算 → 零重调
        assert harness.model_calls == baseline
    finally:
        await harness.close()


async def test_preset_tool_replay_zero_side_effect(
    tmp_path: Path, idempotency_harness: Any
) -> None:
    """kill 点③预置：已落库 tool_call_id → execute 计数 0、文件内容不变。"""
    harness = await make_harness(tmp_path, idempotency_harness)
    try:
        target = tmp_path / "replay.txt"
        target.write_text("original-content", encoding="utf-8")
        await harness.preset_tool_replay(
            "sess-idem-tool",
            call_id="c1",
            tool="write_file",
            args={"path": str(target), "content": "MUST-NOT-WRITE"},
            output="replayed-from-store",
        )
        assert harness.side_effects == 0  # 已落库 → 不重跑
        assert target.read_text(encoding="utf-8") == "original-content"  # 文件内容不变
    finally:
        await harness.close()


async def test_preset_tool_replay_usage_no_duplicate(
    tmp_path: Path, idempotency_harness: Any
) -> None:
    """预置回放路径不产生重复 usage 行（回放不经过 llm/finish 入账）。"""
    harness = await make_harness(tmp_path, idempotency_harness)
    try:
        os.environ["DELTA_FAKE_TOOL"] = "read_file"
        try:
            await harness.run_to_completion("sess-idem-usage", "正常一轮")
        finally:
            os.environ.pop("DELTA_FAKE_TOOL", None)
        rows_after_normal = await harness.store.count_usage_rows("sess-idem-usage")
        assert rows_after_normal == 1  # scripted 一次运行入账一行

        await harness.preset_tool_replay(
            "sess-idem-usage",
            call_id="cx",
            tool="read_file",
            args={"path": "note.txt"},
            output="replayed",
        )
        assert await harness.store.count_usage_rows("sess-idem-usage") == rows_after_normal
    finally:
        await harness.close()


async def test_kill_after_usage_summary_no_duplicate_rows(
    tmp_path: Path, idempotency_harness: Any
) -> None:
    """kill 点②：usage_summary 后放弃流 → usage 行不重复、副作用不重复。

    usage 行已落库而 assistant 行未 flush（窗口期已知边界：未 flush 文本丢失，
    见 docs/spike-langgraph-api.md「D-1 幂等语义」）。
    """
    harness = await make_harness(tmp_path, idempotency_harness, permission=_YOLO)
    try:
        session_id = "sess-kill-usage"
        os.environ["DELTA_FAKE_TOOL"] = "write_file"
        os.environ["DELTA_FAKE_TOOL_ARGS"] = (
            '{"path":"' + str(tmp_path / "k2.txt") + '","content":"v1"}'
        )
        try:
            events = await harness.send_consume(session_id, "任务", stop_after="usage_summary")
        finally:
            os.environ.pop("DELTA_FAKE_TOOL", None)
            os.environ.pop("DELTA_FAKE_TOOL_ARGS", None)
        assert any(e.type == "usage_summary" for e in events)
        assert harness.side_effects == 1
        assert await harness.store.count_usage_rows(session_id) >= 1

        # 新一轮（kill 后 resume）：不重放已入账轮次
        os.environ["DELTA_FAKE_TOOL"] = "read_file"
        try:
            await harness.run_to_completion(session_id, "继续")
        finally:
            os.environ.pop("DELTA_FAKE_TOOL", None)
        assert harness.side_effects == 1  # 无重复副作用
        # kill 轮已入账 1 行 + 续轮 1 行（无重复入账）
        assert await harness.store.count_usage_rows(session_id) == 2
    finally:
        await harness.close()


async def test_kill_during_confirm_resume_executes_once(
    tmp_path: Path, idempotency_harness: Any
) -> None:
    """kill 点④：confirm 等待中被杀 → resume 后副作用恰执行 1 次。"""
    harness = await make_harness(tmp_path, idempotency_harness, permission=_DEFAULT)
    try:
        session_id = "sess-kill-confirm"
        os.environ["DELTA_FAKE_TOOL"] = "write_file"
        os.environ["DELTA_FAKE_TOOL_ARGS"] = (
            '{"path":"' + str(tmp_path / "k4.txt") + '","content":"v1"}'
        )
        try:
            events = await harness.send_consume(
                session_id, "写文件", stop_after="confirm_request"
            )
        finally:
            os.environ.pop("DELTA_FAKE_TOOL", None)
            os.environ.pop("DELTA_FAKE_TOOL_ARGS", None)
        assert any(e.type == "confirm_request" for e in events)
        assert harness.side_effects == 0  # 等待确认中：尚未执行

        await harness.resume(session_id, approved=True)
        assert harness.side_effects == 1  # 恰执行一次（既不重复也不丢失）

        pending = await harness.runner.resume_pending(session_id)
        assert pending is None  # 运行已完结
    finally:
        await harness.close()


async def test_permission_recovered_after_kill_not_overridden(
    tmp_path: Path, idempotency_harness: Any
) -> None:
    """验收④：权限随检查点恢复生效；resume 参数不覆盖（D-2）。"""
    harness = await make_harness(tmp_path, idempotency_harness, permission=_YOLO)
    try:
        session_id = "sess-perm-idem"
        os.environ["DELTA_FAKE_TOOL"] = "read_file"
        try:
            await harness.run_to_completion(session_id, "第一轮")
        finally:
            os.environ.pop("DELTA_FAKE_TOOL", None)
        before = await harness.runner.state_of(session_id)
        assert before["permission"]["mode"] == "yolo"

        # resume 时传入「试图覆盖」的权限参数 → 不得生效（D-2）
        os.environ["DELTA_FAKE_TOOL"] = "read_file"
        try:
            async for _ in harness.runner.run(
                session_id,
                "继续",
                permission={"mode": "plan", "yolo_armed": False, "allowlist": []},
            ):
                pass
        finally:
            os.environ.pop("DELTA_FAKE_TOOL", None)
        after = await harness.runner.state_of(session_id)
        assert after["permission"] == before["permission"]  # 检查点值未被覆盖
    finally:
        await harness.close()


async def test_four_states_recover_consistently(tmp_path: Path, idempotency_harness: Any) -> None:
    """验收⑤：预算 / todo / 压缩 / 权限四类状态恢复值与中断前一致。"""
    harness = await make_harness(tmp_path, idempotency_harness, permission=_YOLO)
    try:
        session_id = "sess-four-states"
        os.environ["DELTA_FAKE_TOOL"] = "todo_write"
        os.environ["DELTA_FAKE_TOOL_ARGS"] = (
            '{"todos":[{"content":"T13","status":"in_progress"}]}'
        )
        try:
            await harness.run_to_completion(session_id, "建待办")
        finally:
            os.environ.pop("DELTA_FAKE_TOOL", None)
            os.environ.pop("DELTA_FAKE_TOOL_ARGS", None)
        before = await harness.runner.state_of(session_id)

        # 模拟中断后 resume：续聊路径（continue 语义，无任何覆写入口）
        os.environ["DELTA_FAKE_TOOL"] = "read_file"
        try:
            await harness.run_to_completion(session_id, "继续")
        finally:
            os.environ.pop("DELTA_FAKE_TOOL", None)
        after = await harness.runner.state_of(session_id)

        assert after["permission"] == before["permission"]
        # 预算随检查点延续且只累计续轮用量（+100/20）——重复扣费 == 0 的预算口径
        assert after["budget"]["input_tokens"] == before["budget"]["input_tokens"] + 100
        assert after["budget"]["output_tokens"] == before["budget"]["output_tokens"] + 20
        assert after["budget"]["cost"] == before["budget"]["cost"]
        assert after["todos"] == before["todos"] == [
            {"content": "T13", "status": "in_progress"}
        ]
        assert after["summary"] == before["summary"]
        assert after["summary_upto"] == before["summary_upto"]
    finally:
        await harness.close()


def test_harness_counters_are_reusable(
    tmp_path: Path, idempotency_harness: Any
) -> None:
    """harness 双计数器（model_calls / side_effects）可供 T08 直接读取。"""
    import asyncio

    async def scenario() -> tuple[int, int]:
        harness = await make_harness(tmp_path, idempotency_harness, permission=_YOLO)
        try:
            os.environ["DELTA_FAKE_TOOL"] = "write_file"
            os.environ["DELTA_FAKE_TOOL_ARGS"] = (
                '{"path":"' + str(tmp_path / "c.txt") + '","content":"v"}'
            )
            try:
                await harness.run_to_completion("sess-counters", "任务")
            finally:
                os.environ.pop("DELTA_FAKE_TOOL", None)
                os.environ.pop("DELTA_FAKE_TOOL_ARGS", None)
            return harness.model_calls, harness.side_effects
        finally:
            await harness.close()

    model_calls, side_effects = asyncio.run(scenario())
    assert model_calls == 2  # scripted 两轮
    assert side_effects == 1  # write_file 执行一次
