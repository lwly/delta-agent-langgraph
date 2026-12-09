"""E2E：D-1 幂等 kill 点矩阵（T13，M1 内存检查点可达范围）。

kill 点口径（与 tests/fixtures/idempotency_harness.py 一致）：
① llm 流式进行中 → 窗口期行为（副作用 0；扣费按新轮重计，T08 边界如实记录）；
② llm 已入账未写 messages → usage 行不重复、副作用不重复；
③ tools 部分副作用已落库 → ResultStore 回放，execute 计数 0；
④ confirm 等待中 → resume 后副作用恰执行 1 次。

通过 AgentService 完整装配链驱动（与 CLI create_service 同口径），验证生产装配下的幂等语义。
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

_YOLO = {"mode": "yolo", "yolo_armed": True, "allowlist": []}
_DEFAULT = {"mode": "default", "yolo_armed": False, "allowlist": []}


def test_kill_during_llm_streaming_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, idempotency_harness: Any
) -> None:
    """kill 点①：llm 流式中放弃 → 副作用 0；扣费按新轮重计（T08 边界，如实记录）。"""

    async def scenario() -> tuple[int, int, int]:
        harness = await idempotency_harness.create(tmp_path, permission=_YOLO)
        try:
            monkeypatch.setenv("DELTA_FAKE_TOOL", "read_file")
            monkeypatch.setenv("DELTA_FAKE_PROVIDER", "scripted")
            try:
                # llm 流式第一个 text_delta 到达即放弃（kill 点①）
                await harness.send_consume(
                    "sess-k1", "任务", stop_after="text_delta"
                )
                effects_after_kill = harness.side_effects
                # resume：新轮重跑（窗口期已知边界）
                await harness.run_to_completion("sess-k1", "继续")
                return (
                    effects_after_kill,
                    harness.side_effects,
                    await harness.store.count_usage_rows("sess-k1"),
                )
            finally:
                monkeypatch.delenv("DELTA_FAKE_TOOL", raising=False)
                monkeypatch.delenv("DELTA_FAKE_PROVIDER", raising=False)
        finally:
            await harness.close()

    effects_after_kill, effects_after_resume, usage_rows = asyncio.run(scenario())
    assert effects_after_kill == 0  # 工具未执行 → 无副作用
    assert effects_after_resume == 0  # 续轮 read_file → 仍无副作用
    assert usage_rows == 1  # 续轮入账 1 行（kill 轮未入账：llm 未结算即被杀）


def test_kill_after_usage_summary_no_double_charge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, idempotency_harness: Any
) -> None:
    """kill 点②：usage 入账后杀 → resume 后 usage 行 / 副作用均不重复。"""

    async def scenario() -> tuple[int, int, int]:
        harness = await idempotency_harness.create(tmp_path, permission=_YOLO)
        try:
            monkeypatch.setenv("DELTA_FAKE_TOOL", "write_file")
            monkeypatch.setenv(
                "DELTA_FAKE_TOOL_ARGS",
                '{"path":"' + str(tmp_path / "e2e-k2.txt") + '","content":"v1"}',
            )
            try:
                await harness.send_consume("sess-k2", "任务", stop_after="usage_summary")
            finally:
                monkeypatch.delenv("DELTA_FAKE_TOOL", raising=False)
                monkeypatch.delenv("DELTA_FAKE_TOOL_ARGS", raising=False)
            effects_after_kill = harness.side_effects

            monkeypatch.setenv("DELTA_FAKE_TOOL", "read_file")
            try:
                await harness.run_to_completion("sess-k2", "继续")
            finally:
                monkeypatch.delenv("DELTA_FAKE_TOOL", raising=False)
            return (
                effects_after_kill,
                harness.side_effects,
                await harness.store.count_usage_rows("sess-k2"),
            )
        finally:
            await harness.close()

    effects_after_kill, effects_after_resume, usage_rows = asyncio.run(scenario())
    assert effects_after_kill == 1
    assert effects_after_resume == 1  # 重复副作用 == 0
    assert usage_rows == 2  # 重复扣费行 == 0（kill 轮 1 + 续轮 1）


def test_kill_during_tools_replay_not_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, idempotency_harness: Any
) -> None:
    """kill 点③：已落库 tool_call_id → 回放不重跑（execute 计数 0，文件不变）。"""

    async def scenario() -> tuple[int, str]:
        harness = await idempotency_harness.create(tmp_path, permission=_YOLO)
        try:
            target = tmp_path / "e2e-k3.txt"
            target.write_text("original", encoding="utf-8")
            await harness.preset_tool_replay(
                "sess-k3",
                call_id="c9",
                tool="write_file",
                args={"path": str(target), "content": "MUST-NOT-WRITE"},
                output="replayed",
            )
            return harness.side_effects, target.read_text(encoding="utf-8")
        finally:
            await harness.close()

    side_effects, content = asyncio.run(scenario())
    assert side_effects == 0  # 重复副作用 == 0
    assert content == "original"  # 文件内容不变


def test_kill_during_confirm_resume_executes_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, idempotency_harness: Any
) -> None:
    """kill 点④：confirm 等待中杀 → resume 后副作用恰 1 次。"""

    async def scenario() -> tuple[int, int]:
        harness = await idempotency_harness.create(tmp_path, permission=_DEFAULT)
        try:
            monkeypatch.setenv("DELTA_FAKE_TOOL", "write_file")
            monkeypatch.setenv(
                "DELTA_FAKE_TOOL_ARGS",
                '{"path":"' + str(tmp_path / "e2e-k4.txt") + '","content":"v1"}',
            )
            try:
                await harness.send_consume("sess-k4", "写文件", stop_after="confirm_request")
            finally:
                monkeypatch.delenv("DELTA_FAKE_TOOL", raising=False)
                monkeypatch.delenv("DELTA_FAKE_TOOL_ARGS", raising=False)
            effects_before = harness.side_effects
            await harness.resume("sess-k4", approved=True)
            return effects_before, harness.side_effects
        finally:
            await harness.close()

    effects_before, effects_after = asyncio.run(scenario())
    assert effects_before == 0  # 等待确认中未执行
    assert effects_after == 1  # 恰执行一次
