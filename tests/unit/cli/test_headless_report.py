"""headless 报告与退出码判定（T09-2）：headless_exit_code 优先级 + run_headless 协议。

覆盖：4（预算）>（3 轮次上限 | 2 引擎致命）> 0；KeyboardInterrupt → 5；
编排异常 → 1；高危确认 fail-safe 自动拒绝；JSON 报告字段旧版对齐。
"""

from __future__ import annotations

import json
from typing import Any

from delta_agent_langgraph_cli.headless import (
    MAX_TURNS_MARK,
    HeadlessReport,
    headless_exit_code,
    run_headless,
)
from delta_agent_langgraph_shared import AgentError, AgentEvent, ToolCall, UsageSummary


def error_event(message: str) -> AgentEvent:
    """构造 error 事件。"""
    return AgentEvent(type="error", error=AgentError(message=message, retriable=False, fatal=True))


def text_event(text: str) -> AgentEvent:
    """构造 text_delta 事件。"""
    return AgentEvent(type="text_delta", text=text)


# ── headless_exit_code 判定优先级 ─────────────────────────────────────────────


def test_exit_code_ok_when_no_error() -> None:
    """无 error 事件 → 0 / 空 errorCode。"""
    events = [text_event("E2E_FAKE_DONE")]
    assert headless_exit_code(events, budget_exhausted=False) == (0, "")


def test_exit_code_engine_fatal_on_error() -> None:
    """error 事件（非轮次上限文案）→ 2 / engine_fatal。"""
    events = [error_event("上游炸了")]
    assert headless_exit_code(events, budget_exhausted=False) == (2, "engine_fatal")


def test_exit_code_max_turns_by_error_message() -> None:
    """error 事件 message 含契约文案 → 3 / max_turns。"""
    events = [error_event(f"{MAX_TURNS_MARK} 1，终止运行")]
    assert headless_exit_code(events, budget_exhausted=False) == (3, "max_turns")


def test_exit_code_max_turns_by_aggregated_fallback() -> None:
    """兜底：error 事件文案不含契约词，但聚合文本含 → 3 / max_turns。"""
    events = [text_event(f"前缀{MAX_TURNS_MARK}后缀"), error_event("other")]
    assert headless_exit_code(events, budget_exhausted=False) == (3, "max_turns")


def test_exit_code_budget_priority_over_failure() -> None:
    """预算耗尽优先级高于 failed 判定 → 4 / budget_exhausted。"""
    events = [error_event("也失败了")]
    assert headless_exit_code(events, budget_exhausted=True) == (4, "budget_exhausted")


# ── HeadlessReport.to_json 字段对齐 ──────────────────────────────────────────


def test_report_json_camel_fields() -> None:
    """JSON 报告键为旧版 camelCase 契约 + exitCode 兼容字段。"""
    report = HeadlessReport(
        status="completed",
        session_id="sess_x",
        result="done",
        tool_calls=[{"id": "c1", "name": "read_file"}],
        usage={"inputTokens": 1, "outputTokens": 2, "cost": 0.0},
        error_code="",
        exit_code=0,
    )
    payload = json.loads(report.to_json())
    assert set(payload) == {
        "status",
        "sessionId",
        "result",
        "toolCalls",
        "usage",
        "errorCode",
        "exitCode",
    }
    assert payload["sessionId"] == "sess_x"
    assert payload["toolCalls"] == [{"id": "c1", "name": "read_file"}]


# ── run_headless 协议 ────────────────────────────────────────────────────────


class FakeService:
    """AgentService 行为桩（send 事件序列 / 异常 / pending / 预算标记）。"""

    def __init__(
        self,
        events: list[AgentEvent] | None = None,
        *,
        send_exc: Exception | None = None,
        pending: Any | None = None,
        budget_exhausted: bool = False,
    ) -> None:
        self.budget_exhausted = budget_exhausted
        self._events = list(events or [])
        self._send_exc = send_exc
        self._pending = pending
        self.continue_commands: list[Any] = []

    async def send(self, session_id: str, text: str) -> Any:
        """yield 事件序列或抛异常。"""
        if self._send_exc is not None:
            raise self._send_exc
        for event in self._events:
            yield event

    async def resume_pending(self, session_id: str) -> Any:
        """返回待确认集合（None/空表示无）。"""
        pending = self._pending
        self._pending = None
        return pending

    async def continue_run(self, session_id: str, command: Any) -> Any:
        """记录 resume 命令并 yield 事件序列。"""
        self.continue_commands.append(command)
        for event in self._events:
            yield event


async def test_run_headless_collects_report_fields() -> None:
    """正常路径：归集 result/toolCalls/usage，退出码 0。"""
    events = [
        text_event("hello "),
        AgentEvent(
            type="tool_call_start",
            call=ToolCall(id="c1", name="read_file", arguments="{}"),
        ),
        AgentEvent(
            type="usage_summary",
            usage=UsageSummary(input_tokens=10, output_tokens=5, cost=0.0),
        ),
    ]
    service = FakeService(events)
    report = await run_headless(service, "sess_x", "任务", json_output=True)
    assert report.exit_code == 0
    assert report.status == "completed"
    assert report.result == "hello "
    assert report.tool_calls == [{"id": "c1", "name": "read_file"}]
    assert report.usage == {"inputTokens": 10, "outputTokens": 5, "cost": 0.0}
    assert report.error_code == ""


async def test_run_headless_keyboard_interrupt_exits_5() -> None:
    """send 中 KeyboardInterrupt → 5 / interrupted（仍产出报告）。"""
    service = FakeService(send_exc=KeyboardInterrupt())
    report = await run_headless(service, "sess_x", "任务", json_output=True)
    assert report.exit_code == 5
    assert report.status == "interrupted"
    assert report.error_code == "interrupted"


async def test_run_headless_generic_exception_exits_1() -> None:
    """编排异常（如 Provider 解析失败）→ 1 / generic_error。"""
    service = FakeService(send_exc=RuntimeError("resolve failed"))
    report = await run_headless(service, "sess_x", "任务", json_output=True)
    assert report.exit_code == 1
    assert report.status == "failed"
    assert report.error_code == "generic_error"


async def test_run_headless_auto_rejects_confirms() -> None:
    """fail-safe：待确认集合自动逐项拒绝（ConfirmResult(approved=False)）。"""
    events = [text_event("done")]
    pending = type("Pending", (), {"requests": [object()]})()
    service = FakeService(events, pending=pending)
    report = await run_headless(service, "sess_x", "任务", json_output=True)
    assert report.exit_code == 0
    assert len(service.continue_commands) == 1
    command = service.continue_commands[0]
    answers = command.resume  # type: ignore[attr-defined]
    assert len(answers) == 1
    assert answers[0].approved is False


async def test_run_headless_renders_when_not_json() -> None:
    """json_output=False 时事件交由渲染器输出（chat 无 --json 修复口径）。"""
    rendered: list[AgentEvent] = []

    class Recorder:
        def handle(self, event: AgentEvent) -> None:
            rendered.append(event)

    service = FakeService([text_event("流式")])
    report = await run_headless(
        service, "sess_x", "任务", json_output=False, renderer=Recorder()
    )
    assert report.exit_code == 0
    assert len(rendered) == 1
