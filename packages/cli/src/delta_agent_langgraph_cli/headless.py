"""headless 单发运行 + --json 报告 + 退出码 0–5 完整协议（T09-2）。

本模块的「headless」指的是无交互终端的一次性运行（run/chat --json）：
无确认卡 —— 高危确认**自动拒绝**（fail-safe，含 worker 子图 interrupt）；
D-3：ask_user 不产生 confirm_request，由工具自身返回旧版 fail 错误，本模块
不做任何自动应答。

退出码（对齐旧版 ``delta_agent_cli/headless.py`` L92–137 + shared/errors.py，
判定顺序即优先级）：

- 5 interrupted：KeyboardInterrupt / asyncio.CancelledError（真实 SIGINT 主路径：
  Runner 取消主任务 → CancelledError；仍输出 JSON 报告后退出）；
- 1 generic_error：命令层编排异常（Provider 解析失败、会话不存在等）；
- 4 budget_exhausted：流中出现过 ``budget_warning(used_pct >= 1.0)``，
  **优先级高于 failed 判定**；
- 3 max_turns：流中出现 ``error`` 事件且 message 含判定契约文案
  「已达最大轮次上限」（跨版本稳定契约）；
- 2 engine_fatal：流中出现 ``error`` 事件且非轮次上限；
- 0 ok：事件流正常收尾。

JSON 报告字段对齐旧版：``status / sessionId / result / toolCalls[{id,name}] /
usage / errorCode``，另保留 ``exitCode`` 便于脚本消费（有意偏离：旧版无此字段）。
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any

from langgraph.types import Command
from rich.console import Console

from delta_agent_langgraph_core.session import AgentService
from delta_agent_langgraph_core.tools.base import ConfirmResult
from delta_agent_langgraph_shared import (
    EXIT_BUDGET_EXHAUSTED,
    EXIT_ENGINE_FATAL,
    EXIT_GENERIC_ERROR,
    EXIT_INTERRUPTED,
    EXIT_MAX_TURNS,
    EXIT_OK,
    AgentEvent,
)

__all__ = ["HeadlessReport", "headless_exit_code", "run_headless"]

#: 轮次上限判定契约文案（跨版本稳定，禁止改动 finish 文案）
MAX_TURNS_MARK = "已达最大轮次上限"

#: fail-safe 自动拒绝轮数上限（多条 confirm 连续拒绝循环保留）
_MAX_REJECT_ROUNDS = 10


@dataclass
class HeadlessReport:
    """--json 报告载荷（字段对齐旧版 + exitCode 兼容字段）。"""

    status: str = "completed"
    session_id: str = ""
    result: str = ""
    tool_calls: list[dict[str, str]] = field(default_factory=list)
    usage: dict[str, float] | None = None
    error_code: str = ""
    exit_code: int = EXIT_OK

    def to_json(self) -> str:
        """序列化为单行 JSON（camelCase）。"""
        return json.dumps(
            {
                "status": self.status,
                "sessionId": self.session_id,
                "result": self.result,
                "toolCalls": self.tool_calls,
                "usage": self.usage,
                "errorCode": self.error_code,
                "exitCode": self.exit_code,
            },
            ensure_ascii=False,
        )


def headless_exit_code(
    events: list[AgentEvent], budget_exhausted: bool
) -> tuple[int, str]:
    """按事件序列判定 (退出码, errorCode)；顺序 4 → (3|2) → 0（A1.3）。

    轮次上限判定：``error`` 事件 message 含契约文案；兜底再查聚合文本
    （旧版口径 ``_MAX_TURNS_MARK in report.result``）。
    """
    failed = False
    max_turns = False
    aggregated = ""
    for event in events:
        if event.type == "text_delta" and event.text:
            aggregated += event.text
        if event.type == "error" and event.error is not None:
            failed = True
            if MAX_TURNS_MARK in event.error.message:
                max_turns = True
    if not max_turns and MAX_TURNS_MARK in aggregated:
        max_turns = True
    if budget_exhausted:
        return EXIT_BUDGET_EXHAUSTED, "budget_exhausted"
    if failed:
        if max_turns:
            return EXIT_MAX_TURNS, "max_turns"
        return EXIT_ENGINE_FATAL, "engine_fatal"
    return EXIT_OK, ""


async def run_headless(
    service: AgentService,
    session_id: str,
    text: str,
    *,
    json_output: bool = True,
    renderer: Any | None = None,
    console: Console | None = None,
) -> HeadlessReport:
    """单发运行：收集文本/工具调用/用量；高危确认自动拒绝；退出码 0–5。

    Args:
        service: 会话门面（send / resume_pending / continue_run）。
        session_id: 会话 id。
        text: 任务文本。
        json_output: True 时不做终端渲染（渲染由调用方输出 JSON）。
        renderer: ``json_output=False`` 时的流式渲染器（chat 无 --json 路径）。
        console: fail-safe 提示输出通道。

    Returns:
        HeadlessReport（调用方按 ``exit_code`` 退出、按需输出 JSON）。
    """
    view = console or Console()
    collected: list[AgentEvent] = []
    output_parts: list[str] = []
    tool_calls: list[dict[str, str]] = []
    usage: dict[str, float] | None = None
    status = "completed"
    error_code = ""
    exit_code = EXIT_OK

    async def consume(events: Any) -> None:
        """消费一段事件流并归集报告字段。"""
        nonlocal usage
        async for event in events:
            collected.append(event)
            if event.type == "text_delta" and event.text is not None:
                output_parts.append(event.text)
            elif event.type == "tool_call_start" and event.call is not None:
                # 对齐旧版 toolCalls 形态：{id, name}
                tool_calls.append({"id": event.call.id, "name": event.call.name})
            elif event.type == "usage_summary" and event.usage is not None:
                usage = {
                    "inputTokens": event.usage.input_tokens,
                    "outputTokens": event.usage.output_tokens,
                    "cost": event.usage.cost,
                }
            if renderer is not None and not json_output:
                renderer.handle(event)

    try:
        await consume(service.send(session_id, text))
        # 高危确认 fail-safe：自动拒绝（ask_user 永不出现在此列表，D-3）。
        for _ in range(_MAX_REJECT_ROUNDS):
            pending = await service.resume_pending(session_id)
            if pending is None or not pending.requests:
                break
            view.print(f"[dim]headless 自动拒绝 {len(pending.requests)} 项高危确认[/dim]")
            answers = [ConfirmResult(approved=False) for _ in pending.requests]
            await consume(service.continue_run(session_id, Command(resume=answers)))
    except KeyboardInterrupt:
        report = HeadlessReport(
            status="interrupted",
            session_id=session_id,
            result="".join(output_parts),
            tool_calls=tool_calls,
            usage=usage,
            error_code="interrupted",
            exit_code=EXIT_INTERRUPTED,
        )
        return report
    except asyncio.CancelledError:
        # 真实 SIGINT 主路径（Python 3.11 asyncio.Runner：首个 SIGINT 取消主任务
        # → CancelledError 自 bridge.translate 重抛至此）。吞取消、照常产出
        # interrupted 报告（A1.3：exit 5 仍输出 JSON 报告）；进程边界不再重抛
        # ——调用方 asyncio.run 收到正常返回值 → 报告输出 + typer.Exit(5)。
        return HeadlessReport(
            status="interrupted",
            session_id=session_id,
            result="".join(output_parts),
            tool_calls=tool_calls,
            usage=usage,
            error_code="interrupted",
            exit_code=EXIT_INTERRUPTED,
        )
    except Exception as exc:  # noqa: BLE001 — 会话编排异常 → 退出码 1
        return HeadlessReport(
            status="failed",
            session_id=session_id,
            result=str(exc),
            tool_calls=tool_calls,
            usage=usage,
            error_code="generic_error",
            exit_code=EXIT_GENERIC_ERROR,
        )

    exit_code, error_code = headless_exit_code(collected, service.budget_exhausted)
    if exit_code == EXIT_BUDGET_EXHAUSTED:
        status = "budget_exhausted"
    elif exit_code in (EXIT_ENGINE_FATAL, EXIT_MAX_TURNS):
        status = "failed"
    return HeadlessReport(
        status=status,
        session_id=session_id,
        result="".join(output_parts),
        tool_calls=tool_calls,
        usage=usage,
        error_code=error_code,
        exit_code=exit_code,
    )
