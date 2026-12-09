"""resume 命令：--list 列会话；resume <id> 续跑未决运行。

本模块的「resume」指的是把 thread（thread_id = sessionId）上未完成的图运行
继续推进（未决确认先重现再裁决），不是重新发起全新任务（run/chat 负责）。

D-2：resume 不设权限覆写入口——权限/预算/摘要随检查点恢复。
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import typer
from langgraph.types import Command
from rich.console import Console
from rich.table import Table

from delta_agent_langgraph_core.session import AgentService
from delta_agent_langgraph_core.tools.base import ConfirmResult
from delta_agent_langgraph_shared import EXIT_GENERIC_ERROR, AgentEvent, UsageSummary

from ..confirm_card import render_and_wait
from ..headless import HeadlessReport, headless_exit_code
from ..repl import consume_events
from ..runtime import RunOptions, create_service
from ..ui.renderer import StreamRenderer


def resume(
    session_id: str | None = typer.Argument(None, help="会话 id；省略配合 --list"),
    list_sessions: bool = typer.Option(False, "--list", help="列出当前项目会话"),
    json_output: bool = typer.Option(False, "--json", help="headless JSON 输出"),
    provider: str = typer.Option("", "--provider", help="Provider"),
    model: str = typer.Option("", "--model", help="模型名"),
    max_cost: float = typer.Option(5.0, "--max-cost", help="成本预算（上限仍取 CLI 参数）"),
    max_turns: int = typer.Option(50, "--max-turns", help="轮次上限"),
) -> None:
    """resume：列出会话或继续未决运行。

    D-2：权限随检查点恢复（本命令无 --permission/--yolo 覆写入口）。
    """
    options = RunOptions(
        provider=provider,
        model=model,
        max_cost=max_cost,
        max_turns=max_turns,
        json_output=json_output,
        project_root=Path.cwd(),
    )
    try:
        asyncio.run(_resume(options, session_id, list_sessions))
    except typer.Exit:
        raise
    except Exception as exc:  # noqa: BLE001 - CLI 入口兜底转退出码
        Console().print(f"[red]✗ {exc}[/red]")
        raise typer.Exit(EXIT_GENERIC_ERROR) from exc


async def _resume(
    options: RunOptions, session_id: str | None, list_sessions: bool
) -> None:
    """按 --list / resume <id> 分流。"""
    console = Console()
    service, _registry, runtime = await create_service(options)
    try:
        project_id = await service.ensure_project(str(options.project_root))
        if list_sessions or session_id is None:
            await _print_sessions(console, service, project_id)
            return
        row = await service.store.get_session(session_id)
        if row is None:
            console.print(f"[red]会话不存在: {session_id}[/red]")
            raise typer.Exit(EXIT_GENERIC_ERROR)
        await runtime.register_session(session_id)  # 预热记忆/Skills 会话缓存（M4）
        pending = await service.resume_pending(session_id)
        if pending is None:
            console.print("[dim]该会话无未完成运行[/dim]")
            return
        if pending.requests:
            if options.json_output:
                # headless fail-safe：自动拒绝（D-3：ask_user 不在此列表）
                answers = [ConfirmResult(approved=False) for _ in pending.requests]
                report = await _headless_continue(service, session_id, answers)
                typer.echo(report.to_json())
                raise typer.Exit(report.exit_code)
            await consume_events(
                service,
                session_id,
                service.continue_run(
                    session_id,
                    Command(resume=[render_and_wait(req) for req in pending.requests]),
                ),
                StreamRenderer(),
            )
            return
        await consume_events(
            service,
            session_id,
            service.continue_run(session_id, Command(resume=None)),
            StreamRenderer(),
        )
    finally:
        await service.close()


async def _headless_continue(
    service: AgentService, session_id: str, answers: list[ConfirmResult]
) -> HeadlessReport:
    """headless 确认后继续运行并归集报告。"""
    collected: list[AgentEvent] = []
    async for event in service.continue_run(session_id, Command(resume=answers)):
        collected.append(event)
    usage = next(
        (
            event.usage
            for event in reversed(collected)
            if event.type == "usage_summary" and event.usage is not None
        ),
        None,
    )
    usage_dict: dict[str, float] | None = (
        {
            "inputTokens": usage.input_tokens,
            "outputTokens": usage.output_tokens,
            "cost": usage.cost,
        }
        if isinstance(usage, UsageSummary)
        else None
    )
    return HeadlessReport(
        session_id=session_id,
        output="".join(
            event.text or "" for event in collected if event.type == "text_delta"
        ),
        usage=usage_dict,
        exit_code=headless_exit_code(collected, service.budget_exhausted),
    )


async def _print_sessions(
    console: Console, service: AgentService, project_id: str
) -> None:
    """--list 表格输出。"""
    table = Table(title="会话列表")
    table.add_column("id")
    table.add_column("title")
    table.add_column("mode")
    table.add_column("updated_at")
    for row in await service.list_sessions(project_id):
        table.add_row(row.id, row.title, row.mode, row.updated_at)
    console.print(table)
