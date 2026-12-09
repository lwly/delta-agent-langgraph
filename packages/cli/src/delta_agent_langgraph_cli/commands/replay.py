"""``delta-lg replay``：会话时间线回放（M4/T10-3，F-23）。

本模块的「回放」指的是按 user 消息切分任务边界的只读渲染（切分口径
core/session/runs.py，host GET /runs 共用），不是引擎 resume 也不触碰图。
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from delta_agent_langgraph_shared import EXIT_GENERIC_ERROR, EXIT_OK, ConfigDirs

_TOOL_PREVIEW = 200
"""tool 行渲染截断长度（旧版 replay 同口径）。"""


def _render(rows, console: Console) -> int:
    """渲染任务分段（Rich：任务分隔线 + user/assistant/tool 行）；返回段数。"""
    from delta_agent_langgraph_core.session.runs import split_task_rows

    spans = split_task_rows(rows)
    for idx, span in enumerate(spans, start=1):
        console.rule(f"任务 {idx}")
        console.print(f"[bold cyan]user[/] {span.user_text}")
        for row in span.rows[1:]:
            message = row.message
            if message.role == "assistant":
                if message.content:
                    console.print(f"[bold green]assistant[/] {message.content}")
                for call in message.tool_calls or []:
                    console.print(f"[bold green]assistant[/] 调用工具 [magenta]{call.name}[/]")
            elif message.role == "tool":
                console.print(f"[yellow]tool[/] {message.content[:_TOOL_PREVIEW]}")
    return len(spans)


async def _replay(session_id: str, project_id: str | None, db_path: str | None) -> int:
    from delta_agent_langgraph_core.session.store import SessionStore

    db_path = Path(db_path).expanduser() if db_path else ConfigDirs.db_path()
    store = await SessionStore.create(db_path)
    try:
        row = await store.get_session(session_id)
        if row is None:
            typer.echo(f"会话不存在: {session_id}", err=True)
            return EXIT_GENERIC_ERROR
        if project_id is not None and row.project_id != project_id:
            typer.echo("会话不属于指定项目", err=True)
            return EXIT_GENERIC_ERROR
        rows = await store.list_messages_detailed(session_id)
        console = Console()
        console.print(
            f"[bold]会话[/] {session_id}（mode={row.mode}，消息 {len(rows)} 条）"
        )
        segments = _render(rows, console)
        console.print(f"[bold]共 {segments} 个任务段[/]")
        return EXIT_OK
    finally:
        await store.close()


def replay(
    session_id: Annotated[str, typer.Argument(help="会话 id")],
    project: Annotated[str | None, typer.Option("--project", help="校验所属项目 id")] = None,
    db: Annotated[
        str | None, typer.Option("--db", help="业务库路径（缺省 ~/.delta-lg/agent.db）")
    ] = None,
) -> None:
    """按任务边界回放会话时间线（只读）。"""
    exit_code = asyncio.run(_replay(session_id, project, db))
    if exit_code != EXIT_OK:
        raise typer.Exit(exit_code)


__all__ = ["replay"]
