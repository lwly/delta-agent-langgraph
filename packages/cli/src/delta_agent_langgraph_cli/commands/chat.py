"""chat 命令：带任务参数单发（--json headless / 无 --json 流式渲染），无参数进 REPL。

本模块的「chat」指的是主交互入口，不是工具调用或模型请求本身。

T09-2 修正：``chat <任务>`` 无 ``--json`` 时走 renderer 流式渲染 + 退出码
（M1 骨架期误输出 JSON，已按 A1.5 对齐）；``--mode`` 接入（kebab → snake）。
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import typer
from rich.console import Console

from delta_agent_langgraph_shared import EXIT_GENERIC_ERROR

from ..headless import run_headless
from ..repl import run_repl
from ..runtime import RunOptions, create_service, normalize_mode
from ..ui.renderer import StreamRenderer


def chat(
    task: str | None = typer.Argument(None, help="可选任务；省略进入 REPL"),
    json_output: bool = typer.Option(False, "--json", help="headless JSON 报告"),
    provider: str = typer.Option(
        "", "--provider", help="Provider（fake/scripted/error/burn/anthropic）"
    ),
    model: str = typer.Option("", "--model", help="模型名"),
    permission: str = typer.Option("default", "--permission", help="plan|default|yolo"),
    yolo: bool = typer.Option(False, "--yolo", help="yolo 双重开启"),
    max_cost: float = typer.Option(5.0, "--max-cost", help="成本预算"),
    max_turns: int = typer.Option(50, "--max-turns", help="轮次上限"),
    mode: str = typer.Option(
        "react", "--mode", help="执行模式 react|plan-execute|multi-agent"
    ),
) -> None:
    """chat：交互式会话（无任务参数）或单发任务。"""
    options = RunOptions(
        provider=provider,
        model=model,
        permission=permission,
        yolo=yolo,
        max_cost=max_cost,
        max_turns=max_turns,
        json_output=json_output,
        mode=normalize_mode(mode),
        project_root=Path.cwd(),
    )
    try:
        asyncio.run(_chat(options, task))
    except typer.Exit:
        raise
    except KeyboardInterrupt:
        raise typer.Exit(5) from None
    except asyncio.CancelledError:
        # 真实 SIGINT 主路径之外的取消残余：同样按 SIGINT 口径退出
        raise typer.Exit(5) from None
    except Exception as exc:  # noqa: BLE001 - CLI 入口兜底转退出码
        Console().print(f"[red]✗ {exc}[/red]")
        raise typer.Exit(EXIT_GENERIC_ERROR) from exc


async def _chat(options: RunOptions, task: str | None) -> None:
    """装配服务后按模式分流。"""
    service, _registry, runtime = await create_service(options)
    try:
        project_id = await service.ensure_project(str(options.project_root))
        handle = await service.open_session(project_id, mode=options.mode)
        await runtime.register_session(handle.id)  # 预热记忆/Skills 会话缓存（M4）
        if task is None and not options.json_output:
            await run_repl(service, handle)
            return
        report = await run_headless(
            service,
            handle.id,
            task or "",
            json_output=options.json_output,
            renderer=StreamRenderer() if not options.json_output else None,
        )
        if options.json_output:
            typer.echo(report.to_json())
        raise typer.Exit(report.exit_code)
    finally:
        await service.close()
