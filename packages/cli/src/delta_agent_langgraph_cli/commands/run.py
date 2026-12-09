"""run 命令：headless 单发（--json 报告）或流式渲染 + 退出码 0–5。

本模块的「run」指的是一次性任务执行（无 REPL、无确认卡），不是图节点运行。

T09-2：退出码 0–5 全语义 + 旧版 JSON 报告字段；``--mode`` 接入（kebab → snake）。
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import typer
from rich.console import Console

from delta_agent_langgraph_shared import EXIT_GENERIC_ERROR

from ..headless import run_headless
from ..runtime import RunOptions, create_service, normalize_mode
from ..ui.renderer import StreamRenderer


def run(
    task: str = typer.Argument(..., help="任务文本"),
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
    """run：headless 执行任务并输出报告。"""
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
        asyncio.run(_run(options, task))
    except typer.Exit:
        raise
    except KeyboardInterrupt:
        raise typer.Exit(5) from None
    except asyncio.CancelledError:
        # run_headless 之外的取消残余（如 finally 清理期）：同样按 SIGINT 口径退出
        raise typer.Exit(5) from None
    except Exception as exc:  # noqa: BLE001 - CLI 入口兜底转退出码
        Console().print(f"[red]✗ {exc}[/red]")
        raise typer.Exit(EXIT_GENERIC_ERROR) from exc


async def _run(options: RunOptions, task: str) -> None:
    """装配服务 → headless 运行 → JSON 报告/流式渲染 → 退出码。"""
    service, _registry, runtime = await create_service(options)
    try:
        project_id = await service.ensure_project(str(options.project_root))
        handle = await service.open_session(project_id, mode=options.mode)
        await runtime.register_session(handle.id)  # 预热记忆/Skills 会话缓存（M4）
        report = await run_headless(
            service,
            handle.id,
            task,
            json_output=options.json_output,
            renderer=StreamRenderer() if not options.json_output else None,
        )
        if options.json_output:
            typer.echo(report.to_json())
        raise typer.Exit(report.exit_code)
    finally:
        await service.close()
