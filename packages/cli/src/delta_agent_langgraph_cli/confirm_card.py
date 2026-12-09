"""Rich 确认卡：ConfirmRequest → ConfirmResult（允许 / 编辑 / 拒绝）。

本模块的「确认卡」指的是交互式高危工具确认 UI，不是 ask_user 提问通道
（D-3：ask_user 由工具在 headless 下报错、交互式经 ctx.ask_user 通道，均不经本卡）。
"""

from __future__ import annotations

import json

from rich.console import Console
from rich.prompt import Prompt

from delta_agent_langgraph_core.tools.base import ConfirmResult
from delta_agent_langgraph_shared import ConfirmRequest

__all__ = ["render_and_wait"]


def render_and_wait(
    request: ConfirmRequest, console: Console | None = None
) -> ConfirmResult:
    """渲染一张确认卡并阻塞等待用户裁决。"""
    view = console or Console()
    view.print(
        f"[yellow]确认请求[/yellow] [bold]{request.tool}[/bold] "
        f"{json.dumps(request.args, ensure_ascii=False)}\n"
        f"[dim]{request.reason}[/dim]"
    )
    choice = Prompt.ask(
        "a 允许 / e 编辑参数 / n 拒绝", choices=["a", "e", "n"], default="n"
    )
    if choice == "a":
        return ConfirmResult(approved=True)
    if choice == "e":
        raw = Prompt.ask("输入新参数 JSON", default=json.dumps(request.args, ensure_ascii=False))
        try:
            edited = json.loads(raw)
        except (TypeError, ValueError):
            view.print("[red]参数 JSON 解析失败，按拒绝处理[/red]")
            return ConfirmResult(approved=False)
        if not isinstance(edited, dict):
            view.print("[red]参数必须是 JSON 对象，按拒绝处理[/red]")
            return ConfirmResult(approved=False)
        return ConfirmResult(approved=True, args=edited)
    return ConfirmResult(approved=False)
