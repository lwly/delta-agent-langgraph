"""REPL：消费 AgentEvent 流 + 中断后确认循环。

本模块的「交互循环」指的是 读输入 → send → 渲染 → 确认卡 → continue 的终端会话，
不是 headless 单发（headless.py）。退出命令 /exit、/quit。
"""

from __future__ import annotations

from typing import Any

from langgraph.types import Command
from rich.console import Console
from rich.prompt import Prompt

from delta_agent_langgraph_core.session import AgentService, SessionHandle

from .confirm_card import render_and_wait
from .ui.renderer import StreamRenderer

__all__ = ["consume_events", "run_repl"]

_EXIT_COMMANDS = frozenset({"/exit", "/quit"})


async def consume_events(
    service: AgentService,
    session_id: str,
    events: Any,
    renderer: StreamRenderer,
) -> None:
    """消费事件流；流止后若有未决确认 → 确认卡 → Command(resume) 继续。"""
    async for event in events:
        renderer.handle(event)
    while True:
        pending = await service.resume_pending(session_id)
        if pending is None or not pending.requests:
            return
        answers = [render_and_wait(request) for request in pending.requests]
        follow_up: Any = service.continue_run(
            session_id, Command(resume=answers)
        )
        async for event in follow_up:
            renderer.handle(event)


async def run_repl(
    service: AgentService,
    handle: SessionHandle,
    renderer: StreamRenderer | None = None,
) -> None:
    """交互式会话循环（M1：/exit /quit 退出）。"""
    view = renderer or StreamRenderer()
    console = Console()
    console.print(f"[dim]会话 {handle.id}（/exit 退出）[/dim]")
    while True:
        try:
            text = Prompt.ask("you")
        except (KeyboardInterrupt, EOFError):
            console.print()
            return
        if text.strip() in _EXIT_COMMANDS:
            return
        if not text.strip():
            continue
        await consume_events(service, handle.id, service.send(handle.id, text), view)
