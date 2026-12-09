"""流式渲染器：AgentEvent → Rich 终端输出（text/thinking/tool/compact）。

本模块的「渲染」指的是把事件流实时画到终端，不是业务库持久化（服务层负责），
也不是 --json headless 报告（headless.py）。
"""

from __future__ import annotations

import json

from rich.console import Console

from delta_agent_langgraph_shared import AgentEvent

__all__ = ["StreamRenderer"]


class StreamRenderer:
    """消费 AgentEvent 并流式渲染（REPL 用；headless 不挂载）。"""

    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console()
        self._line_open = False

    def handle(self, event: AgentEvent) -> None:
        """按事件类型渲染。"""
        if event.type == "text_delta":
            self._write_text(event.text or "")
        elif event.type == "thinking_delta":
            self._break_line()
            self.console.print(f"[dim]… {event.text or ''}[/dim]")
        elif event.type == "tool_call_start":
            self._break_line()
            self.console.print(f"→ {event.call.name}({event.call.arguments})")
        elif event.type == "tool_result":
            self._break_line()
            assert event.result is not None
            status = "[green]ok[/green]" if event.result.ok else "[red]fail[/red]"
            preview = event.result.output.splitlines()[0] if event.result.output else ""
            self.console.print(f"  {status} {event.result.call_id}: {preview[:120]}")
        elif event.type == "confirm_request":
            self._break_line()
            assert event.request is not None
            self.console.print(
                f"[yellow]? 等待确认[/yellow] {event.request.tool} "
                f"{json.dumps(event.request.args, ensure_ascii=False)}"
            )
        elif event.type == "budget_warning":
            self._break_line()
            self.console.print(
                f"[yellow]⚠ 预算 {event.used_pct:.0%}[/yellow]"
            )
        elif event.type == "compact_start":
            self._break_line()
            self.console.print("[dim]压缩中…[/dim]")
        elif event.type == "compact_done":
            self._break_line()
            self.console.print(
                f"[dim]压缩完成 {event.before_tokens} → {event.after_tokens} tokens[/dim]"
            )
        elif event.type == "error":
            self._break_line()
            assert event.error is not None
            self.console.print(f"[red]✗ {event.error.message}[/red]")
        elif event.type == "usage_summary":
            self._break_line()
            assert event.usage is not None
            self.console.print(
                f"[dim]tokens {event.usage.input_tokens} in / "
                f"{event.usage.output_tokens} out[/dim]"
            )
        elif event.type == "done":
            self._break_line()

    def _write_text(self, text: str) -> None:
        """文本增量：不换行续写（流式逐 token）。"""
        self.console.print(text, end="")
        self._line_open = True

    def _break_line(self) -> None:
        """在写结构性行前收掉未结束的流式文本行。"""
        if self._line_open:
            self.console.print()
            self._line_open = False
