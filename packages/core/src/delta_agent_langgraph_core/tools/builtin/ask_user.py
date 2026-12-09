"""ask_user：向用户提出澄清性问题并等待回答（D-3：不复用 confirm_request）。

本模块的「提问」指的是经 ctx.ask_user 通道向用户澄清，不是 confirm_request 事件或 interrupt。

headless 无提问通道时，本工具返回旧版同款 fail 错误（不产出 confirm_request，
不走 interrupt）；交互式提问通道由 CLI 注入 ctx.ask_user。
"""

from __future__ import annotations

from typing import Any

from delta_agent_langgraph_shared import ToolResult

from ..base import AgentTool, ToolContext, fail, ok


class AskUserTool(AgentTool):
    """经 ctx.ask_user 通道提问；无通道时 fail-safe。"""

    name = "ask_user"
    description = "向用户提出澄清性问题并阻塞等待回答。请节制使用。"
    schema = {
        "type": "object",
        "properties": {
            "question": {"type": "string"},
            "options": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["question"],
    }
    danger = "safe"

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        """提问并返回答案；headless fail 错误对齐旧版。"""
        question = str(args.get("question", ""))
        if not question:
            return fail("question is empty")
        if ctx.ask_user is None:
            return fail("ask_user failed: 当前运行环境未接入 ask_user 通道")
        raw_options = args.get("options")
        options = [str(option) for option in raw_options] if isinstance(raw_options, list) else None
        try:
            return ok(await ctx.ask_user(question, options))
        except Exception as exc:  # noqa: BLE001 - 通道异常回喂不中断主循环
            return fail(f"ask_user failed: {exc}")
