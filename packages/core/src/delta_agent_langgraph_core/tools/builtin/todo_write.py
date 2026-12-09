"""todo_write：维护当前任务的共享待办清单（每次传入完整列表，回写 ctx.todos）。

本模块的「待办」指的是会话级任务清单，不是会话库的 tasks 表（P1）。
"""

from __future__ import annotations

from typing import Any, Literal

from delta_agent_langgraph_shared import ToolResult

from ..base import AgentTool, ToolContext, fail, ok


class TodoWriteTool(AgentTool):
    """全量替换待办清单（失败不污染既有状态）。"""

    name = "todo_write"
    description = "维护当前任务的待办清单。每次传入完整列表；状态：pending/in_progress/done。"
    schema = {
        "type": "object",
        "properties": {
            "todos": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "content": {"type": "string"},
                        "status": {"type": "string", "enum": ["pending", "in_progress", "done"]},
                    },
                    "required": ["content", "status"],
                },
            },
        },
        "required": ["todos"],
    }
    danger = "safe"

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        """校验后整体替换 ctx.todos（T04 tools 节点再同步回 state.todos）。"""
        todos = args.get("todos")
        if not isinstance(todos, list):
            return fail("todos must be an array")
        staged: list[dict[str, str]] = []
        for item in todos:
            if not isinstance(item, dict):
                return fail("todos items must be objects with content/status")
            raw_status = str(item.get("status", ""))
            status: Literal["pending", "in_progress", "done"]
            if raw_status == "done":
                status = "done"
            elif raw_status == "in_progress":
                status = "in_progress"
            else:
                status = "pending"
            staged.append({"content": str(item.get("content", "")), "status": status})
        ctx.todos[:] = staged
        lines = [
            f"- [{'x' if item['status'] == 'done' else ' '}] "
            f"({item['status']}) {item['content']}"
            for item in ctx.todos
        ]
        return ok("\n".join(lines))
