"""unload_skill：卸载已加载 Skill（M4/T10-2，P1-06）。"""

from __future__ import annotations

from typing import Any

from delta_agent_langgraph_shared import ToolResult

from ..base import AgentTool, ToolContext, fail, ok


class UnloadSkillTool(AgentTool):
    """卸载一个已加载的 Skill（danger=safe）。"""

    name = "unload_skill"
    description = "卸载一个已加载的 Skill，释放其占用的上下文。"
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "已加载的 Skill 名称"}
        },
        "required": ["name"],
    }
    danger = "safe"

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        """卸载 Skill；未接入（ctx.skills=None）fail 文案逐字对齐旧版。"""
        if ctx.skills is None:
            return fail("Skills 未接入当前会话")
        name = str(args.get("name", "")).strip()
        if not name:
            return fail("name 不能为空")
        try:
            ctx.skills.unload(name)
        except Exception as exc:  # noqa: BLE001 — DeltaError 归一为失败 Observation
            return fail(str(getattr(exc, "message", exc)))
        return ok(f"已卸载 Skill: {name}")


__all__ = ["UnloadSkillTool"]
