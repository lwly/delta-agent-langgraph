"""edit_file：精确单点字符串替换（old_string 必须唯一匹配，danger: confirm）。

本模块的「编辑」指的是单次唯一匹配的文本替换，不是差异补丁或整文件重写。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from delta_agent_langgraph_shared import SandboxError, ToolResult

from ..base import AgentTool, ToolContext, fail, ok
from ..sandbox import SANDBOX


class EditFileTool(AgentTool):
    """对沙箱内文件做唯一匹配替换。"""

    name = "edit_file"
    description = "替换文件中的一处精确字符串。old_string 必须在文件中唯一匹配。"
    schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "old_string": {"type": "string"},
            "new_string": {"type": "string"},
        },
        "required": ["path", "old_string", "new_string"],
    }
    danger = "confirm"

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        """替换唯一匹配并返回旧版同款摘要。"""
        relative = str(args.get("path", ""))
        try:
            path = SANDBOX.assert_inside(Path(ctx.project_root), Path(relative))
            raw = path.read_text(encoding="utf-8", errors="replace")
        except SandboxError as exc:
            return fail(str(exc))
        except OSError as exc:
            return fail(str(exc))
        old = str(args.get("old_string", ""))
        new = str(args.get("new_string", ""))
        count = raw.count(old)
        if count == 0:
            return fail("old_string not found in file")
        if count > 1:
            return fail(f"old_string matches {count} times; provide a longer unique string")
        try:
            path.write_text(raw.replace(old, new, 1), encoding="utf-8")
        except OSError as exc:
            return fail(str(exc))
        return ok(f"edited {relative}")
