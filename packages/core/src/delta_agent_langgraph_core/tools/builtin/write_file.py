"""write_file：在项目内创建或覆盖文件（danger: confirm）。

本模块的「写入」指的是沙箱内文件覆盖，不是配置目录 ~/.delta-lg 的写入。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from delta_agent_langgraph_shared import SandboxError, ToolResult

from ..base import AgentTool, ToolContext, fail, ok
from ..sandbox import SANDBOX


class WriteFileTool(AgentTool):
    """写入沙箱内文件；实际副作用只在 tools 节点执行。"""

    name = "write_file"
    description = "在项目内创建或覆盖文件，写入给定内容。"
    schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "content": {"type": "string"},
        },
        "required": ["path", "content"],
    }
    danger = "confirm"

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        """写文件并返回旧版同款摘要。"""
        relative = str(args.get("path", ""))
        try:
            path = SANDBOX.assert_inside(Path(ctx.project_root), Path(relative))
            path.parent.mkdir(parents=True, exist_ok=True)
            content = str(args.get("content", ""))
            path.write_text(content, encoding="utf-8")
        except SandboxError as exc:
            return fail(str(exc))
        except OSError as exc:
            return fail(str(exc))
        return ok(f"wrote {relative} ({len(content)} chars)")
