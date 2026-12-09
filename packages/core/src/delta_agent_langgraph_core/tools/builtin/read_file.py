"""read_file：读取项目内文本文件（行号 1 起、含端点，默认 400 行，2MB 上限）。

本模块的「读取」指的是沙箱内文本文件按行切片，不是二进制读取或网络抓取。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from delta_agent_langgraph_shared import SandboxError, ToolResult

from ..base import AgentTool, ToolContext, fail, ok
from ..sandbox import SANDBOX
from .common import coerce_int

MAX_FILE_BYTES = 2 * 1024 * 1024
DEFAULT_LIMIT = 400


class ReadFileTool(AgentTool):
    """按行范围读取沙箱内的文本文件。"""

    name = "read_file"
    description = "读取项目中的文本文件，可按行范围读取（行号从 1 开始，含端点）。"
    schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "file path relative to project root"},
            "offset": {"type": "number", "description": "start line (1-based)"},
            "limit": {"type": "number", "description": "max lines to read"},
        },
        "required": ["path"],
    }
    danger = "safe"

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        """读取并返回带行号的文本。"""
        try:
            path = SANDBOX.assert_inside(
                Path(ctx.project_root), Path(str(args.get("path", "")))
            )
            if path.is_dir():
                return fail(f"{args.get('path')} is a directory")
            if path.stat().st_size > MAX_FILE_BYTES:
                return fail("file too large (>2MB)")
            raw = path.read_text(encoding="utf-8", errors="replace")
        except SandboxError as exc:
            return fail(str(exc))
        except OSError as exc:
            return fail(str(exc))
        lines = raw.split("\n")
        offset = max(1, coerce_int(args.get("offset"), 1))
        limit = coerce_int(args.get("limit"), DEFAULT_LIMIT)
        window = lines[offset - 1 : offset - 1 + limit]
        body = "\n".join(f"{offset + index}\t{line}" for index, line in enumerate(window))
        return ok(body or "(empty file)")
