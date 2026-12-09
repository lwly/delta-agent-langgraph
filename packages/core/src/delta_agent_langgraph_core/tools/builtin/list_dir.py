"""list_dir：目录树列举（默认 2 层、最深 6 层、600 行上限）。

本模块的「列举」指的是沙箱内目录树展示，不是递归内容检索。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from delta_agent_langgraph_shared import SandboxError, ToolResult

from ..base import AgentTool, ToolContext, fail, ok
from ..sandbox import SANDBOX
from .common import IGNORED_DIRS, coerce_int

MAX_LINES = 600


class ListDirTool(AgentTool):
    """按深度列举目录树。"""

    name = "list_dir"
    description = "列出目录树，最多到指定深度（默认 2 层）。"
    schema = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": 'directory relative to project root (default ".")',
            },
            "depth": {"type": "number"},
        },
    }
    danger = "safe"

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        """返回缩进目录树文本。"""
        try:
            root = SANDBOX.assert_inside(
                Path(ctx.project_root), Path(str(args.get("path", ".")))
            )
        except SandboxError as exc:
            return fail(str(exc))
        depth = min(6, max(1, coerce_int(args.get("depth"), 2)))
        lines: list[str] = []

        def walk(directory: Path, prefix: str, level: int) -> None:
            if level > depth or len(lines) >= MAX_LINES:
                return
            try:
                entries = sorted(directory.iterdir(), key=lambda e: (not e.is_dir(), e.name))
            except OSError as exc:
                lines.append(f"{prefix}(error: {exc})")
                return
            for entry in entries:
                if len(lines) >= MAX_LINES:
                    return
                if entry.is_dir() and not entry.is_symlink():
                    lines.append(f"{prefix}{entry.name}/")
                    if entry.name not in IGNORED_DIRS:
                        walk(entry, prefix + "  ", level + 1)
                else:
                    lines.append(f"{prefix}{entry.name}")

        walk(root, "", 1)
        return ok("\n".join(lines) or "(empty directory)")
