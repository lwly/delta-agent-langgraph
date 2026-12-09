"""grep_search：正则搜索文件内容（忽略目录/二进制、500KB 跳过、200 条上限）。

本模块的「搜索」指的是项目内纯 Python 逐行正则匹配；旧版优先调用系统 ripgrep
属性能优化，输出格式与这里一致，M1–M2 不依赖外部二进制（有意简化，不改语义）。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from delta_agent_langgraph_shared import SandboxError, ToolResult

from ..base import AgentTool, ToolContext, fail, ok
from ..sandbox import SANDBOX
from .common import IGNORED_DIRS, glob_to_regex

MAX_RESULTS = 200
MAX_LINE_CHARS = 300
MAX_FILE_BYTES = 512 * 1024
TEXT_EXT_SKIP: frozenset[str] = frozenset(
    {
        ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".pdf", ".zip",
        ".gz", ".tar", ".mp4", ".mp3", ".woff", ".woff2", ".ttf", ".eot",
    }
)


class GrepSearchTool(AgentTool):
    """正则搜索沙箱内文本文件。"""

    name = "grep_search"
    description = "用正则表达式搜索文件内容，返回 \"路径:行号: 文本\" 形式的匹配。"
    schema = {
        "type": "object",
        "properties": {
            "pattern": {"type": "string"},
            "path": {"type": "string", "description": 'root for the search (default ".")'},
            "glob": {"type": "string", "description": 'optional filename glob filter, e.g. "*.ts"'},
        },
        "required": ["pattern"],
    }
    danger = "safe"

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        """返回 ``路径:行号: 文本`` 匹配列表。"""
        try:
            regex = re.compile(str(args.get("pattern", "")))
        except re.error as exc:
            return fail(f"invalid regex: {exc}")
        try:
            base = SANDBOX.assert_inside(
                Path(ctx.project_root), Path(str(args.get("path", ".")))
            )
        except SandboxError as exc:
            return fail(str(exc))
        glob_filter = str(args.get("glob", "")) or None
        file_re = glob_to_regex(glob_filter) if glob_filter else None
        out: list[str] = []

        def walk(directory: Path, rel: str) -> None:
            if len(out) >= MAX_RESULTS:
                return
            try:
                entries = sorted(directory.iterdir(), key=lambda e: e.name)
            except OSError:
                return
            for entry in entries:
                if len(out) >= MAX_RESULTS:
                    return
                if entry.is_dir() and not entry.is_symlink():
                    if entry.name not in IGNORED_DIRS:
                        walk(entry, f"{rel}/{entry.name}" if rel else entry.name)
                    continue
                if file_re and not file_re.match(entry.name):
                    continue
                if entry.suffix in TEXT_EXT_SKIP:
                    continue
                try:
                    if entry.stat().st_size > MAX_FILE_BYTES:
                        continue
                    content = entry.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                rel_path = f"{rel}/{entry.name}" if rel else entry.name
                for index, line in enumerate(content.split("\n")):
                    if regex.search(line):
                        out.append(f"{rel_path}:{index + 1}: {line[:MAX_LINE_CHARS]}")
                        if len(out) >= MAX_RESULTS:
                            break

        walk(base, "")
        return ok("\n".join(out) or "(no matches)")
