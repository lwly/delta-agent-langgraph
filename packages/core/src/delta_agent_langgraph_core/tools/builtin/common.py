"""内置工具共享常量与助手。

本模块的「共享」指的是目录遍历忽略表与最小 glob 翻译/参数宽容转换，
不是跨包协议层（后者在 delta_agent_langgraph_shared）。
"""

from __future__ import annotations

import re
from typing import Any

IGNORED_DIRS: frozenset[str] = frozenset(
    {
        "node_modules", ".git", "dist", "build", "coverage", ".turbo",
        "__pycache__", ".venv", "venv", ".next", ".cache",
    }
)


def glob_to_regex(pattern: str) -> re.Pattern[str]:
    """最小 glob 翻译：** 任意层级、* 单段、? 单字符。"""
    parts: list[str] = []
    i = 0
    while i < len(pattern):
        char = pattern[i]
        if char == "*":
            if i + 1 < len(pattern) and pattern[i + 1] == "*":
                parts.append(".*")
                i += 1
                if i + 1 < len(pattern) and pattern[i + 1] == "/":
                    i += 1
            else:
                parts.append("[^/]*")
        elif char == "?":
            parts.append("[^/]")
        else:
            parts.append(re.escape(char))
        i += 1
    return re.compile("^" + "".join(parts) + "$")


def coerce_int(value: Any, default: int) -> int:
    """数值参数宽容转换：非数字一律取默认值。"""
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def coerce_bool(value: Any) -> bool:
    """布尔参数宽容转换：True/true/1/yes/on 视为真。"""
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes", "on")
    return bool(value)
