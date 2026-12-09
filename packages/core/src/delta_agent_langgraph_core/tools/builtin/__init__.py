"""15 个内置工具注册出口（M1 11 个 + M4/T10-2 记忆/Skills 4 个）。

本模块的「内置」指的是不依赖外部服务即可使用的 15 个工具（read_file …
unload_skill），不含 T08/T11 批次的后台任务工具（P1，本版不实现）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .ask_user import AskUserTool
from .edit_file import EditFileTool
from .glob_search import GlobSearchTool
from .grep_search import GrepSearchTool
from .list_dir import ListDirTool
from .load_skill import LoadSkillTool
from .read_file import ReadFileTool
from .recall_memory import RecallMemoryTool
from .run_command import RunCommandTool
from .run_tests import RunTestsTool
from .save_memory import SaveMemoryTool
from .todo_write import TodoWriteTool
from .unload_skill import UnloadSkillTool
from .web_fetch import WebFetchTool
from .write_file import WriteFileTool

if TYPE_CHECKING:
    from ..registry import ToolRegistry


def register_builtins(registry: ToolRegistry) -> None:
    """按旧版顺序登记 15 个内置工具（11 MVP + 4 记忆/Skills）。"""
    for tool in (
        ReadFileTool(),
        WriteFileTool(),
        EditFileTool(),
        ListDirTool(),
        GlobSearchTool(),
        GrepSearchTool(),
        RunCommandTool(),
        RunTestsTool(),
        WebFetchTool(),
        TodoWriteTool(),
        AskUserTool(),
        SaveMemoryTool(),
        RecallMemoryTool(),
        LoadSkillTool(),
        UnloadSkillTool(),
    ):
        registry.register(tool)


__all__ = [
    "AskUserTool",
    "EditFileTool",
    "GlobSearchTool",
    "GrepSearchTool",
    "ListDirTool",
    "LoadSkillTool",
    "ReadFileTool",
    "RecallMemoryTool",
    "RunCommandTool",
    "RunTestsTool",
    "SaveMemoryTool",
    "TodoWriteTool",
    "UnloadSkillTool",
    "WebFetchTool",
    "WriteFileTool",
    "register_builtins",
]
