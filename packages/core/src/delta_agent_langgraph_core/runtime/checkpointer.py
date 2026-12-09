"""检查点存储工厂：M1 内存 / M2 SQLite 分文件。

本模块的「检查点」指的是 LangGraph 图运行态的持久化（AgentState 全通道），
不是业务消息库 agent.db（后者由 session 包负责）。M2 落
``~/.delta-lg/checkpoints.db``（与业务库分文件，§8 红线 9）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from langgraph.checkpoint.base import BaseCheckpointSaver

from delta_agent_langgraph_shared import ConfigDirs

__all__ = ["CheckpointKind", "make_checkpointer"]

CheckpointKind = Literal["memory", "sqlite"]


async def make_checkpointer(
    kind: CheckpointKind = "memory", path: Path | None = None
) -> BaseCheckpointSaver:
    """按类型构建检查点存储（T08 起为 async：sqlite 需打开连接）。

    Args:
        kind: "memory"（InMemorySaver，测试用）或 "sqlite"（AsyncSqliteSaver，
            生产缺省落 ``~/.delta-lg/checkpoints.db``，WAL 模式，与业务库分文件）。
        path: sqlite 路径；缺省经 ConfigDirs 单一来源。

    Notes:
        sqlite 分支持有 aiosqlite 连接（``saver.conn``），调用方负责在服务关闭时
        ``await saver.conn.close()``（AgentService.close 已内置）。
    """
    if kind == "memory":
        from langgraph.checkpoint.memory import InMemorySaver

        return InMemorySaver()
    if kind == "sqlite":
        import aiosqlite
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        target = path or ConfigDirs.checkpoint_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(str(target))
        await conn.execute("PRAGMA journal_mode=WAL")
        await conn.commit()
        return AsyncSqliteSaver(conn)
    raise ValueError(f"未知检查点类型: {kind}")
