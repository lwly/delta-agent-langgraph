"""T08：AsyncSqliteSaver 检查点持久化（分文件 / WAL / 跨实例回放）。"""

from __future__ import annotations

from pathlib import Path

import aiosqlite
import pytest

from delta_agent_langgraph_core.runtime import make_checkpointer
from delta_agent_langgraph_core.session import SessionResultStore, SessionStore


async def test_sqlite_checkpointer_wal_and_file(tmp_path: Path) -> None:
    """sqlite 检查点：文件落盘 + WAL 模式 + 与业务库分文件。"""
    ckpt_path = tmp_path / "checkpoints.db"
    saver = await make_checkpointer("sqlite", path=ckpt_path)
    try:
        assert ckpt_path.exists()
        async with aiosqlite.connect(str(ckpt_path)) as conn:
            async with conn.execute("PRAGMA journal_mode") as cursor:
                row = await cursor.fetchone()
        assert str(row[0]).lower() == "wal"
    finally:
        await saver.conn.close()  # type: ignore[attr-defined]


async def test_sqlite_default_path_is_user_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """缺省路径为 ~/.delta-lg/checkpoints.db（与 agent.db 分文件，§8 红线 9）。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    saver = await make_checkpointer("sqlite")
    try:
        from delta_agent_langgraph_shared import ConfigDirs

        assert ConfigDirs.checkpoint_path().exists()
        assert ConfigDirs.checkpoint_path() != ConfigDirs.db_path()
    finally:
        await saver.conn.close()  # type: ignore[attr-defined]


async def test_unknown_kind_raises(tmp_path: Path) -> None:
    """未知检查点类型 → ValueError。"""
    with pytest.raises(ValueError, match="未知检查点类型"):
        await make_checkpointer("redis")  # type: ignore[arg-type]


async def test_session_result_store_roundtrip(tmp_path: Path) -> None:
    """SessionResultStore：put 落库 → 同实例 get；新实例（新 store）跨实例回放。"""
    store1 = await SessionStore.create(tmp_path / "agent.db")
    rs1 = SessionResultStore(store1)
    stored = {"callId": "c1", "ok": True, "output": "persisted", "error": None}
    await rs1.put_result("c1", stored)
    assert await rs1.get_result("c1") == stored
    await store1.close()

    store2 = await SessionStore.create(tmp_path / "agent.db")
    rs2 = SessionResultStore(store2)
    try:
        assert await rs2.get_result("c1") == stored  # 跨实例（≈跨进程）回放
        assert await rs2.get_result("missing") is None
    finally:
        await store2.close()
