"""PlanTaskStore：tasks 表状态机 + 级联取消（T09-1）。

本模块的「任务」指的是 Plan 拆解出的执行节点（tasks 表产品记录），
不是 todo_write 待办，也不是 Worker Pool 竞争领取的运行态（有意偏离不复刻）。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from delta_agent_langgraph_core.session import PlanNode, PlanTaskStore
from delta_agent_langgraph_core.session.db import open_db
from delta_agent_langgraph_core.session.migrations import MigrationRunner
from delta_agent_langgraph_shared import StorageError


async def make_store(tmp_path: Path) -> PlanTaskStore:
    """建临时库 + 迁移 v3 + 返回 tasks store。"""
    conn = await open_db(tmp_path / "agent.db")
    await MigrationRunner(conn).apply_all()
    return PlanTaskStore(conn)


def node(session_id: str = "s1", title: str = "节点", **kwargs: object) -> PlanNode:
    """构造测试节点。"""
    return PlanNode(session_id=session_id, title=title, **kwargs)  # type: ignore[arg-type]


async def test_migration_v3_creates_tasks_table(tmp_path: Path) -> None:
    """v3 迁移建 tasks 表，列结构对齐旧版简化口径。"""
    conn = await open_db(tmp_path / "agent.db")
    version = await MigrationRunner(conn).apply_all()
    assert version >= 3
    cursor = await conn.execute("PRAGMA table_info(tasks)")
    columns = {row[1] for row in await cursor.fetchall()}
    assert {
        "id",
        "session_id",
        "seq",
        "title",
        "detail",
        "depends_on_json",
        "status",
        "result",
        "error",
        "created_at",
        "updated_at",
    } <= columns
    await conn.close()


async def test_create_assigns_seq_and_persists_depends(tmp_path: Path) -> None:
    """create 分配会话内 MAX+1 的 seq；depends_on 以 JSON 持久化。"""
    store = await make_store(tmp_path)
    first = await store.create(node(depends_on=[]))
    second = await store.create(node(title="n-b", depends_on=[first]))
    assert first and second
    rows = await store.list_nodes("s1")
    assert [r.seq for r in rows] == [1, 2]
    assert rows[1].depends_on == [first]
    assert rows[0].status == "queued"
    # QA：显式关闭连接，避免 aiosqlite 线程在事件循环关闭后报错
    await store.conn.close()


async def test_state_machine_happy_path(tmp_path: Path) -> None:
    """queued→running→completed；completed 显式写 result 清 error。"""
    store = await make_store(tmp_path)
    node_id = await store.create(node())
    await store.transition(node_id, "running")
    await store.transition(node_id, "completed", result="产物文本")
    row = await store.get(node_id)
    assert row is not None
    assert row.status == "completed"
    assert row.result == "产物文本"
    assert row.error is None
    # QA：显式关闭连接，避免 aiosqlite 线程在事件循环关闭后报错
    await store.conn.close()


async def test_failed_to_queued_rework_allowed(tmp_path: Path) -> None:
    """failed→queued 允许（检查者返工重排）；queued 保留既有 error。"""
    store = await make_store(tmp_path)
    node_id = await store.create(node())
    await store.transition(node_id, "running")
    await store.transition(node_id, "failed", error="执行失败")
    row = await store.get(node_id)
    assert row is not None and row.error == "执行失败"
    await store.transition(node_id, "queued")
    row = await store.get(node_id)
    assert row is not None
    assert row.status == "queued"
    assert row.error == "执行失败"
    # QA：显式关闭连接，避免 aiosqlite 线程在事件循环关闭后报错
    await store.conn.close()


async def test_illegal_transition_raises(tmp_path: Path) -> None:
    """非法迁移抛 StorageError：completed→queued、canceled→任意、queued→completed。"""
    store = await make_store(tmp_path)
    node_id = await store.create(node())
    with pytest.raises(StorageError):
        await store.transition(node_id, "completed")
    await store.transition(node_id, "canceled")
    with pytest.raises(StorageError):
        await store.transition(node_id, "queued")
    other = await store.create(node(title="n2"))
    await store.transition(other, "running")
    await store.transition(other, "completed")
    with pytest.raises(StorageError):
        await store.transition(other, "queued")
    # QA：显式关闭连接，避免 aiosqlite 线程在事件循环关闭后报错
    await store.conn.close()


async def test_transition_missing_node_raises(tmp_path: Path) -> None:
    """迁移不存在的节点抛 StorageError。"""
    store = await make_store(tmp_path)
    with pytest.raises(StorageError):
        await store.transition("no-such-node", "running")
    # QA：显式关闭连接，避免 aiosqlite 线程在事件循环关闭后报错
    await store.conn.close()


async def test_cancel_blocked_cascades(tmp_path: Path) -> None:
    """前序 failed/canceled 的 queued 节点被级联取消，独立节点不受影响。"""
    store = await make_store(tmp_path)
    a = await store.create(node(title="A"))
    b = await store.create(node(title="B", depends_on=[a]))
    c = await store.create(node(title="C"))
    await store.transition(a, "running")
    await store.transition(a, "failed", error="boom")
    canceled = await store.cancel_blocked("s1")
    assert canceled == 1
    row_b = await store.get(b)
    row_c = await store.get(c)
    assert row_b is not None and row_b.status == "canceled"
    assert row_c is not None and row_c.status == "queued"

    # QA：显式关闭连接，避免 aiosqlite 线程在事件循环关闭后报错
    await store.conn.close()
