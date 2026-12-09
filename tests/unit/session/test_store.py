"""会话库迁移与存储：WAL / user_version / 软删除 / seq 单调 / usage 求和。"""

from __future__ import annotations

from pathlib import Path

from delta_agent_langgraph_core.session import SessionStore
from delta_agent_langgraph_shared import ConfigDirs, Message, UsageSummary


async def test_open_db_creates_delta_lg_only(tmp_path: Path) -> None:
    """隔离 HOME 下只产生 .delta-lg/agent.db，负向断言不创建 .delta/.delta-py。"""
    db = ConfigDirs.db_path()
    store = await SessionStore.create(db)
    await store.close()
    assert db.exists()
    assert db.name == "agent.db"
    home = db.parent.parent
    children = {entry.name for entry in home.iterdir()}
    assert children == {".delta-lg"}
    assert ".delta" not in children and ".delta-py" not in children


async def test_migration_user_version_and_wal(tmp_path: Path) -> None:
    """PRAGMA user_version 推进 + WAL 生效 + 幂等重放。"""
    store = await SessionStore.create(tmp_path / "agent.db")
    try:
        version = await store.migrations.current_version()
        # v1 基线五表 + v2 tool_results + v3 tasks + v4 memories + v5 messages_fts（M4）
        assert version == 5
        async with store.conn.execute("PRAGMA journal_mode") as cursor:
            mode_row = await cursor.fetchone()
        assert str(mode_row[0]).lower() == "wal"
        # 幂等：再次 create 不改写
        again = await SessionStore.create(tmp_path / "agent.db")
        assert await again.migrations.current_version() == 5
        await again.close()
    finally:
        await store.close()


async def test_project_and_session_crud(tmp_path: Path) -> None:
    """项目按根目录复用/复活；会话创建与列举。"""
    store = await SessionStore.create(tmp_path / "agent.db")
    try:
        project = await store.create_project("demo", "/tmp/demo")
        found = await store.find_project_by_root("/tmp/demo")
        assert found is not None and found.id == project.id
        await store.soft_delete("project", project.id)
        assert await store.find_project_by_root("/tmp/demo") is None
        revived = await store.revive_project_by_root("/tmp/demo")
        assert revived is not None and revived.id == project.id

        session = await store.create_session(project.id, title="t1")
        assert session.id.startswith("sess_")
        rows = await store.list_sessions(project.id)
        assert [row.id for row in rows] == [session.id]
    finally:
        await store.close()


async def test_messages_seq_monotonic_and_pairing(tmp_path: Path) -> None:
    """消息 seq 单调；assistant(tool_calls) → tool 配对（service 层 flush 保证）。"""
    store = await SessionStore.create(tmp_path / "agent.db")
    try:
        project = await store.create_project("demo", "/tmp/demo2")
        session = await store.create_session(project.id)
        await store.append_message(session.id, Message(role="user", content="q"))
        await store.append_message(
            session.id,
            Message(
                role="assistant",
                content="",
                tool_calls=[
                    __import__(
                        "delta_agent_langgraph_shared", fromlist=["ToolCall"]
                    ).ToolCall(id="c1", name="read_file", arguments='{"path":"n"}')
                ],
            ),
        )
        await store.append_message(
            session.id, Message(role="tool", content="out", tool_call_id="c1")
        )
        messages = await store.list_messages(session.id)
        assert [m.role for m in messages] == ["user", "assistant", "tool"]
        assert messages[2].tool_call_id == "c1"
    finally:
        await store.close()


async def test_usage_sum_and_compaction(tmp_path: Path) -> None:
    """usage 求和（预算重建口径）与压缩记录。"""
    store = await SessionStore.create(tmp_path / "agent.db")
    try:
        project = await store.create_project("demo", "/tmp/demo3")
        session = await store.create_session(project.id)
        await store.append_usage(
            session.id, 1, UsageSummary(input_tokens=100, output_tokens=20, cost=0.0)
        )
        await store.append_usage(
            session.id, 2, UsageSummary(input_tokens=50, output_tokens=10, cost=0.0)
        )
        summary = await store.sum_usage(session.id)
        assert summary.input_tokens == 150
        assert summary.output_tokens == 30

        await store.record_compaction(session.id, 1000, 400, "【历史压缩摘要】x")
        records = await store.list_compactions(session.id)
        assert len(records) == 1
        assert records[0]["before_tokens"] == 1000
        assert "【历史压缩摘要】" in str(records[0]["summary"])
    finally:
        await store.close()
