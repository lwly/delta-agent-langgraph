"""SessionStore 扩展单测（M4/T10-3 验收②：消息分页/会话游标分页/trash/hard delete）。"""

from __future__ import annotations

from pathlib import Path

import pytest

from delta_agent_langgraph_core.session.store import SessionStore
from delta_agent_langgraph_shared import Message


@pytest.fixture
async def store(tmp_path: Path) -> SessionStore:
    s = await SessionStore.create(tmp_path / "agent.db")
    project = await s.create_project("proj", "/tmp/proj")
    session = await s.create_session(project.id)
    for index in range(10):
        await s.append_message(session.id, Message(role="user", content=f"消息{index}"))
    # 第二个项目 + 会话（分页/回收站用）
    other = await s.create_project("other", "/tmp/other")
    other_session = await s.create_session(other.id)
    await s.append_message(other_session.id, Message(role="user", content="其他项目消息"))
    yield s
    await s.close()


async def _main_project(store: SessionStore):
    """取名为 proj 的主项目（list_projects 按 created_at DESC，[0] 是后建的 other）。"""
    return next(p for p in await store.list_projects() if p.name == "proj")


async def test_list_message_rows_default_latest_ascending(store: SessionStore) -> None:
    page = await store.list_message_rows("missing-session", limit=5)
    assert page["items"] == []
    project = await _main_project(store)
    sessions = await store.list_sessions(project.id)
    sid = sessions[0].id
    page = await store.list_message_rows(sid, limit=5)
    assert [item["seq"] for item in page["items"]] == [6, 7, 8, 9, 10]
    assert page["has_more"] is True and page["next_before"] == 6


async def test_message_pagination_before(store: SessionStore) -> None:
    project = await _main_project(store)
    sid = (await store.list_sessions(project.id))[0].id
    page = await store.list_message_rows(sid, limit=3, before=5)
    assert [item["seq"] for item in page["items"]] == [2, 3, 4]
    assert page["has_more"] is True and page["next_before"] == 2
    page = await store.list_message_rows(sid, limit=10, before=2)
    assert [item["seq"] for item in page["items"]] == [1]
    assert page["has_more"] is False and page["next_before"] == 1


async def test_message_pagination_after(store: SessionStore) -> None:
    project = await _main_project(store)
    sid = (await store.list_sessions(project.id))[0].id
    page = await store.list_message_rows(sid, limit=3, after=7)
    assert [item["seq"] for item in page["items"]] == [8, 9, 10]
    assert page["has_more"] is False and page["next_before"] == 8


async def test_get_message_by_seq(store: SessionStore) -> None:
    project = await _main_project(store)
    sid = (await store.list_sessions(project.id))[0].id
    row = await store.get_message_by_seq(sid, 7)
    assert row is not None and row.seq == 7 and row.message.content == "消息6"
    assert await store.get_message_by_seq(sid, 99) is None


async def test_list_sessions_page_cursor(store: SessionStore) -> None:
    project = await _main_project(store)
    sid = (await store.list_sessions(project.id))[0].id
    page = await store.list_sessions_page(project.id, limit=1)
    assert page["has_more"] is False  # 单会话项目
    # 构造第二个会话以测游标
    second = await store.create_session(project.id)
    page = await store.list_sessions_page(project.id, limit=1)
    assert page["has_more"] is True
    assert page["next_cursor"] is not None and "|" in str(page["next_cursor"])
    page2 = await store.list_sessions_page(project.id, limit=1, before=page["next_cursor"])
    ids_page1 = [s.id for s in page["sessions"]]
    ids_page2 = [s.id for s in page2["sessions"]]
    # 会话按 updated_at DESC → page1 是最新建的 second，page2 游标回溯到旧 sid
    assert second.id in ids_page1 and sid in ids_page2
    assert not set(ids_page1) & set(ids_page2)


async def test_count_sessions(store: SessionStore) -> None:
    project = await _main_project(store)
    assert await store.count_sessions(project.id) == 1
    await store.soft_delete("session", (await store.list_sessions(project.id))[0].id)
    assert await store.count_sessions(project.id) == 0


async def test_search_sessions_by_title(store: SessionStore) -> None:
    project = await _main_project(store)
    await store.touch_session(
        (await store.list_sessions(project.id))[0].id, title="部署流水线修复"
    )
    rows = await store.search_sessions_by_title("流水线")
    assert len(rows) == 1
    assert await store.search_sessions_by_title("不存在的标题") == []
    assert await store.search_sessions_by_title("%%") == []  # LIKE 通配转义


async def test_trash_restore_hard_delete(store: SessionStore) -> None:
    project = await _main_project(store)
    sid = (await store.list_sessions(project.id))[0].id
    await store.soft_delete("session", sid)
    trash = await store.list_trash()
    assert [(item.kind, item.id) for item in trash] == [("session", sid)]
    assert trash[0].project_id == project.id
    assert await store.restore("session", sid) is True
    assert await store.get_session(sid) is not None
    # 硬删会话：消息级联物理删除
    await store.soft_delete("session", sid)
    assert await store.hard_delete("session", sid) is True
    assert await store.get_session(sid) is None
    rows = await store.list_messages_detailed(sid)
    assert rows == []


async def test_hard_delete_project_cascades(store: SessionStore) -> None:
    project = await _main_project(store)
    sid = (await store.list_sessions(project.id))[0].id
    assert await store.hard_delete("project", project.id) is True
    assert await store.get_project(project.id) is None
    assert await store.get_session(sid) is None
    assert await store.list_messages_detailed(sid) == []


async def test_existing_signatures_unchanged(store: SessionStore) -> None:
    """既有方法签名零改动回归（M1/M2/M3 行为不回退）。"""
    project = await _main_project(store)
    sessions = await store.list_sessions(project.id)
    messages = await store.list_messages(sessions[0].id)
    assert len(messages) == 10
