"""SearchService 单测（M4/T10-3 验收①：FTS 通道/CJK LIKE 兜底/缺表降级/semantic 占位）。"""

from __future__ import annotations

from pathlib import Path

import pytest

from delta_agent_langgraph_core.session.search import SearchService, _has_cjk
from delta_agent_langgraph_core.session.store import SessionStore
from delta_agent_langgraph_shared import Message


@pytest.fixture
async def store(tmp_path: Path) -> SessionStore:
    s = await SessionStore.create(tmp_path / "agent.db")
    project = await s.create_project("proj", "/tmp/proj")
    session = await s.create_session(project.id)
    for content in ("hello world from delta", "运行 pytest 测试套件", "部署 docker 容器"):
        await s.append_message(session.id, Message(role="user", content=content))
    yield s
    await s.close()


async def test_fts_channel_english(store: SessionStore) -> None:
    """英数查询走 FTS MATCH 通道（≥3 字符 trigram）。"""
    service = SearchService(store.conn)
    hits = await service.search("hello")
    assert [(hit.seq, hit.role) for hit in hits] == [(1, "user")]
    assert hits[0].content == "hello world from delta"


async def test_cjk_goes_like(store: SessionStore) -> None:
    """含 CJK 查询走 LIKE 兜底（trigram 对 2 字中文词不命中）。"""
    assert _has_cjk("测试") is True and _has_cjk("hello") is False
    service = SearchService(store.conn)
    hits = await service.search("测试")
    assert [hit.seq for hit in hits] == [2]


async def test_fts_missing_table_falls_back_like(tmp_path: Path) -> None:
    """FTS 表缺失 → 全量 LIKE（迁移降级环境：先落数据再摘除 FTS 表）。"""
    store = await SessionStore.create(tmp_path / "agent.db")
    try:
        project = await store.create_project("p2", "/tmp/p2")
        session = await store.create_session(project.id)
        await store.append_message(session.id, Message(role="user", content="hello again"))
        await store.conn.execute("DROP TABLE IF EXISTS messages_fts")
        await store.conn.commit()
        service = SearchService(store.conn)
        assert await service._detect_fts() is False
        hits = await service.search("hello")
        assert [hit.seq for hit in hits] == [1]
    finally:
        await store.close()


async def test_like_escape_wildcards(store: SessionStore) -> None:
    """LIKE 查询 %/_ 转义（ESCAPE '\\'）。"""
    service = SearchService(store.conn)
    assert await service.search("%%%") == []
    assert await service.search("___") == []


async def test_deleted_session_filtered(store: SessionStore) -> None:
    """deleted_at 会话过滤（软删会话不出检索结果）。"""
    project = await store.create_project("p3", "/tmp/p3")
    session = await store.create_session(project.id)
    await store.append_message(session.id, Message(role="user", content="hello secret"))
    await store.soft_delete("session", session.id)
    service = SearchService(store.conn)
    assert "hello secret" not in [hit.content for hit in await service.search("hello secret")]


async def test_semantic_placeholder(store: SessionStore) -> None:
    """semantic() 占位：恒 ([], True)（P1-04 拍板：embedding 不可用降级全文）。"""
    service = SearchService(store.conn)
    hits, degraded = await service.semantic("anything")
    assert hits == [] and degraded is True


async def test_empty_query(store: SessionStore) -> None:
    assert await SearchService(store.conn).search("   ") == []
