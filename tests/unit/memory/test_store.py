"""MemoryStore 单测（M4/T10-2 验收①：去重/配额淘汰/评分召回/副作用/层语义）。"""

from __future__ import annotations

from pathlib import Path

import pytest

from delta_agent_langgraph_core.memory import (
    USER_SCOPE,
    Layer1Memory,
    Layer2Memory,
    Layer3Memory,
    MemoryStore,
)
from delta_agent_langgraph_core.session.store import SessionStore


@pytest.fixture
async def store(tmp_path: Path) -> SessionStore:
    s = await SessionStore.create(tmp_path / "agent.db")
    yield s
    await s.close()


@pytest.fixture
def memory(store: SessionStore) -> MemoryStore:
    return MemoryStore(store.conn)


async def test_save_and_dedupe_merge(memory: MemoryStore) -> None:
    """同 scope+layer 归一化内容相同 → UPDATE 合并 keywords（不新增行）。"""
    first = await memory.save(USER_SCOPE, "l1", "用户偏好中文回复", ["中文"])
    again = await memory.save(USER_SCOPE, "l1", "用户偏好中文回复", ["偏好"])
    assert again.id == first.id
    assert again.keywords == ["偏好"]  # 显式 keywords 覆盖
    assert (await memory.save(USER_SCOPE, "l1", "  用户偏好中文回复  ")).id == first.id  # 归一化


async def test_quota_eviction(memory: MemoryStore) -> None:
    """配额 200：超限淘汰 score ASC, updated_at ASC（含本条刚好补位）。"""
    memory.quota = 3
    entries = []
    for index in range(3):
        entries.append(await memory.save("proj1", "l2", f"动态记忆{index}"))
    # 第四条：配额满 → 淘汰最低分/最旧（score 全 0，updated_at ASC → entries[0]）
    fourth = await memory.save("proj1", "l2", "动态记忆3")
    alive = await memory.list_entries(project_id="proj1", layer="l2")
    names = {entry.content for entry in alive}
    assert fourth.content in names
    assert len(alive) == 3
    assert "动态记忆0" not in names


async def test_recall_scoring_and_side_effects(memory: MemoryStore) -> None:
    """评分召回 = 命中词数 + recency + access_count×0.1；副作用落库。"""
    await memory.save("proj1", "l2", "使用 pytest 跑测试", ["pytest", "测试"])
    await memory.save("proj1", "l2", "部署走 docker", ["docker"])
    await memory.save(USER_SCOPE, "l1", "用户名字叫小明", ["小明"])
    hits = await memory.recall("pytest 测试", project_id="proj1", limit=5)
    assert [entry.content for entry in hits] == ["使用 pytest 跑测试"]
    hit = hits[0]
    assert hit.access_count == 1 and hit.last_accessed_at is not None
    assert hit.score > 1.0  # 命中 2 词 + recency > 1
    # 再次召回：access_count 累加
    again = await memory.recall("pytest", project_id="proj1", limit=5)
    assert again[0].access_count == 2
    # 用户级记忆跨项目可见（USER_SCOPE in scopes）
    assert any(entry.layer == "l1" for entry in await memory.recall("小明", project_id="proj1"))


async def test_top_no_query(memory: MemoryStore) -> None:
    """top()：无查询注入口径（recency + access_count 排序，不做词过滤）。"""
    await memory.save("proj1", "l2", "记忆甲")
    await memory.save("proj1", "l2", "记忆乙")
    top = await memory.top(project_id="proj1", limit=1)
    assert len(top) == 1


async def test_layers(memory: MemoryStore) -> None:
    """L1=USER_SCOPE/l1、L2=项目 dynamic、L3=项目 note 层语义。"""
    l1 = Layer1Memory(memory)
    entry = await l1.save_fact("跨项目事实")
    assert entry.project_id == USER_SCOPE and entry.layer == "l1"
    l2 = Layer2Memory(memory, "proj1")
    entry = await l2.write("动态记忆")
    assert entry.project_id == "proj1" and entry.layer == "l2"
    l3 = Layer3Memory(memory, "proj1")
    entry = await l3.save_note("项目约定")
    assert entry.project_id == "proj1" and entry.layer == "l3"


async def test_soft_delete_trash_restore_hard(memory: MemoryStore) -> None:
    """软删进回收站 → restore / hard_remove（host 面板通道）。"""
    entry = await memory.save("proj1", "l2", "待删除")
    assert await memory.remove(entry.id) is True
    trash = await memory.list_trash()
    assert [item.id for item in trash] == [entry.id]
    assert await memory.restore(entry.id) is True
    assert await memory.list_trash() == []
    assert await memory.hard_remove(entry.id) is True
    assert await memory.get(entry.id) is None


async def test_memory_lands_in_shared_db_home_untouched(
    memory: MemoryStore, tmp_path: Path, home: Path
) -> None:
    """隔离红线：memories 落共享业务库（tmp_path/agent.db），隔离 HOME 不产生 .delta/.delta-py。"""
    await memory.save("proj1", "l2", "隔离校验")
    assert (tmp_path / "agent.db").exists()
    assert not (home / ".delta-lg").exists()
    assert not (home / ".delta").exists() and not (home / ".delta-py").exists()
