"""三层记忆统一存储（M4/T10-2，P1-05 口径平移旧版 memory/store.py）。

本模块的「记忆」指的是跨 run 持久化的结构化记忆条目（memories 表），不是
会话内消息历史（那属 ``session/store.py``）也不是提示词层（注入点在
``prompts/layers.py`` 的 L6）。三层语义：L1 用户级长期事实（跨项目，
``project_id`` 固定 ``USER_SCOPE``）、L2 动态记忆（会话工作记忆，写入走
去重→配额→淘汰管线）、L3 项目级记忆。

召回评分 = 关键词命中（content/keywords 含查询词）+ recency 衰减 +
访问次数加权；召回副作用：命中条目 access_count +1、last_accessed_at 刷新、
score 落库（score 同时是 L2 淘汰排序依据）。

M4 在旧版口径上做**超集扩展**（不改既有行为）：``deleted_at`` 软删除（记忆
回收站 / Web reject 通道）与 list/update/export 助手（host DTO 消费）。
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime

import aiosqlite

from delta_agent_langgraph_shared.types import CamelModel

USER_SCOPE = "__user__"
"""L1 用户级记忆的保留 scope 值（memories.project_id 的特殊取值）。"""

DEFAULT_QUOTA = 200
"""单项目单层记忆条数配额（L2 管线淘汰阈值）。"""


class MemoryEntry(CamelModel):
    """memories 表行（M4：新增可选 deleted_at，缺省 None 与旧版行兼容）。"""

    id: str
    project_id: str
    layer: str
    content: str
    keywords: list[str]
    score: float
    access_count: int
    last_accessed_at: str | None
    created_at: str
    updated_at: str
    deleted_at: str | None = None


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _row_to_entry(row: aiosqlite.Row) -> MemoryEntry:
    return MemoryEntry(
        id=row["id"],
        project_id=row["project_id"],
        layer=row["layer"],
        content=row["content"],
        keywords=json.loads(row["keywords_json"]),
        score=row["score"],
        access_count=row["access_count"],
        last_accessed_at=row["last_accessed_at"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        deleted_at=row["deleted_at"] if "deleted_at" in row.keys() else None,
    )


def tokenize(query: str) -> list[str]:
    """查询分词：空白切分；CJK 无空格时整串保留为一个词。"""
    return [t for t in query.split() if t] or ([query.strip()] if query.strip() else [])


def score_entry(entry: MemoryEntry, tokens: list[str], now: datetime) -> float:
    """召回评分：命中词数 + recency 衰减 + 访问加权。"""
    content = entry.content.lower()
    hits = sum(1 for t in tokens if t.lower() in content)
    hits += sum(1 for t in tokens if t.lower() in (k.lower() for k in entry.keywords))
    updated = datetime.fromisoformat(entry.updated_at)
    age_days = max((now - updated).total_seconds() / 86400, 0.0)
    recency = 1.0 / (1.0 + age_days)
    return hits + recency + entry.access_count * 0.1


class MemoryStore:
    """memories 表读写（持有会话库连接；与 SessionStore 共享同一连接）。"""

    def __init__(self, conn: aiosqlite.Connection, quota: int = DEFAULT_QUOTA) -> None:
        self.conn = conn
        self.quota = quota

    async def save(
        self,
        project_id: str,
        layer: str,
        content: str,
        keywords: list[str] | None = None,
    ) -> MemoryEntry:
        """写入记忆。L2 管线：去重（同 scope+layer 归一化内容相同 → 更新）→
        配额（超限淘汰最低分）。"""
        now = _now()
        normalized = content.strip()
        existing = await self._find_duplicate(project_id, layer, normalized)
        if existing is not None:
            merged_keywords = keywords if keywords is not None else existing.keywords
            await self.conn.execute(
                "UPDATE memories SET content = ?, keywords_json = ?, deleted_at = NULL,"
                " updated_at = ? WHERE id = ?",
                (normalized, json.dumps(merged_keywords, ensure_ascii=False), now, existing.id),
            )
            await self.conn.commit()
            row = await self._get_row(existing.id)
            assert row is not None
            return _row_to_entry(row)

        await self._evict_over_quota(project_id, layer)
        entry_id = str(uuid.uuid4())
        keywords_json = json.dumps(keywords or [], ensure_ascii=False)
        await self.conn.execute(
            "INSERT INTO memories (id, project_id, layer, content, keywords_json, score,"
            " access_count, last_accessed_at, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, 0, 0, NULL, ?, ?)",
            (entry_id, project_id, layer, normalized, keywords_json, now, now),
        )
        await self.conn.commit()
        row = await self._get_row(entry_id)
        assert row is not None
        return _row_to_entry(row)

    async def recall(
        self,
        query: str,
        *,
        project_id: str | None = None,
        layers: list[str] | None = None,
        limit: int = 5,
    ) -> list[MemoryEntry]:
        """按评分召回 top-N；scope = 项目级（含 USER_SCOPE 用户事实）或仅用户级。

        副作用：命中条目 access_count +1、last_accessed_at 刷新、score 落库。
        """
        tokens = tokenize(query)
        now = datetime.now(UTC)
        scopes = [project_id, USER_SCOPE] if project_id is not None else [USER_SCOPE]
        placeholders = ",".join("?" for _ in scopes)
        sql = f"SELECT * FROM memories WHERE project_id IN ({placeholders}) AND deleted_at IS NULL"
        params: list[object] = [*scopes]
        if layers:
            sql += " AND layer IN ({})".format(",".join("?" for _ in layers))
            params.extend(layers)
        async with self.conn.execute(sql, params) as cur:
            rows = await cur.fetchall()
        entries = [_row_to_entry(r) for r in rows]
        if tokens:
            entries = [e for e in entries if any(t.lower() in e.content.lower() for t in tokens)]
        scored = sorted(
            ((score_entry(e, tokens, now), e) for e in entries), key=lambda p: p[0], reverse=True
        )
        top = scored[:limit]
        for score, entry in top:
            await self.conn.execute(
                "UPDATE memories SET score = ?, access_count = access_count + 1,"
                " last_accessed_at = ? WHERE id = ?",
                (score, _now(), entry.id),
            )
        if top:
            await self.conn.commit()
        refreshed: list[MemoryEntry] = []
        for _, entry in top:
            row = await self._get_row(entry.id)
            assert row is not None
            refreshed.append(_row_to_entry(row))
        return refreshed

    async def top(self, project_id: str | None = None, limit: int = 5) -> list[MemoryEntry]:
        """无查询词的注入口径：按已存 score（历史召回累计）+ recency 取 top。"""
        scopes = [project_id, USER_SCOPE] if project_id is not None else [USER_SCOPE]
        placeholders = ",".join("?" for _ in scopes)
        async with self.conn.execute(
            f"SELECT * FROM memories WHERE project_id IN ({placeholders}) AND deleted_at IS NULL",
            scopes,
        ) as cur:
            rows = await cur.fetchall()
        entries = [_row_to_entry(r) for r in rows]
        now = datetime.now(UTC)
        scored = sorted(
            ((score_entry(e, [], now), e) for e in entries), key=lambda p: p[0], reverse=True
        )
        return [e for _, e in scored[:limit]]

    # ── M4 host 侧扩展（软删除 / 列表 / 编辑 / 导出；不影响旧版口径）──────────

    async def list_entries(
        self,
        *,
        project_id: str | None = None,
        layer: str | None = None,
        include_deleted: bool = False,
        query: str | None = None,
        limit: int = 500,
    ) -> list[MemoryEntry]:
        """面板列表口径：scope 过滤（project_id=None 仅用户级）+ 层过滤 + 子串过滤。"""
        scopes = [project_id, USER_SCOPE] if project_id is not None else [USER_SCOPE]
        placeholders = ",".join("?" for _ in scopes)
        sql = f"SELECT * FROM memories WHERE project_id IN ({placeholders})"
        params: list[object] = [*scopes]
        if not include_deleted:
            sql += " AND deleted_at IS NULL"
        if layer:
            sql += " AND layer = ?"
            params.append(layer)
        if query:
            sql += " AND content LIKE ? ESCAPE '\\'"
            escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            params.append(f"%{escaped}%")
        sql += " ORDER BY updated_at DESC LIMIT ?"
        params.append(limit)
        async with self.conn.execute(sql, params) as cur:
            rows = await cur.fetchall()
        return [_row_to_entry(r) for r in rows]

    async def list_trash(self) -> list[MemoryEntry]:
        """记忆回收站（软删除条目，按删除时间倒序）。"""
        async with self.conn.execute(
            "SELECT * FROM memories WHERE deleted_at IS NOT NULL ORDER BY deleted_at DESC"
        ) as cur:
            rows = await cur.fetchall()
        return [_row_to_entry(r) for r in rows]

    async def get(self, entry_id: str) -> MemoryEntry | None:
        """按 id 取条目（含已软删）。"""
        row = await self._get_row(entry_id)
        return _row_to_entry(row) if row is not None else None

    async def update(
        self,
        entry_id: str,
        *,
        content: str | None = None,
        keywords: list[str] | None = None,
    ) -> MemoryEntry | None:
        """编辑条目（content / keywords 可选更新）。"""
        existing = await self.get(entry_id)
        if existing is None:
            return None
        sets = ["updated_at = ?"]
        params: list[object] = [_now()]
        if content is not None and content.strip():
            sets.append("content = ?")
            params.append(content.strip())
        if keywords is not None:
            sets.append("keywords_json = ?")
            params.append(json.dumps(keywords, ensure_ascii=False))
        params.append(entry_id)
        await self.conn.execute(
            f"UPDATE memories SET {', '.join(sets)} WHERE id = ?", tuple(params)
        )
        await self.conn.commit()
        row = await self._get_row(entry_id)
        assert row is not None
        return _row_to_entry(row)

    async def remove(self, entry_id: str) -> bool:
        """软删除（进记忆回收站；Web reject 同口径）。"""
        existing = await self.get(entry_id)
        if existing is None or existing.deleted_at is not None:
            return False
        await self.conn.execute(
            "UPDATE memories SET deleted_at = ? WHERE id = ?", (_now(), entry_id)
        )
        await self.conn.commit()
        return True

    async def restore(self, entry_id: str) -> bool:
        """从回收站恢复。"""
        existing = await self.get(entry_id)
        if existing is None or existing.deleted_at is None:
            return False
        await self.conn.execute(
            "UPDATE memories SET deleted_at = NULL WHERE id = ?", (entry_id,)
        )
        await self.conn.commit()
        return True

    async def hard_remove(self, entry_id: str) -> bool:
        """物理删除（回收站彻底清除，?hard=true 通道）。"""
        cursor = await self.conn.execute("DELETE FROM memories WHERE id = ?", (entry_id,))
        await self.conn.commit()
        return (cursor.rowcount or 0) > 0

    async def usage(self, project_id: str | None = None) -> dict[str, int]:
        """记忆占用统计（count + 粗估 tokens：CJK ≈1 token/字，英文 ≈3 chars/token）。"""
        entries = await self.list_entries(project_id=project_id, limit=100000)
        tokens = 0
        for entry in entries:
            cjk = sum(1 for ch in entry.content if "\u4e00" <= ch <= "\u9fff")
            tokens += cjk + (len(entry.content) - cjk + 2) // 3
        return {"count": len(entries), "tokens": tokens}

    async def export(self, project_id: str | None = None) -> list[dict[str, object]]:
        """导出 JSON（含软删条目，面板备份用）。"""
        entries = await self.list_entries(
            project_id=project_id, include_deleted=True, limit=100000
        )
        return [entry.model_dump(by_alias=True) for entry in entries]

    async def _get_row(self, entry_id: str) -> aiosqlite.Row | None:
        async with self.conn.execute("SELECT * FROM memories WHERE id = ?", (entry_id,)) as cur:
            return await cur.fetchone()

    async def _find_duplicate(
        self, project_id: str, layer: str, normalized: str
    ) -> MemoryEntry | None:
        async with self.conn.execute(
            "SELECT * FROM memories WHERE project_id = ? AND layer = ? AND deleted_at IS NULL",
            (project_id, layer),
        ) as cur:
            rows = await cur.fetchall()
        for row in rows:
            if row["content"].strip() == normalized:
                return _row_to_entry(row)
        return None

    async def _evict_over_quota(self, project_id: str, layer: str) -> None:
        async with self.conn.execute(
            "SELECT COUNT(*) AS c FROM memories WHERE project_id = ? AND layer = ?"
            " AND deleted_at IS NULL",
            (project_id, layer),
        ) as cur:
            row = await cur.fetchone()
        count = row["c"] if row is not None else 0
        if count < self.quota:
            return
        async with self.conn.execute(
            "SELECT id, score, updated_at FROM memories WHERE project_id = ? AND layer = ?"
            " AND deleted_at IS NULL ORDER BY score ASC, updated_at ASC LIMIT ?",
            (project_id, layer, count - self.quota + 1),
        ) as cur:
            stale = await cur.fetchall()
        for r in stale:
            await self.conn.execute("DELETE FROM memories WHERE id = ?", (r["id"],))


__all__ = [
    "DEFAULT_QUOTA",
    "USER_SCOPE",
    "MemoryEntry",
    "MemoryStore",
    "score_entry",
    "tokenize",
]
