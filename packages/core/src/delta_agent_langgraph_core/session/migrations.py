"""MigrationRunner：PRAGMA user_version 版本化迁移。

本模块的「迁移」指的是会话库 schema 的单调版本推进（每迁移一个编号 + 独立事务），
不是数据内容迁移。M1 v1 基线仅含五表（projects/sessions/messages/compactions/
usage）；后续任务按编号递增追加，不改写历史迁移。SQL 全部幂等（CREATE TABLE
IF NOT EXISTS），「空库」与「历史库」都能安全收敛。
"""

from __future__ import annotations

import aiosqlite

from delta_agent_langgraph_shared import StorageError

__all__ = [
    "MIGRATION_V1_BASELINE",
    "MIGRATION_FALLBACKS",
    "MigrationRunner",
]

MIGRATION_V1_BASELINE = """
CREATE TABLE IF NOT EXISTS projects (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  root_path TEXT NOT NULL UNIQUE,
  created_at TEXT NOT NULL,
  settings_json TEXT NOT NULL DEFAULT '{}',
  deleted_at TEXT DEFAULT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
  id TEXT PRIMARY KEY,
  project_id TEXT NOT NULL REFERENCES projects(id),
  title TEXT NOT NULL DEFAULT 'New session',
  mode TEXT NOT NULL DEFAULT 'react',
  model TEXT NOT NULL DEFAULT '',
  status TEXT NOT NULL DEFAULT 'active',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  deleted_at TEXT DEFAULT NULL
);
CREATE TABLE IF NOT EXISTS messages (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id TEXT NOT NULL REFERENCES sessions(id),
  seq INTEGER NOT NULL,
  role TEXT NOT NULL,
  content_json TEXT NOT NULL,
  tokens INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS compactions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id TEXT NOT NULL REFERENCES sessions(id),
  before_tokens INTEGER NOT NULL,
  after_tokens INTEGER NOT NULL,
  summary_json TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS usage (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id TEXT NOT NULL,
  turn INTEGER NOT NULL,
  input_tokens INTEGER NOT NULL,
  output_tokens INTEGER NOT NULL,
  cost_usd REAL NOT NULL DEFAULT 0,
  model TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sessions_project ON sessions(project_id);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, seq);
CREATE UNIQUE INDEX IF NOT EXISTS uq_messages_session_seq ON messages(session_id, seq);
CREATE INDEX IF NOT EXISTS idx_usage_session ON usage(session_id);
"""

#: T08 v2：D-1 工具结果持久化（跨进程回放依据；call_id 主键幂等）。
MIGRATION_V2_TOOL_RESULTS = """
CREATE TABLE IF NOT EXISTS tool_results (
  call_id TEXT PRIMARY KEY,
  session_id TEXT NOT NULL DEFAULT '',
  ok INTEGER NOT NULL DEFAULT 1,
  output TEXT NOT NULL DEFAULT '',
  error TEXT DEFAULT NULL,
  created_at TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_tool_results_session ON tool_results(session_id);
"""

#: T09 v3：Plan/Multi-Agent 计划节点产品记录表（列结构对齐旧版简化口径）。
MIGRATION_V3_TASKS = """
CREATE TABLE IF NOT EXISTS tasks (
  id TEXT PRIMARY KEY,
  session_id TEXT NOT NULL,
  seq INTEGER NOT NULL,
  title TEXT NOT NULL DEFAULT '',
  detail TEXT NOT NULL DEFAULT '',
  depends_on_json TEXT NOT NULL DEFAULT '[]',
  status TEXT NOT NULL DEFAULT 'queued',
  result TEXT DEFAULT NULL,
  error TEXT DEFAULT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tasks_session ON tasks(session_id, seq);
"""

#: M4/T10-2 v4：memories 表（列结构对齐旧版口径，含 deleted_at 软删除）。
MIGRATION_V4_MEMORIES = """
CREATE TABLE IF NOT EXISTS memories (
  id TEXT PRIMARY KEY,
  project_id TEXT NOT NULL,
  layer TEXT NOT NULL DEFAULT 'l2',
  content TEXT NOT NULL,
  keywords_json TEXT NOT NULL DEFAULT '[]',
  score REAL NOT NULL DEFAULT 0,
  access_count INTEGER NOT NULL DEFAULT 0,
  last_accessed_at TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  deleted_at TEXT DEFAULT NULL
);
CREATE INDEX IF NOT EXISTS idx_memories_project ON memories(project_id, layer);
"""

#: M4/T10-3 v5：messages 全文检索（P1-07）。FTS5 trigram tokenizer（SQLite ≥3.34）；
# content_json 存的是 Message JSON，索引列取 json_extract 的纯文本 content。
# 不支持 FTS5 的环境降级为空迁移（检索走 LIKE 兜底，见 session/search.py）。
MIGRATION_V5_MESSAGES_FTS = """
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
  content,
  content='messages',
  content_rowid='id',
  tokenize='trigram'
);
CREATE TRIGGER IF NOT EXISTS messages_fts_insert AFTER INSERT ON messages BEGIN
  INSERT INTO messages_fts(rowid, content)
  VALUES (new.id, json_extract(new.content_json, '$.content'));
END;
CREATE TRIGGER IF NOT EXISTS messages_fts_delete AFTER DELETE ON messages BEGIN
  INSERT INTO messages_fts(messages_fts, rowid, content)
  VALUES ('delete', old.id, json_extract(old.content_json, '$.content'));
END;
"""

#: v5 FTS5 不可用时的降级迁移（保持 user_version 推进，检索全量走 LIKE）。
MIGRATION_V5_NO_FTS = """
SELECT 0;
"""

#: 版本 → FTS 不可用时的降级 SQL（仅 v5 需要）。
MIGRATION_FALLBACKS: dict[int, str] = {5: MIGRATION_V5_NO_FTS}

#: 全部迁移（编号即列表序号）；后续任务在列表尾部追加，禁止改写历史。
MIGRATIONS: list[tuple[int, str]] = [
    (1, MIGRATION_V1_BASELINE),
    (2, MIGRATION_V2_TOOL_RESULTS),
    (3, MIGRATION_V3_TASKS),
    (4, MIGRATION_V4_MEMORIES),
    (5, MIGRATION_V5_MESSAGES_FTS),
]


class MigrationRunner:
    """按 PRAGMA user_version 单调推进 schema。"""

    def __init__(self, conn: aiosqlite.Connection) -> None:
        self._conn = conn

    async def current_version(self) -> int:
        """读当前 user_version（空库为 0）。"""
        async with self._conn.execute("PRAGMA user_version") as cursor:
            row = await cursor.fetchone()
        return int(row[0]) if row is not None else 0

    async def apply_all(self) -> int:
        """把 schema 推进到最新版本；返回最终版本号。"""
        latest = MIGRATIONS[-1][0] if MIGRATIONS else 0
        current = await self.current_version()
        for version, sql in MIGRATIONS:
            if version <= current:
                continue
            try:
                await self._conn.execute("BEGIN")
                await self._conn.executescript(sql)
                await self._conn.execute(f"PRAGMA user_version = {version}")
            except aiosqlite.Error as exc:
                await self._conn.rollback()
                fallback = MIGRATION_FALLBACKS.get(version)
                if fallback is None:
                    raise StorageError(f"迁移 v{version} 失败: {exc}") from exc
                # FTS5 编译期能力缺失：降级为空迁移并继续推进版本号（检索走 LIKE 兜底）。
                try:
                    await self._conn.execute("BEGIN")
                    await self._conn.executescript(fallback)
                    await self._conn.execute(f"PRAGMA user_version = {version}")
                except aiosqlite.Error as fallback_exc:
                    await self._conn.rollback()
                    raise StorageError(
                        f"迁移 v{version} 降级失败: {fallback_exc}"
                    ) from fallback_exc
            else:
                await self._conn.commit()
                continue
            await self._conn.commit()
        return latest
