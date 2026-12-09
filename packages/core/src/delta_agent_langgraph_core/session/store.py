"""SessionStore：五表 CRUD（projects/sessions/messages/compactions/usage）。

本模块的「存储」指的是业务库的行级读写（软删除 deleted_at、seq 单调、消息永不
物理删除），不是图运行态（后者属检查点，M2 checkpoints.db）。

DB 序列约束：assistant(tool_calls) 行必须先于其 tool 行写入（service 层保证），
resume 重放才符合 Provider 配对约束。
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import aiosqlite
from pydantic import BaseModel

from delta_agent_langgraph_shared import Message, StorageError, UsageSummary

from .db import fetch_all, fetch_one, open_db
from .migrations import MigrationRunner

__all__ = [
    "MessageRow",
    "ProjectRow",
    "SessionResultStore",
    "SessionRow",
    "SessionStore",
    "TrashKind",
    "TrashItem",
]

TrashKind = Literal["project", "session"]


def _now() -> str:
    """ISO-8601 UTC 时间戳。"""
    return datetime.now(UTC).isoformat()


class ProjectRow(BaseModel):
    """projects 表行。"""

    id: str
    name: str
    root_path: str
    created_at: str
    settings_json: str = "{}"
    deleted_at: str | None = None


class SessionRow(BaseModel):
    """sessions 表行。"""

    id: str
    project_id: str
    title: str = "New session"
    mode: str = "react"
    model: str = ""
    status: str = "active"
    created_at: str
    updated_at: str
    deleted_at: str | None = None


class MessageRow(BaseModel):
    """messages 表行投影（M4：seq + 落库时间戳 + 原始消息，回放/分页共用）。"""

    seq: int
    message: Message
    created_at: str


class TrashItem(BaseModel):
    """回收站条目（M4 host /api/trash 消费；kind = project | session）。"""

    kind: str
    id: str
    name: str
    deleted_at: str
    project_id: str | None = None


def _row_to_project(row: aiosqlite.Row) -> ProjectRow:
    """Row → ProjectRow。"""
    return ProjectRow(
        id=row["id"],
        name=row["name"],
        root_path=row["root_path"],
        created_at=row["created_at"],
        settings_json=row["settings_json"],
        deleted_at=row["deleted_at"],
    )


def _row_to_session(row: aiosqlite.Row) -> SessionRow:
    """Row → SessionRow。"""
    return SessionRow(
        id=row["id"],
        project_id=row["project_id"],
        title=row["title"],
        mode=row["mode"],
        model=row["model"],
        status=row["status"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        deleted_at=row["deleted_at"],
    )


class SessionStore:
    """业务库门面（会话级实例，持有连接与迁移器）。"""

    def __init__(self, conn: aiosqlite.Connection, file: Path) -> None:
        self.conn = conn
        self.file = file
        self.migrations = MigrationRunner(conn)

    @classmethod
    async def create(cls, db_path: Path) -> SessionStore:
        """打开库并推进迁移到最新版本。"""
        conn = await open_db(db_path)
        store = cls(conn, db_path)
        await store.migrations.apply_all()
        return store

    async def close(self) -> None:
        """关闭连接。"""
        await self.conn.close()

    # ── projects ─────────────────────────────────────────────────────────────

    async def find_project_by_root(self, root_path: str) -> ProjectRow | None:
        """按根目录查未删除项目。"""
        row = await fetch_one(
            self.conn,
            "SELECT * FROM projects WHERE root_path = ? AND deleted_at IS NULL",
            (root_path,),
        )
        return _row_to_project(row) if row is not None else None

    async def revive_project_by_root(self, root_path: str) -> ProjectRow | None:
        """软删除项目复活（同根目录复用）。"""
        await self.conn.execute(
            "UPDATE projects SET deleted_at = NULL WHERE root_path = ?", (root_path,)
        )
        await self.conn.commit()
        return await self.find_project_by_root(root_path)

    async def create_project(self, name: str, root_path: str) -> ProjectRow:
        """创建项目；root_path 唯一。"""
        project_id = f"proj_{_now().replace(':', '').replace('-', '')}"
        await self.conn.execute(
            "INSERT INTO projects (id, name, root_path, created_at) VALUES (?, ?, ?, ?)",
            (project_id, name, root_path, _now()),
        )
        await self.conn.commit()
        row = await fetch_one(self.conn, "SELECT * FROM projects WHERE id = ?", (project_id,))
        if row is None:
            raise StorageError(f"项目写入失败: {root_path}")
        return _row_to_project(row)

    async def get_project(self, project_id: str) -> ProjectRow | None:
        """按 id 查项目。"""
        row = await fetch_one(self.conn, "SELECT * FROM projects WHERE id = ?", (project_id,))
        return _row_to_project(row) if row is not None else None

    async def list_projects(self) -> list[ProjectRow]:
        """全部未删除项目（创建时间倒序；session_count 由调用方按需计数）。"""
        rows = await fetch_all(
            self.conn,
            "SELECT * FROM projects WHERE deleted_at IS NULL ORDER BY created_at DESC",
        )
        return [_row_to_project(row) for row in rows]

    # ── sessions ─────────────────────────────────────────────────────────────

    async def create_session(
        self,
        project_id: str,
        title: str = "New session",
        mode: str = "react",
        model: str = "",
        session_id: str | None = None,
    ) -> SessionRow:
        """创建会话（thread_id = session_id 硬契约）。"""
        sid = session_id or f"sess_{_now().replace(':', '').replace('-', '').replace('.', '')}"
        await self.conn.execute(
            "INSERT INTO sessions (id, project_id, title, mode, model, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (sid, project_id, title, mode, model, _now(), _now()),
        )
        await self.conn.commit()
        row = await fetch_one(self.conn, "SELECT * FROM sessions WHERE id = ?", (sid,))
        if row is None:
            raise StorageError(f"会话写入失败: {sid}")
        return _row_to_session(row)

    async def get_session(self, session_id: str) -> SessionRow | None:
        """按 id 查未删除会话。"""
        row = await fetch_one(
            self.conn,
            "SELECT * FROM sessions WHERE id = ? AND deleted_at IS NULL",
            (session_id,),
        )
        return _row_to_session(row) if row is not None else None

    async def list_sessions(self, project_id: str) -> list[SessionRow]:
        """项目下未删除会话（更新时间倒序）。"""
        rows = await fetch_all(
            self.conn,
            "SELECT * FROM sessions WHERE project_id = ? AND deleted_at IS NULL"
            " ORDER BY updated_at DESC",
            (project_id,),
        )
        return [_row_to_session(row) for row in rows]

    async def list_sessions_page(
        self,
        project_id: str,
        *,
        limit: int = 50,
        before: str | None = None,
        kinds: list[str] | None = None,
    ) -> dict[str, object]:
        """项目会话游标分页（M4）：cursor = ``updated_at|id`` 复合游标（TS 口径）。

        返回 ``{sessions, has_more, next_cursor}``；``next_cursor`` 供
        ``before`` 参数继续向前翻页。
        """
        effective_limit = max(1, min(200, int(limit)))
        before_at: str | None = None
        before_id: str | None = None
        if before:
            sep = before.rfind("|")
            if sep > 0:
                before_at = before[:sep]
                before_id = before[sep + 1:]
        kind_clause = ""
        kind_args: list[str] = []
        if kinds:
            kind_clause = " AND mode IN ({})".format(",".join("?" for _ in kinds))
            kind_args = list(kinds)
        if before_at is not None and before_id is not None:
            sql = (
                "SELECT * FROM sessions WHERE project_id = ? AND deleted_at IS NULL"
                f"{kind_clause}"
                " AND (updated_at < ? OR (updated_at = ? AND id < ?))"
                " ORDER BY updated_at DESC, id DESC LIMIT ?"
            )
            params: list[object] = [project_id, *kind_args, before_at, before_at, before_id]
        else:
            sql = (
                "SELECT * FROM sessions WHERE project_id = ? AND deleted_at IS NULL"
                f"{kind_clause}"
                " ORDER BY updated_at DESC, id DESC LIMIT ?"
            )
            params = [project_id, *kind_args]
        params.append(effective_limit + 1)
        rows = await fetch_all(self.conn, sql, tuple(params))
        has_more = len(rows) > effective_limit
        rows = rows[:effective_limit]
        sessions = [_row_to_session(row) for row in rows]
        next_cursor = (
            f"{sessions[-1].updated_at}|{sessions[-1].id}" if has_more and sessions else None
        )
        return {"sessions": sessions, "has_more": has_more, "next_cursor": next_cursor}

    async def count_sessions(self, project_id: str, *, kinds: list[str] | None = None) -> int:
        """项目未删除会话计数（session_count 徽标；kinds 过滤可选）。"""
        kind_clause = ""
        params: list[object] = [project_id]
        if kinds:
            kind_clause = " AND mode IN ({})".format(",".join("?" for _ in kinds))
            params.extend(kinds)
        row = await fetch_one(
            self.conn,
            "SELECT COUNT(*) AS n FROM sessions WHERE project_id = ? AND deleted_at IS NULL"
            f"{kind_clause}",
            tuple(params),
        )
        return int(row["n"]) if row is not None else 0

    async def rename_project(self, project_id: str, name: str) -> None:
        """项目重命名（仅显示名）。"""
        await self.conn.execute(
            "UPDATE projects SET name = ? WHERE id = ?", (name, project_id)
        )
        await self.conn.commit()

    async def search_sessions_by_title(self, query: str, *, limit: int = 20) -> list[SessionRow]:
        """标题子串检索（M4 /api/search；LIKE + 转义，仅未删除会话）。"""
        q = query.strip()
        if not q:
            return []
        escaped = q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        rows = await fetch_all(
            self.conn,
            "SELECT * FROM sessions WHERE deleted_at IS NULL AND title LIKE ? ESCAPE '\\'"
            " ORDER BY updated_at DESC LIMIT ?",
            (f"%{escaped}%", limit),
        )
        return [_row_to_session(row) for row in rows]

    async def touch_session(
        self,
        session_id: str,
        title: str | None = None,
        model: str | None = None,
        status: str | None = None,
    ) -> None:
        """更新 updated_at 与可选字段。"""
        sets = ["updated_at = ?"]
        params: list[object] = [_now()]
        if title is not None:
            sets.append("title = ?")
            params.append(title)
        if model is not None:
            sets.append("model = ?")
            params.append(model)
        if status is not None:
            sets.append("status = ?")
            params.append(status)
        params.append(session_id)
        await self.conn.execute(
            f"UPDATE sessions SET {', '.join(sets)} WHERE id = ?", tuple(params)
        )
        await self.conn.commit()

    # ── messages ─────────────────────────────────────────────────────────────

    async def append_message(self, session_id: str, message: Message) -> int:
        """追加一条消息（seq 单调；原始消息永不删除）。"""
        for _ in range(5):
            row = await fetch_one(
                self.conn,
                "SELECT COALESCE(MAX(seq), 0) AS s FROM messages WHERE session_id = ?",
                (session_id,),
            )
            seq = (row["s"] if row is not None else 0) + 1
            try:
                cursor = await self.conn.execute(
                    "INSERT INTO messages (session_id, seq, role, content_json, tokens, created_at)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        session_id,
                        seq,
                        message.role,
                        message.model_dump_json(),
                        0,
                        _now(),
                    ),
                )
            except aiosqlite.IntegrityError:
                continue  # 并发竞争 seq：重读 MAX 后重试
            await self.conn.commit()
            await self.touch_session(session_id)
            return int(cursor.lastrowid or 0)
        raise StorageError(f"append_message 重试后仍冲突: session={session_id}")

    async def list_messages(self, session_id: str) -> list[Message]:
        """按 seq 升序取会话全部消息。"""
        rows = await fetch_all(
            self.conn,
            "SELECT content_json FROM messages WHERE session_id = ? ORDER BY seq ASC",
            (session_id,),
        )
        return [Message.model_validate_json(row["content_json"]) for row in rows]

    async def list_messages_detailed(self, session_id: str) -> list[MessageRow]:
        """按 seq 升序取带落库时间戳的消息行（M4 回放/时间线口径）。"""
        rows = await fetch_all(
            self.conn,
            "SELECT seq, content_json, created_at FROM messages WHERE session_id = ?"
            " ORDER BY seq ASC",
            (session_id,),
        )
        return [
            MessageRow(
                seq=int(row["seq"]),
                message=Message.model_validate_json(row["content_json"]),
                created_at=row["created_at"],
            )
            for row in rows
        ]

    async def list_message_rows(
        self,
        session_id: str,
        *,
        limit: int = 50,
        before: int | None = None,
        after: int | None = None,
    ) -> dict[str, object]:
        """消息游标分页（M4 /api/sessions/:id/messages；TS getMessagesPage 口径）。

        - ``before``（seq 上界，不含）：向前翻页，DESC 取最新 limit 条后反转升序；
        - ``after``（seq 下界，不含）：增量拉取（done 后自愈通道），升序；
        - 缺省：最新 limit 条，升序返回。
        返回 ``{items: [{seq, message}], has_more, next_before}``。
        """
        effective_limit = max(1, min(500, int(limit)))
        if before is not None:
            sql = (
                "SELECT seq, content_json, created_at FROM messages WHERE session_id = ?"
                " AND seq < ? ORDER BY seq DESC LIMIT ?"
            )
            params: list[object] = [session_id, before, effective_limit + 1]
        elif after is not None:
            sql = (
                "SELECT seq, content_json, created_at FROM messages WHERE session_id = ?"
                " AND seq > ? ORDER BY seq ASC LIMIT ?"
            )
            params = [session_id, after, effective_limit + 1]
        else:
            sql = (
                "SELECT seq, content_json, created_at FROM messages WHERE session_id = ?"
                " ORDER BY seq DESC LIMIT ?"
            )
            params = [session_id, effective_limit + 1]
        rows = await fetch_all(self.conn, sql, tuple(params))
        has_more = len(rows) > effective_limit
        rows = rows[:effective_limit]
        if before is not None or after is None:
            rows = list(reversed(rows))  # 统一升序返回
        items = [
            {
                "seq": int(row["seq"]),
                "message": Message.model_validate_json(row["content_json"]),
            }
            for row in rows
        ]
        # next_before：向上翻页游标 = 本页最小 seq（after 增量模式无向上游标语义）
        next_before = items[0]["seq"] if items else None
        return {"items": items, "has_more": has_more, "next_before": next_before}

    async def get_message_by_seq(self, session_id: str, seq: int) -> MessageRow | None:
        """按 seq 取单条消息行（F-53 tool_result 大字段懒加载）。"""
        row = await fetch_one(
            self.conn,
            "SELECT seq, content_json, created_at FROM messages WHERE session_id = ? AND seq = ?",
            (session_id, seq),
        )
        if row is None:
            return None
        return MessageRow(
            seq=int(row["seq"]),
            message=Message.model_validate_json(row["content_json"]),
            created_at=row["created_at"],
        )

    # ── compactions / usage ──────────────────────────────────────────────────

    async def record_compaction(
        self, session_id: str, before_tokens: int, after_tokens: int, summary: str
    ) -> None:
        """记录一次压缩（原始消息不删除）。"""
        await self.conn.execute(
            "INSERT INTO compactions (session_id, before_tokens, after_tokens, summary_json,"
            " created_at) VALUES (?, ?, ?, ?, ?)",
            (session_id, before_tokens, after_tokens, json.dumps({"summary": summary}), _now()),
        )
        await self.conn.commit()

    async def list_compactions(self, session_id: str) -> list[dict[str, object]]:
        """按时间升序取压缩记录。"""
        rows = await fetch_all(
            self.conn,
            "SELECT before_tokens, after_tokens, summary_json, created_at FROM compactions"
            " WHERE session_id = ? ORDER BY id ASC",
            (session_id,),
        )
        return [
            {
                "before_tokens": row["before_tokens"],
                "after_tokens": row["after_tokens"],
                "summary": json.loads(row["summary_json"]).get("summary", ""),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    async def append_usage(
        self, session_id: str, turn: int, usage: UsageSummary, model: str = ""
    ) -> None:
        """追加一次模型调用的用量入账。"""
        await self.conn.execute(
            "INSERT INTO usage (session_id, turn, input_tokens, output_tokens, cost_usd,"
            " model, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                session_id,
                turn,
                usage.input_tokens,
                usage.output_tokens,
                usage.cost,
                model,
                _now(),
            ),
        )
        await self.conn.commit()

    async def sum_usage(self, session_id: str) -> UsageSummary:
        """按会话求和用量（预算重建 / hydrate 口径）。"""
        row = await fetch_one(
            self.conn,
            "SELECT COALESCE(SUM(input_tokens), 0) AS i, COALESCE(SUM(output_tokens), 0) AS o,"
            " COALESCE(SUM(cost_usd), 0) AS c FROM usage WHERE session_id = ?",
            (session_id,),
        )
        return UsageSummary(
            input_tokens=int(row["i"]) if row is not None else 0,
            output_tokens=int(row["o"]) if row is not None else 0,
            cost=float(row["c"]) if row is not None else 0.0,
        )

    async def count_usage_rows(self, session_id: str, turn: int | None = None) -> int:
        """usage 行计数（T13 幂等：kill 后 resume 无重复入账行的判定依据）。"""
        if turn is None:
            row = await fetch_one(
                self.conn,
                "SELECT COUNT(*) AS n FROM usage WHERE session_id = ?",
                (session_id,),
            )
        else:
            row = await fetch_one(
                self.conn,
                "SELECT COUNT(*) AS n FROM usage WHERE session_id = ? AND turn = ?",
                (session_id, turn),
            )
        return int(row["n"]) if row is not None else 0

    async def has_tool_message(self, session_id: str, tool_call_id: str) -> bool:
        """是否存在该 tool_call_id 的 tool 结果行（T13 幂等：副作用的落库判据）。"""
        row = await fetch_one(
            self.conn,
            "SELECT 1 FROM messages WHERE session_id = ? AND role = 'tool'"
            " AND content_json LIKE ? LIMIT 1",
            (session_id, f'%{tool_call_id}%'),
        )
        return row is not None

    # ── 软删除 ───────────────────────────────────────────────────────────────

    async def soft_delete(self, kind: TrashKind, item_id: str) -> None:
        """软删除（deleted_at 标记，数据保留）。projects 无 updated_at 列，分别处理。"""
        if kind == "project":
            await self.conn.execute(
                "UPDATE projects SET deleted_at = ? WHERE id = ?", (_now(), item_id)
            )
        else:
            await self.conn.execute(
                "UPDATE sessions SET deleted_at = ?, updated_at = ? WHERE id = ?",
                (_now(), _now(), item_id),
            )
        await self.conn.commit()

    # ── M4 回收站 / 恢复 / 硬删 ───────────────────────────────────────────────

    async def list_trash(self) -> list[TrashItem]:
        """回收站条目（项目 + 会话两类，删除时间倒序）。"""
        items: list[TrashItem] = []
        project_rows = await fetch_all(
            self.conn,
            "SELECT id, name, deleted_at FROM projects WHERE deleted_at IS NOT NULL"
            " ORDER BY deleted_at DESC",
        )
        for row in project_rows:
            items.append(
                TrashItem(
                    kind="project",
                    id=row["id"],
                    name=row["name"],
                    deleted_at=row["deleted_at"],
                )
            )
        session_rows = await fetch_all(
            self.conn,
            "SELECT id, title, project_id, deleted_at FROM sessions WHERE deleted_at IS NOT NULL"
            " ORDER BY deleted_at DESC",
        )
        for row in session_rows:
            items.append(
                TrashItem(
                    kind="session",
                    id=row["id"],
                    name=row["title"],
                    deleted_at=row["deleted_at"],
                    project_id=row["project_id"],
                )
            )
        items.sort(key=lambda item: item.deleted_at, reverse=True)
        return items

    async def restore(self, kind: TrashKind, item_id: str) -> bool:
        """从回收站恢复（deleted_at 置 NULL）。"""
        if kind == "project":
            cursor = await self.conn.execute(
                "UPDATE projects SET deleted_at = NULL WHERE id = ? AND deleted_at IS NOT NULL",
                (item_id,),
            )
        else:
            cursor = await self.conn.execute(
                "UPDATE sessions SET deleted_at = NULL, updated_at = ?"
                " WHERE id = ? AND deleted_at IS NOT NULL",
                (_now(), item_id),
            )
        await self.conn.commit()
        return (cursor.rowcount or 0) > 0

    async def hard_delete(self, kind: TrashKind, item_id: str) -> bool:
        """物理删除（回收站彻底清除）。

        **级联口径（B3 显式声明）**：硬删项目级联物理删除其全部会话及消息 /
        压缩记录 / 用量 / 工具结果行；硬删会话级联物理删除该会话的全部从属行。
        仅解除注册，不触碰项目源码目录。
        """
        if kind == "project":
            session_ids = [
                row["id"]
                for row in await fetch_all(
                    self.conn,
                    "SELECT id FROM sessions WHERE project_id = ?",
                    (item_id,),
                )
            ]
        else:
            exists = await fetch_one(
                self.conn, "SELECT 1 FROM sessions WHERE id = ?", (item_id,)
            )
            if exists is None:
                return False
            session_ids = [item_id]
        for sid in session_ids:
            await self.conn.execute("DELETE FROM messages WHERE session_id = ?", (sid,))
            await self.conn.execute("DELETE FROM compactions WHERE session_id = ?", (sid,))
            await self.conn.execute("DELETE FROM usage WHERE session_id = ?", (sid,))
            await self.conn.execute("DELETE FROM tool_results WHERE session_id = ?", (sid,))
            await self.conn.execute("DELETE FROM tasks WHERE session_id = ?", (sid,))
            await self.conn.execute("DELETE FROM sessions WHERE id = ?", (sid,))
        if kind == "project":
            cursor = await self.conn.execute(
                "DELETE FROM projects WHERE id = ?", (item_id,)
            )
            deleted = (cursor.rowcount or 0) > 0
        else:
            # 上面循环按存在性已校验；此处按 messages 清理是否发生判定
            deleted = True
        await self.conn.commit()
        return deleted


class SessionResultStore:
    """D-1 ResultStore 的持久实现（T08）：put 内存+落库；get 内存 → tool_results 表。

    跨进程回放依据：``tool_results`` 表（迁移 v2，call_id 主键幂等）。
    tools 节点每执行完一个 call 立即 ``put_result`` 落库，kill 窗口内已完成的
    调用在新进程 resume 时可回放（不重跑副作用）。
    """

    def __init__(self, store: SessionStore) -> None:
        self._store = store
        self._mem: dict[str, dict[str, Any]] = {}

    async def get_result(self, call_id: str) -> dict[str, Any] | None:
        """先查内存，再查 tool_results 表；都未命中返回 None。"""
        if call_id in self._mem:
            return self._mem[call_id]
        row = await fetch_one(
            self._store.conn,
            "SELECT ok, output, error FROM tool_results WHERE call_id = ?",
            (call_id,),
        )
        if row is None:
            return None
        return {
            "callId": call_id,
            "ok": bool(row["ok"]),
            "output": row["output"],
            "error": row["error"],
        }

    async def put_result(self, call_id: str, result: dict[str, Any]) -> None:
        """写内存 + INSERT OR REPLACE 落库（幂等）。"""
        self._mem[call_id] = dict(result)
        await self._store.conn.execute(
            "INSERT OR REPLACE INTO tool_results"
            " (call_id, session_id, ok, output, error, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (
                call_id,
                str(result.get("sessionId", "")),
                1 if result.get("ok") else 0,
                str(result.get("output", "")),
                result.get("error"),
                _now(),
            ),
        )
        await self._store.conn.commit()
