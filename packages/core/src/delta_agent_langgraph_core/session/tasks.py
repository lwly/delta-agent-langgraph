"""PlanTaskStore：Plan/Multi-Agent 计划节点产品记录（tasks 表，T09）。

本模块的「计划节点」指的是 Planner/编排器拆解出的执行节点（tasks 表，M3 glossary），
**不是**内置工具 ``todo_write`` 的临时待办，也不是检查点运行态。

**有意偏离（A5-3，主理人已裁决）**：不复刻旧版 Worker Pool 的 claim/租约（60s）/
心跳（15s）/孤儿回收——M3 调度改为 LangGraph ``Send`` 原生并行（按拓扑层派发），
tasks 表降级为**产品记录**（节点状态/result 落库供检查者审阅与后续 replay）。
状态机校验保留：``queued→running|canceled``、``running→completed|failed|canceled``、
``failed→queued``（检查者返工重排）；非法迁移抛 ``StorageError``。

时间戳全部 UTC ISO 字符串（与 store.py 口径一致）。
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from typing import Literal

import aiosqlite
from pydantic import BaseModel

from delta_agent_langgraph_shared import StorageError

from .db import fetch_all, fetch_one

__all__ = ["PlanNode", "PlanTaskStore", "TaskStatus"]

TaskStatus = Literal["queued", "running", "completed", "failed", "canceled"]

TASK_COLUMNS = (
    "id, session_id, seq, title, detail, depends_on_json, status, result, error, "
    "created_at, updated_at"
)

#: 状态机合法迁移表（缺省目标 = 非法）
_ALLOWED_TRANSITIONS: dict[str, set[str]] = {
    "queued": {"running", "canceled"},
    "running": {"completed", "failed", "canceled"},
    "failed": {"queued"},
    "canceled": set(),
    "completed": set(),
}

_TERMINAL_STATUSES = ("completed", "failed", "canceled")


def _now() -> str:
    """ISO-8601 UTC 时间戳。"""
    return datetime.now(UTC).isoformat()


class PlanNode(BaseModel):
    """tasks 表行（Plan 拆解节点）。``depends_on`` 存前序节点 id 列表。"""

    id: str = ""
    session_id: str = ""
    seq: int = 0
    title: str = ""
    detail: str = ""
    depends_on: list[str] = []
    status: TaskStatus = "queued"
    result: str | None = None
    error: str | None = None
    created_at: str = ""
    updated_at: str = ""


def _row_to_node(row: aiosqlite.Row) -> PlanNode:
    """Row → PlanNode。"""
    return PlanNode(
        id=row["id"],
        session_id=row["session_id"],
        seq=row["seq"],
        title=row["title"],
        detail=row["detail"],
        depends_on=json.loads(row["depends_on_json"]),
        status=row["status"],
        result=row["result"],
        error=row["error"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


class PlanTaskStore:
    """tasks 表 CRUD + 状态机校验（持有会话库连接，进程生命周期内复用）。

    不复刻 claim/租约/心跳（有意偏离，见模块 docstring）。
    """

    def __init__(self, conn: aiosqlite.Connection) -> None:
        self.conn = conn

    async def create(self, node: PlanNode) -> str:
        """落库一个节点，返回 id（未预置 id 时分配 uuid；seq 会话内 MAX+1）。"""
        node_id = node.id or str(uuid.uuid4())
        row = await fetch_one(
            self.conn,
            "SELECT COALESCE(MAX(seq), 0) AS s FROM tasks WHERE session_id = ?",
            (node.session_id,),
        )
        seq = (row["s"] if row is not None else 0) + 1
        now = _now()
        await self.conn.execute(
            "INSERT INTO tasks (id, session_id, seq, title, detail, depends_on_json,"
            " status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                node_id,
                node.session_id,
                seq,
                node.title,
                node.detail,
                json.dumps(node.depends_on),
                node.status,
                now,
                now,
            ),
        )
        await self.conn.commit()
        return node_id

    async def get(self, node_id: str) -> PlanNode | None:
        """按 id 查节点；缺失返回 None。"""
        row = await fetch_one(
            self.conn, f"SELECT {TASK_COLUMNS} FROM tasks WHERE id = ?", (node_id,)
        )
        return _row_to_node(row) if row is not None else None

    async def list_nodes(self, session_id: str) -> list[PlanNode]:
        """会话内全部节点（seq 升序）。"""
        rows = await fetch_all(
            self.conn,
            f"SELECT {TASK_COLUMNS} FROM tasks WHERE session_id = ? ORDER BY seq ASC",
            (session_id,),
        )
        return [_row_to_node(row) for row in rows]

    async def transition(
        self,
        node_id: str,
        to: TaskStatus,
        *,
        result: str | None = None,
        error: str | None = None,
    ) -> None:
        """状态迁移（状态机校验，非法迁移抛 StorageError）。

        completed 显式写入 result 并清空 error；failed/queued 对 result/error
        取 COALESCE（保留既有值，除非显式传入）。
        """
        node = await self.get(node_id)
        if node is None:
            raise StorageError(f"任务节点不存在: {node_id}")
        if to not in _ALLOWED_TRANSITIONS.get(node.status, set()):
            raise StorageError(f"非法任务状态迁移: {node.status} → {to}")
        now = _now()
        if to == "completed":
            await self.conn.execute(
                "UPDATE tasks SET status = 'completed', result = ?, error = NULL,"
                " updated_at = ? WHERE id = ?",
                (result or "", now, node_id),
            )
        elif to == "queued":
            await self.conn.execute(
                "UPDATE tasks SET status = 'queued', result = COALESCE(?, result),"
                " error = COALESCE(?, error), updated_at = ? WHERE id = ?",
                (result, error, now, node_id),
            )
        else:
            await self.conn.execute(
                "UPDATE tasks SET status = ?, result = COALESCE(?, result),"
                " error = COALESCE(?, error), updated_at = ? WHERE id = ?",
                (to, result, error, now, node_id),
            )
        await self.conn.commit()

    async def cancel_blocked(self, session_id: str) -> int:
        """级联取消：前序 failed/canceled 的 queued 节点取消，返回取消数量。"""
        nodes = await self.list_nodes(session_id)
        by_id = {n.id: n for n in nodes}
        canceled = 0
        for node in nodes:
            if node.status != "queued":
                continue
            deps = [by_id[d] for d in node.depends_on if d in by_id]
            if any(d.status in ("failed", "canceled") for d in deps):
                try:
                    await self.transition(node.id, "canceled")
                    canceled += 1
                except StorageError:  # pragma: no cover — 并发迁移竞争时忽略
                    pass
        return canceled
