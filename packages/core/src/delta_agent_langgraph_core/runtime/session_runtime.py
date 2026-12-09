"""SessionRuntime：per-session 运行时句柄注册表（M4/T10-2）。

本模块的「运行时」指的是会话级可变对象注册表（SkillState 已加载集合、
MemoryStore 句柄、session→project 映射缓存），**不入图 state**（红线 4），
经 builder 闭包注入节点。已加载集合进程内有效（进程重启丢失——与旧版一致，
README 明示）。
"""

from __future__ import annotations

import logging
from pathlib import Path

from ..memory.store import MemoryStore
from ..session.store import SessionStore
from ..skills.layered import SkillState

__all__ = ["SessionRuntime"]

logger = logging.getLogger("delta_agent_langgraph_core.runtime")


class SessionRuntime:
    """按 session_id 持有 SkillState / MemoryStore / project_id 缓存。

    单实例随 HostDeps 装配（与 SessionStore 共享同一 aiosqlite 连接）；
    CLI/headless 不需要本类（providers 缺省 None = M3 行为不变）。
    """

    def __init__(self, store: SessionStore, *, memory_quota: int = 200) -> None:
        self._store = store
        self._memory_quota = memory_quota
        self._skills: dict[str, SkillState] = {}
        self._memory: dict[str, MemoryStore] = {}
        self._project_ids: dict[str, str] = {}
        self._project_roots: dict[str, str] = {}

    def skill_state(
        self, session_id: str, project_root: str | Path | None = None
    ) -> SkillState:
        """取（惰性创建）会话级 SkillState；root 缺省回落 register_session 缓存。"""
        state = self._skills.get(session_id)
        if state is None:
            root = project_root or self._project_roots.get(session_id) or None
            state = SkillState(root)
            self._skills[session_id] = state
        return state

    def memory(self, session_id: str) -> MemoryStore:
        """取（惰性创建）会话级 MemoryStore（与会话库共享连接）。"""
        store = self._memory.get(session_id)
        if store is None:
            store = MemoryStore(self._store.conn, quota=self._memory_quota)
            self._memory[session_id] = store
        return store

    def project_id_for(self, session_id: str) -> str:
        """读取 session→project 映射缓存（``register_session`` 预热；未登记回退空串）。

        aiosqlite 查询须在事件循环内执行，而节点为同步取值口径，因此本方法
        只读缓存；hub/service 在 send 链路前调用 ``register_session`` 预热。
        """
        return self._project_ids.get(session_id, "")

    def project_root_for(self, session_id: str) -> str:
        """读取 session→project_root 映射缓存（skill_state 项目级发现依赖）。"""
        return self._project_roots.get(session_id, "")

    async def register_session(self, session_id: str) -> str:
        """预热 session→project_id / project_root 映射（send 链路前调用）。"""
        async with self._store.conn.execute(
            "SELECT s.project_id AS project_id, p.root_path AS root_path"
            " FROM sessions s LEFT JOIN projects p ON p.id = s.project_id"
            " WHERE s.id = ?",
            (session_id,),
        ) as cursor:
            row = await cursor.fetchone()
        project_id = str(row["project_id"]) if row is not None else ""
        root = str(row["root_path"]) if row is not None and row["root_path"] else ""
        self._project_ids[session_id] = project_id
        self._project_roots[session_id] = root
        return project_id
