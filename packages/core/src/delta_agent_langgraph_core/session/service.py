"""AgentService：项目/会话管理 + send 事件流落库（§2.8）。

本模块的「服务」指的是面向 CLI/host 的会话门面（send 一次输入 → 事件流透传
+ 实时落库），不是图运行器（runtime.AgentRunner）也不是存储 CRUD（store）。

落库时序（对齐旧版 DB 序列约束）：``tool_result`` 前先 flush 持 tool_calls 的
assistant 行，保证 ``assistant(tool_calls) → tool`` 配对；``usage_summary`` 入
usage 表；``compact_done`` 入 compactions 表；每条流以 done 收尾并 flush 尾部
assistant 文本。
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage

from delta_agent_langgraph_shared import (
    AgentEvent,
    ConfigDirs,
    DeltaError,
    Message,
)

from ..context import ContextCompressor
from ..graph import RunLimits
from ..graph.nodes.tools import ResultStore
from ..prompts import PromptAssembler
from ..runtime.runner import AgentRunner, PendingRun
from ..tools.permissions import PermissionState
from ..tools.registry import ToolRegistry
from .store import SessionResultStore, SessionRow, SessionStore
from .tasks import PlanTaskStore

__all__ = ["AgentService", "SessionHandle", "to_langchain_message"]

_ENGINE_NOT_FOUND = "session_not_found"


class SessionHandle:
    """活动会话句柄。"""

    def __init__(self, row: SessionRow) -> None:
        self.row = row

    @property
    def id(self) -> str:
        """会话 id（thread_id 硬契约）。"""
        return self.row.id

    @property
    def project_id(self) -> str:
        """所属项目 id。"""
        return self.row.project_id


def to_langchain_message(message: Message, *, stable_id: str | None = None) -> AnyMessage:
    """shared.Message → LangChain AnyMessage（hydrate 映射，N13）。

    AIMessage 的 tool_calls.arguments（JSON 串）解析回 args dict；
    reasoning 块不入库不入映射（旧版无此字段）。
    """
    if message.role == "assistant":
        calls: list[dict[str, Any]] = []
        for call in message.tool_calls or []:
            try:
                args: Any = json.loads(call.arguments) if call.arguments else {}
            except (TypeError, ValueError):
                args = {}
            calls.append({"id": call.id, "name": call.name, "args": args})
        return AIMessage(
            content=message.content,
            tool_calls=calls,  # type: ignore[arg-type]
            id=stable_id,
        )
    if message.role == "tool":
        tool_id = message.tool_call_id or ""
        return ToolMessage(content=message.content, tool_call_id=tool_id, id=stable_id)
    return HumanMessage(content=message.content, id=stable_id)


class AgentService:
    """会话门面：open/send/resume/list + 事件落库 + 预算重建。"""

    def __init__(
        self,
        store: SessionStore,
        runner: AgentRunner,
        *,
        permission: PermissionState | None = None,
        model_name: str = "",
        project_root: Path | None = None,
        mcp_host: Any | None = None,
        checkpointer: Any | None = None,
    ) -> None:
        self.store = store
        self.runner = runner
        self.permission: PermissionState = permission or {
            "mode": "default",
            "yolo_armed": False,
            "allowlist": [],
        }
        self.model_name = model_name
        self.project_root = project_root or Path.cwd()
        self.budget_exhausted = False
        # T07：MCP 常驻会话宿主（send 链路全程复用同一批 stdio/HTTP 会话，R13）
        self.mcp_host = mcp_host
        # T08：检查点持有（sqlite 分支的连接在 close() 统一关闭）
        self._checkpointer = checkpointer

    @classmethod
    async def create(
        cls,
        *,
        model: Any,
        registry: ToolRegistry,
        limits: RunLimits,
        assembler: PromptAssembler,
        compressor: ContextCompressor,
        checkpointer: Any,
        permission: PermissionState | None = None,
        model_name: str = "",
        result_store: ResultStore | None = None,
        ask_user: Any | None = None,
        ask_user_factory: Any | None = None,
        memory_factory: Any | None = None,
        skill_factory: Any | None = None,
        project_id_provider: Any | None = None,
        db_path: Path | None = None,
        mcp_host: Any | None = None,
    ) -> AgentService:
        """构建服务：打开业务库 + 组装运行器（MCP 宿主可选挂载）。

        D-1：result_store 缺省用 ``SessionResultStore``（tool_results 表持久化，
        跨进程回放依据，T08）。
        M4：``ask_user_factory`` / ``memory_factory`` / ``skill_factory`` /
        ``project_id_provider`` 为会话级运行时句柄工厂（host 多会话口径；
        缺省 None = CLI 单会话行为不变）。
        """
        store = await SessionStore.create(db_path or ConfigDirs.db_path())
        effective_store = result_store or SessionResultStore(store)
        # T09：tasks 表产品记录 store（Send 模型不需要 claim/租约，A5-3）
        tasks = PlanTaskStore(store.conn)
        runner = AgentRunner(
            model,
            registry,
            limits,
            assembler,
            compressor,
            checkpointer,
            result_store=effective_store,
            ask_user_responder=ask_user,
            ask_user_factory=ask_user_factory,
            memory_factory=memory_factory,
            skill_factory=skill_factory,
            project_id_provider=project_id_provider,
            tasks=tasks,
        )
        return cls(
            store,
            runner,
            permission=permission,
            model_name=model_name,
            project_root=limits.project_root,
            mcp_host=mcp_host,
            checkpointer=checkpointer,
        )

    async def close(self) -> None:
        """关闭 MCP 常驻会话、检查点连接与业务库连接。"""
        if self.mcp_host is not None:
            await self.mcp_host.aclose()
        # sqlite 检查点分支持有 aiosqlite 连接（T08）；内存 saver 无 conn 跳过
        conn = getattr(self._checkpointer, "conn", None)
        if conn is not None:
            await conn.close()
        await self.store.close()

    async def ensure_project(self, root_path: str, name: str | None = None) -> str:
        """按根目录确保项目存在（缺失创建、软删复活）；返回项目 id。"""
        existing = await self.store.find_project_by_root(root_path)
        if existing is not None:
            return existing.id
        revived = await self.store.revive_project_by_root(root_path)
        if revived is not None:
            return revived.id
        row = await self.store.create_project(name or Path(root_path).name, root_path)
        return row.id

    async def open_session(
        self,
        project_id: str,
        session_id: str | None = None,
        *,
        mode: str = "react",
    ) -> SessionHandle:
        """打开或创建会话（session_id 即 thread_id；mode 落 sessions.mode 列）。

        T09：``--mode react|plan-execute|multi-agent``（kebab）经 CLI 转换为
        snake 口径后传入；send 按 ``row.mode`` 路由模式图。
        """
        if session_id:
            row = await self.store.get_session(session_id)
            if row is None:
                raise DeltaError(f"会话不存在: {session_id}", code=_ENGINE_NOT_FOUND)
            return SessionHandle(row)
        row = await self.store.create_session(
            project_id, mode=mode, model=self.model_name
        )
        return SessionHandle(row)

    async def list_sessions(self, project_id: str) -> list[SessionRow]:
        """项目下会话列表（更新时间倒序）。"""
        return await self.store.list_sessions(project_id)

    async def resume_pending(self, session_id: str) -> PendingRun | None:
        """查询未决运行（待确认请求 / 断点续跑入口；按会话模式选图）。"""
        row = await self.store.get_session(session_id)
        if row is None:
            raise DeltaError(f"会话不存在: {session_id}", code=_ENGINE_NOT_FOUND)
        return await self.runner.resume_pending(session_id, mode=row.mode)

    async def continue_run(
        self, session_id: str, resume: Any
    ) -> AsyncIterator[AgentEvent]:
        """确认后继续运行（D-2：无权限覆写入口；事件经同一落库管线，T08）。"""
        row = await self.store.get_session(session_id)
        if row is None:
            raise DeltaError(f"会话不存在: {session_id}", code=_ENGINE_NOT_FOUND)
        self.budget_exhausted = False
        async for event in self._persisting(
            session_id,
            self.runner.continue_run(session_id, resume, mode=row.mode),
        ):
            yield event

    async def send(
        self, session_id: str, text: str, *, project_root: Path | None = None
    ) -> AsyncIterator[AgentEvent]:
        """一次引擎运行：user 落库 → hydrate → 运行 → 事件透传 + 落库。

        T09：按 ``sessions.mode`` 路由模式图（react / plan_execute / multi_agent）。
        """
        row = await self.store.get_session(session_id)
        if row is None:
            raise DeltaError(f"会话不存在: {session_id}", code=_ENGINE_NOT_FOUND)
        self.budget_exhausted = False

        await self.store.append_message(session_id, Message(role="user", content=text))
        history_rows = (await self.store.list_messages(session_id))[:-1]
        history = [
            to_langchain_message(message, stable_id=f"hydrate-{session_id}-{index}")
            for index, message in enumerate(history_rows)
        ]
        # hydrate 路径预算重建：由 usage 表按会话求和（§2.5；仅 react 图消费）。
        rebuilt = await self.store.sum_usage(session_id)

        async for event in self._persisting(
            session_id,
            self.runner.run(
                session_id,
                text,
                history=history,
                permission=self.permission,
                budget=rebuilt if rebuilt.input_tokens or rebuilt.output_tokens else None,
                mode=row.mode,
            ),
        ):
            yield event

    async def _persisting(
        self, session_id: str, events: AsyncIterator[AgentEvent]
    ) -> AsyncIterator[AgentEvent]:
        """事件透传 + 实时落库（send / continue_run 共用的持久化管线，T08）。

        落库时序（对齐旧版 DB 序列约束）：``tool_result`` 前先 flush 持 tool_calls
        的 assistant 行；``usage_summary`` 入 usage 表；``compact_done`` 入
        compactions 表；流尾 flush 尾部 assistant 文本。
        """
        pending_text = ""
        pending_calls: list[Any] = []
        current_turn: int | None = None

        async def flush_assistant() -> None:
            """把暂存的 assistant 文本/工具调用写入消息表（DB 配对约束）。"""
            nonlocal pending_text, pending_calls
            if pending_text or pending_calls:
                await self.store.append_message(
                    session_id,
                    Message(
                        role="assistant",
                        content=pending_text,
                        tool_calls=list(pending_calls) or None,
                    ),
                )
            pending_text = ""
            pending_calls = []

        async for event in events:
            if event.turn is not None and event.turn != current_turn:
                await flush_assistant()
                current_turn = event.turn
            if event.type == "text_delta" and event.text:
                pending_text += event.text
            elif event.type == "tool_call_start" and event.call is not None:
                pending_calls.append(event.call)
            elif event.type == "tool_result" and event.result is not None:
                # 先 flush 持 tool_calls 的 assistant 行，保证 assistant(tool_calls) → tool 配对
                await flush_assistant()
                await self.store.append_message(
                    session_id,
                    Message(
                        role="tool",
                        content=event.result.output,
                        tool_call_id=event.result.call_id,
                    ),
                )
            elif event.type == "compact_done" and event.text is not None:
                await self.store.record_compaction(
                    session_id,
                    int(event.before_tokens or 0),
                    int(event.after_tokens or 0),
                    event.text,
                )
            elif event.type == "usage_summary" and event.usage is not None:
                await self.store.append_usage(
                    session_id, event.turn or 0, event.usage, model=self.model_name
                )
            self._track_budget(event)
            yield event
        await flush_assistant()

    def _track_budget(self, event: AgentEvent) -> None:
        """budget_warning(used_pct >= 1) 置耗尽标记（headless 退出码判定）。"""
        if event.type == "budget_warning" and (event.used_pct or 0.0) >= 1.0:
            self.budget_exhausted = True
