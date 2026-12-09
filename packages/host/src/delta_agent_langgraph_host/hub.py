"""SessionHub：Web 会话运行编排（M4/T10-4，M2 难点对策落点）。

本模块的「会话编排」指的是运行任务表（202 后台跑）/ 订阅者表 / pending
confirm·ask 注册表 / abort·pause 语义，不是 core 图运行器（AgentRunner）
也不是业务库 CRUD。

确认流口径（A0.6/B3-7）：``POST /confirm`` 逐张回填；**全部 k 个 pending 均
有答案** → 按 index 排序合成一次 ``Command(resume=[ConfirmResult...])`` →
``service.continue_run``；单张 POST 永不单独 resume。abort 时未决卡自动全
拒绝恢复（fail-safe 收尾）。
"""

from __future__ import annotations

import asyncio
import os
import uuid
from dataclasses import dataclass
from typing import Any

from langgraph.types import Command

from delta_agent_langgraph_core.runtime.session_runtime import SessionRuntime
from delta_agent_langgraph_core.session.service import AgentService
from delta_agent_langgraph_core.tools.base import ConfirmResult
from delta_agent_langgraph_shared import DeltaError

from .sse import SseChannel
from .wire import WireAdapter

__all__ = ["AskTimeoutError", "PendingConfirm", "SessionHub", "default_ask_timeout_s"]


def default_ask_timeout_s() -> float:
    """ask_user 等待超时（秒；A5-2 默认 600s，env ``DELTA_LG_ASK_TIMEOUT_S`` 覆盖）。"""
    raw = os.environ.get("DELTA_LG_ASK_TIMEOUT_S", "")
    try:
        return max(1.0, float(raw)) if raw else 600.0
    except ValueError:
        return 600.0


class AskTimeoutError(TimeoutError):
    """ask_user 等待超时（工具侧归一为 fail Observation）。"""


@dataclass
class PendingConfirm:
    """一张待确认卡（requestId 即 ConfirmRequest.id，同 interrupt 内唯一）。"""

    request_id: str
    index: int
    tool: str
    decision: dict[str, Any] | None = None


class SessionHub:
    """会话运行任务表 + 订阅者 + pending 注册表（单进程编排中枢）。"""

    def __init__(
        self,
        service: AgentService,
        runtime: SessionRuntime,
        *,
        ask_timeout_s: float | None = None,
    ) -> None:
        self._service = service
        self._runtime = runtime
        self._ask_timeout = ask_timeout_s if ask_timeout_s is not None else default_ask_timeout_s()
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._channels: dict[str, set[SseChannel]] = {}
        self._pending_confirms: dict[str, dict[str, PendingConfirm]] = {}
        self._pending_asks: dict[tuple[str, str], asyncio.Future[str]] = {}
        self._resume_ready: dict[str, asyncio.Event] = {}
        self._resume_payload: dict[str, list[ConfirmResult]] = {}
        self._paused: set[str] = set()
        self._permission_modes: dict[str, str] = {}
        self._started: set[str] = set()
        """已真正进入 _run 协程体的会话（abort 早于首个执行步时由回调兜底收尾）。"""

    # ── 订阅 ─────────────────────────────────────────────────────────────────

    def subscribe(self, session_id: str) -> SseChannel:
        """新订阅者（每连接独立队列；无 Last-Event-ID 补发，A0.3）。"""
        channel = SseChannel()
        self._channels.setdefault(session_id, set()).add(channel)
        return channel

    def unsubscribe(self, session_id: str, channel: SseChannel) -> None:
        """退订（连接关闭即收尾，无泄漏）。"""
        channels = self._channels.get(session_id)
        if channels is not None:
            channels.discard(channel)
            if not channels:
                self._channels.pop(session_id, None)
        channel.close()

    def publish(self, session_id: str, event: dict[str, Any]) -> None:
        """向该会话全部订阅者广播一条 HubEvent。"""
        for channel in self._channels.get(session_id, set()):
            channel.push(event)

    # ── 状态查询 ─────────────────────────────────────────────────────────────

    def is_running(self, session_id: str) -> bool:
        task = self._tasks.get(session_id)
        return task is not None and not task.done()

    def is_paused(self, session_id: str) -> bool:
        return session_id in self._paused

    def running_sessions(self) -> dict[str, Any]:
        """``GET /api/running-sessions`` 载荷（in-process 注册表）。"""
        ids = sorted(sid for sid, task in self._tasks.items() if not task.done())
        return {"ids": ids, "projects": {}}

    def permission_mode(self, session_id: str) -> str:
        """会话权限模式（hub 覆盖优先；缺省取 service 初始值）。"""
        return self._permission_modes.get(session_id, str(self._service.permission["mode"]))

    def set_permission_mode(self, session_id: str, mode: str) -> None:
        """写会话权限（PATCH /permission；未决运行下一条消息生效——写 service.permission）。"""
        self._permission_modes[session_id] = mode
        self._service.permission = {
            "mode": mode,  # type: ignore[typeddict-item]
            "yolo_armed": mode == "yolo",
            "allowlist": list(self._service.permission["allowlist"]),
        }

    # ── 运行入口 ─────────────────────────────────────────────────────────────

    async def send(self, session_id: str, input_text: str) -> bool:
        """发起一轮对话（202 后台跑）；同会话运行中返回 False（路由层 409）。"""
        if self.is_running(session_id):
            return False
        self._paused.discard(session_id)  # 发消息即恢复（pause 语义，A5-1）
        await self._service.store.touch_session(session_id, status="active")
        await self._runtime.register_session(session_id)
        self._resume_ready[session_id] = asyncio.Event()
        self._started.discard(session_id)
        task = asyncio.create_task(self._run(session_id, input_text))
        self._tasks[session_id] = task
        return True

    def abort(self, session_id: str) -> bool:
        """中止当前运行（未决确认由任务收尾路径全拒绝恢复；pending ask 随取消收尾）。"""
        task = self._tasks.get(session_id)
        if task is None or task.done():
            return False
        task.cancel()

        # 兜底：取消早于协程首个执行步时，_run 的 CancelledError 分支不会执行
        # （协程体未进入），由回调补齐清理与终态广播。
        def _guard(done_task: asyncio.Task[None]) -> None:
            if (
                done_task.cancelled()
                and session_id not in self._started
                and self._tasks.get(session_id) is done_task
            ):
                self._tasks.pop(session_id, None)
                self._cleanup(session_id)
                self._publish_end_state(session_id)

        task.add_done_callback(_guard)
        return True

    async def pause(self, session_id: str) -> bool:
        """暂停会话（A5-1 裁决：abort + status=paused + state{running:false,paused:true}）。"""
        if not self.is_running(session_id):
            return False
        self._paused.add(session_id)
        await self._service.store.touch_session(session_id, status="paused")
        self.abort(session_id)
        return True

    # ── 确认 / 回答回填 ──────────────────────────────────────────────────────

    def confirm(self, session_id: str, request_id: str, decision: dict[str, Any]) -> bool:
        """回填一张确认卡；全量应答 → 合成一次 resume（B3-7 口径）。

        decision 形状（TS ConfirmDecision）：``{kind:'allow'}`` /
        ``{kind:'allow_session', tool}`` / ``{kind:'reject', reason?}`` /
        ``{kind:'edit', args}``。
        """
        batch = self._pending_confirms.get(session_id)
        if not batch or request_id not in batch:
            return False
        entry = batch[request_id]
        entry.decision = decision
        if decision.get("kind") == "allow_session":
            # F-23：本会话不再询问（网关实例白名单）
            self._service.runner.gateway.allow_session(entry.tool)
        if all(item.decision is not None for item in batch.values()):
            ordered = sorted(batch.values(), key=lambda item: item.index)
            results = [self._decision_to_result(item.decision or {}) for item in ordered]
            self._pending_confirms.pop(session_id, None)
            self._resume_payload[session_id] = results
            self._resume_ready[session_id].set()
        return True

    def answer(self, session_id: str, request_id: str, answer: str) -> bool:
        """ask_user 回填（Future.set_result）；未知 requestId 返回 False。"""
        future = self._pending_asks.pop((session_id, request_id), None)
        if future is None or future.done():
            return False
        future.set_result(answer)
        return True

    def ask_responder_for(self, session_id: str) -> Any:
        """按会话构造 ask_user responder（ctx.ask_user 通道，M3 难点对策）。

        超时/异常语义：超时 → ``AskTimeoutError("等待回答超时")`` → 工具收
        fail Observation；abort 取消 → CancelledError 沿 TaskGroup 传播终止本轮。
        """

        async def responder(question: str, options: list[str] | None) -> str:
            request_id = uuid.uuid4().hex
            future: asyncio.Future[str] = asyncio.get_running_loop().create_future()
            self._pending_asks[(session_id, request_id)] = future
            self.publish(
                session_id,
                {
                    "type": "ask_user",
                    "requestId": request_id,
                    "question": question,
                    "options": options,
                },
            )
            try:
                return await asyncio.wait_for(future, timeout=self._ask_timeout)
            except TimeoutError:
                raise AskTimeoutError("等待回答超时") from None
            finally:
                self._pending_asks.pop((session_id, request_id), None)

        return responder

    # ── 内部：运行任务主体 ────────────────────────────────────────────────────

    async def _run(self, session_id: str, input_text: str) -> None:
        """一次完整运行（send →（确认全量应答后）continue_run 循环）。"""
        self._started.add(session_id)
        try:
            row = await self._service.store.get_session(session_id)
            mode = row.mode if row is not None else "react"
            mode_run = mode not in ("", "react")
            self.publish(
                session_id, {"type": "state", "running": True, "paused": False}
            )
            adapter = WireAdapter(mode_run=mode_run)
            stream = self._service.send(session_id, input_text)
            while True:
                async for event in adapter.translate(stream):
                    self._handle_event(session_id, event, adapter)
                batch = self._pending_confirms.get(session_id)
                if batch:
                    # 流在 interrupt 处自然结束：等全量应答后一次 resume。
                    await self._resume_ready[session_id].wait()
                    results = self._resume_payload.pop(session_id, [])
                    self._resume_ready[session_id].clear()
                    adapter = WireAdapter(mode_run=mode_run)
                    stream = self._service.continue_run(
                        session_id, Command(resume=results)
                    )
                    continue
                break
            # 自然收尾：与 DeltaError/abort 收尾同口径补终态广播（state{running:false}）
            self._publish_end_state(session_id)
        except asyncio.CancelledError:
            self._finish_aborted(session_id)
            raise
        except DeltaError as exc:
            # 运行期业务异常：run_error + state 收尾（对齐 hub.ts run_error 时机）。
            self.publish(session_id, {"type": "run_error", "message": str(exc)})
            self._cleanup(session_id)
            self._publish_end_state(session_id)
        except Exception as exc:  # noqa: BLE001 - 后台任务兜底，不静默
            self.publish(session_id, {"type": "run_error", "message": str(exc)})
            self._cleanup(session_id)
            self._publish_end_state(session_id)

    def _handle_event(
        self, session_id: str, event: dict[str, Any], adapter: WireAdapter
    ) -> None:
        """整形事件处理：confirm_request 登记 pending；其余直接广播。"""
        if event.get("type") == "confirm_request":
            request = event.get("request") or {}
            batch = self._pending_confirms.setdefault(session_id, {})
            request_id = str(request.get("id", ""))
            batch[request_id] = PendingConfirm(
                request_id=request_id,
                index=adapter.confirm_index("confirm_request"),
                tool=str(request.get("tool", "")),
            )
        self.publish(session_id, event)

    def _finish_aborted(self, session_id: str) -> None:
        """取消收尾：未决确认全拒绝恢复（fail-safe，运行态干净）；注册收尾任务。"""
        batch = self._pending_confirms.pop(session_id, None)
        self._cleanup(session_id)
        if batch:
            ordered = sorted(batch.values(), key=lambda item: item.index)
            results = [
                ConfirmResult(approved=False, reason="已中止") for _ in ordered
            ]
            finisher = asyncio.create_task(self._drain_resume(session_id, results))
            # 收尾任务接管运行注册（409 门禁与 is_running 在收尾窗口仍成立）
            self._tasks[session_id] = finisher
        else:
            self._publish_end_state(session_id)

    async def _drain_resume(self, session_id: str, results: list[ConfirmResult]) -> None:
        """abort 后的拒绝恢复排空（事件照常广播，收尾后 state{running:false}）。"""
        try:
            try:
                row = await self._service.store.get_session(session_id)
                mode = row.mode if row is not None else "react"
                adapter = WireAdapter(mode_run=mode not in ("", "react"))
                stream = self._service.continue_run(
                    session_id, Command(resume=results)
                )
                async for event in adapter.translate(stream):
                    self.publish(session_id, event)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - 收尾兜底
                self.publish(session_id, {"type": "run_error", "message": str(exc)})
        finally:
            self._cleanup(session_id)
            self._publish_end_state(session_id)

    def _cleanup(self, session_id: str) -> None:
        """清 pending 注册表与任务表（ask Future 由任务取消自动收尾）。"""
        self._pending_confirms.pop(session_id, None)
        for key in [k for k in self._pending_asks if k[0] == session_id]:
            future = self._pending_asks.pop(key)
            if not future.done():
                future.cancel()
        current = asyncio.current_task()
        if current is not None and self._tasks.get(session_id) is current:
            self._tasks.pop(session_id, None)

    def _publish_end_state(self, session_id: str) -> None:
        """运行结束态广播（paused 标记仅在 A5-1 pause 语义下为 true）。"""
        self.publish(
            session_id,
            {
                "type": "state",
                "running": False,
                "paused": session_id in self._paused,
            },
        )

    @staticmethod
    def _decision_to_result(decision: dict[str, Any]) -> ConfirmResult:
        """TS ConfirmDecision → ConfirmResult（A0.6 映射表）。"""
        kind = decision.get("kind")
        if kind == "reject":
            return ConfirmResult(approved=False, reason=decision.get("reason"))
        if kind == "edit":
            args = decision.get("args")
            return ConfirmResult(
                approved=True, args=args if isinstance(args, dict) else None
            )
        return ConfirmResult(approved=True)  # allow / allow_session
