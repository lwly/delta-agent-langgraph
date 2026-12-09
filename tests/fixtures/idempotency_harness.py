"""D-1 幂等 harness（T13，可复用工具）：计数器 + kill 点预置 + resume 驱动。

供 T13（M1 内存检查点）与 T08（SqliteSaver 跨进程）共用：
- **计数器**：模型调用次数（FakeChatModel.calls）+ 真实副作用次数
  （write_file 包装计数）——「重复扣费 / 重复副作用」双指标；
- **kill 点模拟**（M1 进程内口径）：
  ① llm 流式进行中：``send_consume(stop_after=首个事件)`` 中途放弃流；
  ② llm 已入账未写 messages：``stop_after="usage_summary"`` 放弃流
     （usage 行已落库、assistant 行未 flush）；
  ③ tools 部分副作用已落库：``preset_tool_replay`` 把 plan/in_flight/
     ResultStore 预置进图状态（update_state as_node="gate"）后驱动 astream；
  ④ confirm 等待中：高危确认中断后放弃流，``resume(approved=...)`` 继续。
- **断言口径**：resume 后 ``model_calls 增量``、``side_effects``、
  ``store.count_usage_rows`` / ``has_tool_message``。

T08 边界（详见 docs/spike-langgraph-api.md「D-1 幂等语义」）：llm 节点执行中
被杀在 M1 下不可恢复到节点内部，行为按窗口期边界如实记录，不做零重调断言。
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from langgraph.types import Command

from delta_agent_langgraph_core.context import ContextCompressor
from delta_agent_langgraph_core.graph import RunLimits
from delta_agent_langgraph_core.llm.fake import FakeChatModel
from delta_agent_langgraph_core.prompts import PromptAssembler
from delta_agent_langgraph_core.runtime import AgentRunner, make_checkpointer
from delta_agent_langgraph_core.tools.base import AgentTool, ConfirmResult, ToolContext
from delta_agent_langgraph_core.tools.registry import ToolRegistry

__all__ = ["IdempotencyHarness"]


class CountingWriteFile(AgentTool):
    """write_file 包装：真实落盘前计数（重复副作用次数的唯一计数点）。"""

    def __init__(self, inner: AgentTool, counter: dict[str, int]) -> None:
        self._inner = inner
        self._counter = counter
        self.name = inner.name
        self.description = inner.description
        self.schema = inner.schema
        self.danger = inner.danger

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> Any:
        self._counter["side_effects"] += 1
        return await self._inner.execute(args, ctx)


class IdempotencyHarness:
    """幂等 harness：服务级装配 + 四类 kill 点驱动 + 双计数器。

    属性：
        model_calls: FakeChatModel 累计调用次数（重复扣费口径）。
        side_effects: write_file 真实执行次数（重复副作用口径）。
        store: 业务库（usage / tool 落库查询断言用）。
    """

    def __init__(
        self,
        *,
        model: FakeChatModel,
        runner: AgentRunner,
        service: Any,
        store: Any,
        counter: dict[str, int],
    ) -> None:
        self.model = model
        self.runner = runner
        self.service = service
        self.store = store
        self._counter = counter

    @classmethod
    async def create(
        cls,
        tmp_path: Path,
        *,
        permission: dict[str, Any] | None = None,
        max_turns: int = 10,
        checkpointer_kind: str = "memory",
        checkpoint_path: Path | None = None,
    ) -> IdempotencyHarness:
        """构建隔离环境的 harness（检查点类型可选，T08 跨进程用 sqlite）。

        Args:
            tmp_path: 隔离根（业务库 / 工作目录）。
            permission: 权限初始 state。
            max_turns: 轮次上限。
            checkpointer_kind: "memory"（默认）或 "sqlite"（跨进程断点续跑）。
            checkpoint_path: sqlite 检查点文件（缺省 tmp_path/checkpoints.db）。
        """
        from delta_agent_langgraph_core.session.service import AgentService

        registry = ToolRegistry()
        registry.register_builtins()
        counter = {"side_effects": 0}
        inner = registry.get("write_file")
        assert inner is not None
        registry._tools["write_file"] = CountingWriteFile(inner, counter)  # noqa: SLF001
        model = FakeChatModel(mode="scripted")
        limits = RunLimits(
            max_turns=max_turns,
            token_budget=100_000,
            project_root=tmp_path,
            session_id="idem",
            project_id="idem",
        )
        compressor = ContextCompressor(window_tokens=10_000_000)
        service = await AgentService.create(
            model=model,
            registry=registry,
            limits=limits,
            assembler=PromptAssembler(),
            compressor=compressor,
            checkpointer=await make_checkpointer(
                checkpointer_kind,  # type: ignore[arg-type]
                path=checkpoint_path,
            ),
            permission=permission,  # type: ignore[arg-type]
            model_name="fake",
            db_path=tmp_path / "agent.db",
        )
        return cls(
            model=model,
            runner=service.runner,
            service=service,
            store=service.store,
            counter=counter,
        )

    # ── 计数器 ──────────────────────────────────────────────────────────────

    @property
    def model_calls(self) -> int:
        """模型调用次数（FakeChatModel.calls）。"""
        return self.model.calls

    @property
    def side_effects(self) -> int:
        """write_file 真实落盘次数。"""
        return self._counter["side_effects"]

    # ── 驱动 ────────────────────────────────────────────────────────────────

    async def ensure_session(self, session_id: str) -> str:
        """确保业务库中存在项目/会话行（service.send 的前置条件）。"""
        if await self.store.get_session(session_id) is not None:
            return session_id
        project_id = await self.service.ensure_project(str(self.service.project_root))
        await self.store.create_session(project_id, session_id=session_id)
        return session_id

    async def run_to_completion(self, session_id: str, text: str) -> list[Any]:
        """完整消费一次 service.send 事件流（落库口径：usage / 消息全量写入）。"""
        await self.ensure_session(session_id)
        events: list[Any] = []
        async for event in self.service.send(session_id, text):
            events.append(event)
        return events

    async def send_consume(
        self,
        session_id: str,
        text: str,
        *,
        stop_after: str | None = None,
        stop_after_count: int = 1,
    ) -> list[Any]:
        """消费 service.send 事件流；到达第 stop_after_count 个 stop_after 类型事件
        后**放弃流**（kill 窗口模拟：生成器被 GC，flush / 收尾逻辑不执行）。"""
        await self.ensure_session(session_id)
        events: list[Any] = []
        hits = 0
        async for event in self.service.send(session_id, text):
            events.append(event)
            if stop_after is not None and event.type == stop_after:
                hits += 1
                if hits >= stop_after_count:
                    break  # 模拟进程被杀：流在此中断
        return events

    async def resume(self, session_id: str, *, approved: bool = True) -> list[Any]:
        """确认后继续运行（消费至自然结束）。"""
        events: list[Any] = []
        async for event in self.runner.continue_run(
            session_id, Command(resume=[ConfirmResult(approved=approved)])
        ):
            events.append(event)
        return events

    async def preset_tool_state(
        self,
        session_id: str,
        *,
        call_id: str,
        tool: str,
        args: dict[str, Any],
        output: str,
        turn: int = 1,
    ) -> None:
        """kill 点③预置（不驱动）：结果落库 + plan/in_flight 写入检查点。

        只做两件事：``put_result``（tool_results 表持久化）与
        ``aupdate_state(as_node="gate")``（plan + in_flight.tool_call_ids）。
        跨进程场景先预置 → 关闭实例 → 新实例 ``drive_pending`` 驱动回放。
        """
        stored = {
            "callId": call_id,
            "ok": True,
            "output": output,
            "error": None,
        }
        await self.runner._result_store.put_result(call_id, stored)  # noqa: SLF001
        config = self.runner.config(session_id)
        await self.runner._graph.aupdate_state(  # noqa: SLF001
            config,
            {
                "turn": turn,
                "plan": [
                    {
                        "call_id": call_id,
                        "name": tool,
                        "arguments": _dumps(args),
                        "args": args,
                        "action": "execute",
                        "resolved": None,
                    }
                ],
                "in_flight": {
                    "llm_call_id": None,
                    "llm_settled": False,
                    "tool_call_ids": [call_id],
                },
            },
            as_node="gate",
        )

    async def drive_pending(self, session_id: str) -> None:
        """从检查点恢复驱动未决运行（astream(None)，无新输入）。"""
        config = self.runner.config(session_id)
        stream = self.runner._graph.astream(  # noqa: SLF001
            None, config=config, stream_mode=["updates"], version="v2"
        )
        async for _chunk in stream:
            pass

    async def preset_tool_replay(
        self,
        session_id: str,
        *,
        call_id: str,
        tool: str,
        args: dict[str, Any],
        output: str,
        turn: int = 1,
    ) -> None:
        """kill 点③：预置「tools 执行中已落库」状态并驱动 astream（None）。

        图从 gate 位置恢复进入 tools → ResultStore 回放不重跑。
        """
        await self.preset_tool_state(
            session_id,
            call_id=call_id,
            tool=tool,
            args=args,
            output=output,
            turn=turn,
        )
        await self.drive_pending(session_id)

    async def preset_settled_llm(self, session_id: str) -> int:
        """kill 点②变体：预置「llm 已结算」状态后驱动 astream（None）。

        图从 guard 位置恢复进入 llm → in_flight.llm_settled 命中 → 零重调。
        返回进入节点前后的模型调用增量（恒为 0）。
        """
        before = self.model_calls
        config = self.runner.config(session_id)
        await self.runner._graph.aupdate_state(  # noqa: SLF001
            config,
            {
                "in_flight": {
                    "llm_call_id": "already-settled",
                    "llm_settled": True,
                    "tool_call_ids": [],
                }
            },
            as_node="guard",
        )
        stream = self.runner._graph.astream(  # noqa: SLF001
            None, config=config, stream_mode=["updates"], version="v2"
        )
        async for _chunk in stream:
            pass
        return self.model_calls - before

    async def close(self) -> None:
        """关闭业务库连接。"""
        await self.service.close()


def _dumps(args: dict[str, Any]) -> str:
    import json

    return json.dumps(args)


def run_async(coro: Any) -> Any:
    """同步包装（供 E2E 非异步测试驱动 harness）。"""
    return asyncio.run(coro)
