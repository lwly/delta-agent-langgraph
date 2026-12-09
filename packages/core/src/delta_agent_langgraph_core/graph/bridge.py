"""EventBridge：astream(v2 多模式 + subgraphs) → AsyncIterator[AgentEvent]（§2.6）。

本模块的「桥接」指的是把 LangGraph v2 StreamPart（messages/custom/updates）
按到达顺序翻译为 11 类 AgentEvent 的唯一入口（§8 红线 10：其余模块不得直接
消费 StreamPart）。

- messages：只取 metadata.langgraph_node=="llm" 的 AIMessageChunk 文本/reasoning 块；
- custom：AgentEvent dump 直接校验回放；内部标记 turn/usage/agent_bind 消费后不外泄；
- updates：__interrupt__ → confirm_request ×k（D-3：ask_user 不复用本事件）；
- 取消：消费方 CancelledError/KeyboardInterrupt → 合成终止序列后**不吞取消**（重抛）。

M3（T09）子图透传（subgraphs=True，ns 即 StreamPart["ns"]）：

- ``agent_bind`` 内部标记（worker 子图 guard 发出）→ 按 ns 登记 ``ns → agent`` 映射；
- 非空 ns 的 AgentEvent 注入 ``agent`` 字段（映射缺失时保持 None）；空 ns 恒 None；
- 模式图（``suppress_subgraph_terminal=True``）下：worker 级 ``done``/``usage_summary``
  抑制（终止序列由模式 finish 聚合发出，唯一 done 契约）；``__interrupt__`` 只从
  非空 ns part 合成（spike (l)：root 与子图各发一份，root 那份跳过防重复）。
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from typing import Any

from langchain_core.messages import AIMessageChunk

from delta_agent_langgraph_shared import AgentEvent, ConfirmRequest, UsageSummary

__all__ = ["BridgeContext", "EventBridge"]

_INTERNAL_KINDS = frozenset({"turn", "usage", "agent_bind"})


class BridgeContext:
    """桥接层可变上下文（turn 追踪 + 累计用量 + 预算耗尽标记 + agent 映射）。

    M3 新增：``agent_by_ns``（子图 ns → agent 标签，agent_bind 消费产物）与
    ``suppress_subgraph_terminal``（模式图下抑制子图级终止事件，react 恒 False）。
    """

    def __init__(self, *, suppress_subgraph_terminal: bool = False) -> None:
        self.current_turn: int = 0
        self.usage = UsageSummary(input_tokens=0, output_tokens=0, cost=0.0)
        self.budget_exhausted: bool = False
        self.agent_by_ns: dict[tuple[str, ...], str] = {}
        self.suppress_subgraph_terminal = suppress_subgraph_terminal


def _split_content(chunk: AIMessageChunk) -> tuple[list[str], list[str]]:
    """把 chunk 内容拆为 (text, reasoning) 两组。"""
    texts: list[str] = []
    reasons: list[str] = []
    content = getattr(chunk, "content", None)
    if isinstance(content, str) and content:
        texts.append(content)
        return texts, reasons
    for block in getattr(chunk, "content_blocks", None) or []:
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        value = block.get("text") or block.get("reasoning") or ""
        if not value:
            continue
        if kind == "reasoning":
            reasons.append(value)
        elif kind == "text":
            texts.append(value)
    return texts, reasons


class EventBridge:
    """StreamPart → AgentEvent 无状态翻译器（上下文由 BridgeContext 持有）。"""

    @staticmethod
    async def translate(
        stream: AsyncIterator[dict[str, Any]],
        *,
        ctx: BridgeContext | None = None,
        usage_sink: Callable[[UsageSummary], None] | None = None,
    ) -> AsyncIterator[AgentEvent]:
        """按到达顺序翻译流；内部标记不外泄。"""
        context = ctx or BridgeContext()
        try:
            async for part in stream:
                kind = str(part.get("type") or "")
                data = part.get("data")
                ns = tuple(part.get("ns") or ())
                if kind == "messages":
                    async for event in EventBridge._on_messages(data, context, ns):
                        yield event
                elif kind == "custom":
                    async for event in EventBridge._on_custom(
                        data, context, usage_sink, ns
                    ):
                        yield event
                elif kind == "updates":
                    async for event in EventBridge._on_updates(data, context, ns):
                        yield event
        except (asyncio.CancelledError, KeyboardInterrupt):
            for event in EventBridge.synthesize_cancel(
                context.current_turn, context.usage
            ):
                yield event
            raise

    @staticmethod
    async def _on_messages(
        data: Any, ctx: BridgeContext, ns: tuple[str, ...]
    ) -> AsyncIterator[AgentEvent]:
        """处理 messages StreamPart：(AIMessageChunk, metadata) 元组。"""
        if not isinstance(data, tuple) or len(data) != 2:
            return
        message, metadata = data
        if not isinstance(metadata, dict):
            return
        if metadata.get("langgraph_node") != "llm":
            return
        if not isinstance(message, AIMessageChunk):
            return
        agent = ctx.agent_by_ns.get(ns) if ns else None
        texts, reasons = _split_content(message)
        for text in texts:
            yield AgentEvent(
                type="text_delta", turn=ctx.current_turn, text=text, agent=agent
            )
        for text in reasons:
            yield AgentEvent(
                type="thinking_delta", turn=ctx.current_turn, text=text, agent=agent
            )

    @staticmethod
    async def _on_custom(
        data: Any,
        ctx: BridgeContext,
        usage_sink: Callable[[UsageSummary], None] | None,
        ns: tuple[str, ...],
    ) -> AsyncIterator[AgentEvent]:
        """处理 custom StreamPart：AgentEvent dump / 内部标记。

        内部标记：turn（轮次，任意 ns 均更新 current_turn）、usage（累计，任意 ns），
        agent_bind（仅子图 ns，登记 ns→agent）。
        """
        if not isinstance(data, dict):
            return
        kind = str(data.get("type") or "")
        if kind == "turn":
            ctx.current_turn = int(data.get("turn") or ctx.current_turn)
            return
        if kind == "usage":
            raw = data.get("usage") or {}
            ctx.usage.input_tokens += int(raw.get("inputTokens") or 0)
            ctx.usage.output_tokens += int(raw.get("outputTokens") or 0)
            ctx.usage.cost += float(raw.get("cost") or 0.0)
            if usage_sink is not None:
                usage_sink(ctx.usage)
            return
        if kind == "agent_bind":
            agent = str(data.get("agent") or "")
            if agent and ns:
                ctx.agent_by_ns[ns] = agent
            return
        if kind in _INTERNAL_KINDS:
            return
        event = AgentEvent.model_validate(data)
        if event.turn is None:
            event.turn = ctx.current_turn
        if ns:
            event.agent = ctx.agent_by_ns.get(ns)
        else:
            event.agent = None  # 主图事件恒 None（红线 1 / M3）
        if event.type == "budget_warning" and float(event.used_pct or 0.0) >= 1.0:
            ctx.budget_exhausted = True
        if (
            ctx.suppress_subgraph_terminal
            and ns
            and event.type in ("done", "usage_summary")
        ):
            return  # worker 级终止事件抑制（模式 finish 聚合后唯一发出）
        yield event

    @staticmethod
    async def _on_updates(
        data: Any, ctx: BridgeContext, ns: tuple[str, ...]
    ) -> AsyncIterator[AgentEvent]:
        """处理 updates StreamPart：__interrupt__ → confirm_request ×k。

        模式图（suppress_subgraph_terminal=True）下只从非空 ns 的 part 合成
        （spike (l)：interrupt 在 root 与子图 ns 各出现一次，root 跳过防重复）。
        """
        if not isinstance(data, dict):
            return
        interrupts = data.get("__interrupt__")
        if not interrupts:
            return
        if ctx.suppress_subgraph_terminal and not ns:
            return
        agent = ctx.agent_by_ns.get(ns) if ns else None
        for interrupt in interrupts:
            value = getattr(interrupt, "value", None)
            if value is None and isinstance(interrupt, dict):
                value = interrupt.get("value")
            if not isinstance(value, dict):
                continue
            requests = list(value.get("requests") or [])
            for request in requests:
                parsed = ConfirmRequest.model_validate(request)
                if parsed.tool == "ask_user":  # D-3：不复用 confirm_request
                    continue
                yield AgentEvent(
                    type="confirm_request",
                    turn=ctx.current_turn,
                    request=parsed,
                    agent=agent,
                )

    @staticmethod
    def synthesize_cancel(
        turn: int, usage: UsageSummary | None = None
    ) -> list[AgentEvent]:
        """取消终止序列：text_delta → usage_summary → done（不吞取消由调用方重抛）。"""
        effective = usage or UsageSummary(input_tokens=0, output_tokens=0, cost=0.0)
        return [
            AgentEvent(type="text_delta", turn=turn, text="运行已被用户取消"),
            AgentEvent(type="usage_summary", turn=turn, usage=effective),
            AgentEvent(type="done", turn=turn, usage=effective),
        ]
