"""compact 节点：自研压缩的事件发射与状态写入。

本模块的「压缩」指的是把确定性摘要写入 ``summary`` + ``summary_upto`` 两个图状态通道，
不是删除 ``messages``（该通道由 add_messages 只追加），也不是调用 LLM 生成摘要。

事件口径与旧版 ``engine/react.py`` 完全一致：
``compact_start(turn, before_tokens)`` → ``compact_done(turn, after_tokens, text=summary)``；
仅在真正触发压缩时发射，且载荷逐字段来自 ``AgentEvent.model_dump(by_alias=True)``。
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from delta_agent_langgraph_shared import AgentEvent, Message, ToolCall

from ...context.compressor import ContextCompressor

EventEmitter = Callable[[AgentEvent], None]


class CompactState(TypedDict, total=False):
    """compact 节点所需的最小 state 投影（避免 T12 依赖 T04 的完整 AgentState）。"""

    messages: list[Any]
    turn: int
    summary: str
    summary_upto: int


def _content_text(content: Any) -> str:
    """把 BaseMessage.content 的 str / content_blocks 形态归一为纯文本。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
            elif isinstance(block, dict) and isinstance(block.get("reasoning"), str):
                parts.append(block["reasoning"])
        return "\n".join(parts)
    return str(content)


def _to_shared(message: Any) -> Message:
    """LangChain BaseMessage 或 shared.Message → shared.Message。"""
    if isinstance(message, Message):
        return message
    if not isinstance(message, BaseMessage):
        raise TypeError(f"不支持的消息类型：{type(message).__name__}")

    if isinstance(message, HumanMessage):
        role = "user"
    elif isinstance(message, AIMessage):
        role = "assistant"
    elif isinstance(message, ToolMessage):
        role = "tool"
    else:
        role = "system"

    tool_calls: list[ToolCall] = []
    for call in getattr(message, "tool_calls", None) or []:
        if isinstance(call, dict):
            arguments = call.get("args")
            arguments_text = (
                arguments
                if isinstance(arguments, str)
                else json.dumps(arguments if arguments is not None else {}, ensure_ascii=False)
            )
            tool_calls.append(
                ToolCall(
                    id=str(call.get("id") or ""),
                    name=str(call.get("name") or ""),
                    arguments=arguments_text,
                )
            )
    return Message(
        role=role,
        content=_content_text(message.content),
        tool_calls=tool_calls or None,
        tool_call_id=getattr(message, "tool_call_id", None),
    )


def _writer() -> Callable[[dict[str, Any]], None] | None:
    """在图内取 custom 流写入器；图外调用返回 None。"""
    try:
        from langgraph.config import get_stream_writer

        return get_stream_writer()
    except Exception:  # noqa: BLE001 - 图外/无流上下文时退化为无发射器
        return None


async def run_compaction(
    state: CompactState,
    compressor: ContextCompressor | None = None,
    emit: EventEmitter | None = None,
) -> dict[str, Any]:
    """执行压缩并返回需写入 state 的通道增量（不修改 messages）。

    Args:
        state: 含 messages/turn 的图状态投影。
        compressor: 压缩器；缺省使用默认 128k/80%/55%/6 轮配置。
        emit: AgentEvent 发射回调；缺省在图内通过 custom 流发射。

    Returns:
        触发时返回 ``{"summary": ..., "summary_upto": ...}``；否则空 dict。
    """
    engine = compressor or ContextCompressor()
    messages = [_to_shared(message) for message in state.get("messages", [])]
    turn = int(state.get("turn", 0))
    result = await engine.maybe_compact(messages, turn=turn)
    if not result.triggered:
        return {}

    emitter = emit
    if emitter is None:
        writer = _writer()
        if writer is not None:
            emitter = lambda event: writer(event.model_dump(by_alias=True))  # noqa: E731

    if emitter is not None:
        emitter(
            AgentEvent(
                type="compact_start", turn=turn, before_tokens=result.before_tokens
            )
        )
        emitter(
            AgentEvent(
                type="compact_done",
                turn=turn,
                after_tokens=result.after_tokens,
                text=result.summary,
            )
        )
    return {"summary": result.summary, "summary_upto": result.summary_upto}


async def compact_node(state: CompactState) -> dict[str, Any]:
    """LangGraph 节点：调用自研压缩器并发射 compact_* 事件。"""
    return await run_compaction(state)
