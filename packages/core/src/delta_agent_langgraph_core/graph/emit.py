"""节点侧 custom 事件封装：AgentEvent 与内部标记（§2.6，§8 红线 1）。

本模块的「发射」指的是节点通过 LangGraph ``get_stream_writer()`` 向 custom 通道
写入 JSON 可序列化字典，不是直接 yield AgentEvent（后者由 EventBridge 统一翻译）。

内部标记（``{"type":"turn"}`` / ``{"type":"usage"}``）只在 custom 通道流转，
由 EventBridge 消费后**不得**泄漏为 AgentEvent（§8 红线 1）。
"""

from __future__ import annotations

from typing import Any

from langgraph.config import get_stream_writer

from delta_agent_langgraph_shared import AgentEvent, Usage

__all__ = ["emit", "emit_agent_bind", "emit_kind", "emit_turn", "emit_usage"]


def _writer() -> Any | None:
    """取当前图内 custom 写入器；图外调用返回 None（单测可直接调节点函数）。"""
    try:
        return get_stream_writer()
    except Exception:  # noqa: BLE001 - 无流上下文时退化为静默
        return None


def emit(event: AgentEvent) -> None:
    """发射一条 AgentEvent（camelCase dump）。"""
    writer = _writer()
    if writer is not None:
        writer(event.model_dump(by_alias=True))


def emit_kind(kind: str, **fields: Any) -> None:
    """按 type 字面量构造并发射 AgentEvent（调用方保证 kind 在 11 类内）。"""
    emit(AgentEvent(type=kind, **fields))  # type: ignore[arg-type]


def emit_turn(turn: int) -> None:
    """发射内部轮次标记（非 AgentEvent，桥接层维护 current_turn）。"""
    writer = _writer()
    if writer is not None:
        writer({"type": "turn", "turn": turn})


def emit_agent_bind(agent: str) -> None:
    """发射内部 agent 绑定标记（M3/T09）。

    仅 worker 子图（guard 节点，``state["agent"]`` 非空时）发射：
    ``{"type": "agent_bind", "agent": <agent 标签>}``。桥接层按当前子图 ns 登记
    ``ns → agent`` 映射，消费后不泄漏为 AgentEvent（§8 红线 1）。
    """
    writer = _writer()
    if writer is not None:
        writer({"type": "agent_bind", "agent": agent})


def emit_usage(turn: int, usage: Usage) -> None:
    """发射内部 usage 入账标记（非 AgentEvent，桥接层落 usage 表）。"""
    writer = _writer()
    if writer is not None:
        writer(
            {
                "type": "usage",
                "turn": turn,
                "usage": usage.model_dump(by_alias=True),
            }
        )
