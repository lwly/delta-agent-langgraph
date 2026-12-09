"""统一事件模型（pydantic v2）。

本模块的「事件」指的是引擎 → CLI/host 的 ``AgentEvent`` 与 Provider → 引擎的
``StreamEvent`` 两级协议，不是日志或内部调试信号。``AgentEvent.type`` 严格锁定
11 个字面量，字段（含 ``ms``）与旧版 ``delta_agent_shared/events.py`` 逐一相同，
**禁止私加事件类型**（新增先回写设计文档 §2.6）。

M3（T09）唯一协议变更：``AgentEvent`` 新增**可选字段** ``agent``（缺省 None）。
主图事件恒为 None（序列化与 M1/M2 完全兼容）；子图事件由桥接层按 ``ns → agent``
映射注入（如 ``plan-execute:1``），节点内不得自行填 ``agent``。

序列化统一 ``model_dump(by_alias=True)``（camelCase 别名），旧版事件快照须逐字段一致。
"""

from __future__ import annotations

from typing import Literal

from .types import AgentError, CamelModel, ConfirmRequest, ToolCall, ToolResult, UsageSummary


class StreamEvent(CamelModel):
    """Provider 流式归一化事件（厂商 SSE → 统一形态，T02 消费/产出）。"""

    type: Literal[
        "text_delta",
        "thinking_delta",
        "tool_call_delta",
        "tool_call_done",
        "usage",
        "done",
        "error",
    ]
    text: str | None = None
    index: int | None = None
    id: str | None = None
    name: str | None = None
    args_delta: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    message: str | None = None
    retriable: bool | None = None


class AgentEvent(CamelModel):
    """引擎 → CLI/host 事件（M1/M2 完整 11 类；字段口径与旧版完全一致）。"""

    type: Literal[
        "text_delta",
        "thinking_delta",
        "tool_call_start",
        "tool_result",
        "confirm_request",
        "budget_warning",
        "compact_start",
        "compact_done",
        "usage_summary",
        "error",
        "done",
    ]
    turn: int | None = None
    text: str | None = None
    call: ToolCall | None = None
    result: ToolResult | None = None
    ms: int | None = None
    request: ConfirmRequest | None = None
    used_pct: float | None = None
    before_tokens: int | None = None
    after_tokens: int | None = None
    usage: UsageSummary | None = None
    error: AgentError | None = None
    # M3 新增（可选，缺省 None）：子图事件携带的 agent 标签（plan-execute:1 等）；
    # 主图事件恒 None，缺省序列化与旧版逐字段一致。
    agent: str | None = None
