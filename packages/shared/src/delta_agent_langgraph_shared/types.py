"""跨包基础类型（pydantic v2）。

本模块的「类型」指的是 CLI / core / host 三方共用的协议数据结构（消息、工具调用、
用量、运行上下文等），不是 core 内部的领域模型（ProviderConfig、AgentTool 等属 core）。

字段语义与旧版 ``delta_agent_shared/types.py`` 逐一对应；序列化统一
``model_dump(by_alias=True)``，别名为 camelCase。
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel

EngineMode = Literal["react", "plan_execute", "multi_agent"]
"""执行模式。外部 CLI 传参可用 react / plan-execute / multi-agent（入口层转换）。"""

SessionKind = Literal["interactive", "headless", "cron"]
"""会话种类：交互式 REPL / headless 单发 / 定时任务。"""


class CamelModel(BaseModel):
    """统一序列化基类：camelCase 别名 + 允许按字段名填充。"""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class ToolCall(CamelModel):
    """一次工具调用请求。``arguments`` 为原始 JSON 字符串。"""

    id: str
    name: str
    arguments: str


class ToolResult(CamelModel):
    """工具执行结果。``output`` 即回喂模型的 Observation 文本。"""

    call_id: str
    ok: bool
    output: str
    error: str | None = None


class Message(CamelModel):
    """一条会话消息（业务库 messages 表形态）。

    ``tool_calls`` / ``tool_call_id`` 为可选扩展位，供引擎 Observation 回喂使用。
    """

    role: str
    content: str
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None


class Usage(CamelModel):
    """单次 LLM 调用用量。"""

    input_tokens: int
    output_tokens: int
    cost_usd: float | None = None


class UsageSummary(CamelModel):
    """会话级累计用量（done / usage_summary 事件载荷）。"""

    input_tokens: int
    output_tokens: int
    cost: float


class RunContext(CamelModel):
    """一次引擎运行的上下文标识与上限。"""

    session_id: str
    project_id: str
    mode: EngineMode
    max_turns: int = 50


class ToolSpec(CamelModel):
    """工具声明，供 Provider tools 参数序列化。"""

    name: str
    description: str
    parameters: dict[str, Any]


class GenParams(CamelModel):
    """生成参数（maxTokens / temperature 的归一化）。"""

    max_tokens: int | None = None
    temperature: float | None = None


class ModelInfo(CamelModel):
    """Provider 可用模型描述（list_models / 连通性测试消费）。"""

    id: str
    display_name: str | None = None
    context_window: int | None = None


class AgentError(CamelModel):
    """事件载荷中的错误描述（结构化数据模型，不是可抛异常，见 errors.py）。"""

    message: str
    retriable: bool = False
    fatal: bool = False


class ConfirmRequest(CamelModel):
    """确认请求载荷（id / tool / args / reason 四字段，M1/M2 口径）。"""

    id: str
    tool: str
    args: dict[str, Any]
    reason: str
