"""ReAct 状态图 schema：AgentState 13 通道 + permission + in_flight（§2.2）。

本模块的「状态」指的是 LangGraph 图在各节点间流转的可序列化通道集合，
不是运行时对象（模型实例、asyncio.Lock、ToolContext 等经闭包注入，禁止入 state，§8 红线 4）。

D-1：`in_flight` 携带 llm_call_id / llm_settled / tool_call_ids 三个幂等键，
用于断点续跑时跳过已结算的模型调用与已落库的工具副作用。
D-2：`permission` 入 state 随检查点恢复，resume 参数不再覆盖权限口径。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph.message import add_messages

from delta_agent_langgraph_shared import AgentError

from ..tools.base import ToolPlan
from ..tools.permissions import PermissionState

__all__ = [
    "AgentState",
    "BudgetState",
    "InFlightState",
    "PermissionState",
    "RunLimits",
    "ToolPlan",
    "initial_state",
]


class BudgetState(TypedDict, total=False):
    """运行时预算镜像（随检查点恢复）。"""

    input_tokens: int
    output_tokens: int
    cost: float
    warned: bool


class InFlightState(TypedDict, total=False):
    """在途调用标记与幂等键（D-1）。

    llm_call_id 标记当前在途模型调用；llm_settled=True 表示用量已落库，恢复时跳过重调；
    tool_call_ids 列出已落库的工具结果 id，恢复时回放而非重跑副作用。
    """

    llm_call_id: str | None
    llm_settled: bool
    tool_call_ids: list[str]


class AgentState(TypedDict):
    """图状态（13 通道 + permission + in_flight + agent）。

    只有 messages 使用 add_messages reducer；其余通道同一 super-step 单节点写入，
    默认 LastValue 即可（§8 红线 4）。``agent`` 为 M3 新增：仅运行输入写入
    （worker 子图入参），无节点写它，不破坏单写者纪律。
    """

    messages: Annotated[list[AnyMessage], add_messages]
    turn: int
    budget: BudgetState
    plan: list[ToolPlan]
    needs_input: bool
    stop_reason: str
    stop_note: str
    stop_error: dict[str, Any] | None
    heals: int
    todos: list[dict[str, str]]
    summary: str
    summary_upto: int
    permission: PermissionState
    in_flight: InFlightState
    agent: str


@dataclass
class RunLimits:
    """运行期限制：闭包注入，不入 state（§2.2）。"""

    max_turns: int = 50
    token_budget: int = 200_000
    cost_budget: float = 5.0
    warn_pct: float = 0.8
    heal_retries: int = 2
    window_tokens: int = 128_000
    trigger_pct: float = 0.8
    target_pct: float = 0.55
    keep_recent_turns: int = 6
    session_id: str = "default"
    project_id: str = "default"
    project_root: Path = field(default_factory=Path.cwd)
    model_name: str = ""


def initial_state(
    text: str,
    *,
    session_id: str = "default",
    project_id: str = "default",
    permission: PermissionState | None = None,
    history: list[AnyMessage] | None = None,
    todos: list[dict[str, str]] | None = None,
    agent: str = "",
) -> AgentState:
    """构造一次新运行的初始 state。

    Args:
        text: 本轮用户输入（追加为最后一条 HumanMessage）。
        session_id: 会话 id（仅用于工具上下文，不入 state 独立通道）。
        project_id: 项目 id。
        permission: 权限状态；缺省 default/yolo 未武装/空白名单。
        history: 已 hydrate 的历史消息（T05 提供）。
        todos: 初始待办清单。
        agent: M3 worker 子图 agent 标签（plan-execute:1 等；主图运行恒空串）。
    """
    del session_id, project_id
    return {
        "messages": [*(history or []), HumanMessage(content=text)],
        "turn": 0,
        "budget": {"input_tokens": 0, "output_tokens": 0, "cost": 0.0, "warned": False},
        "plan": [],
        "needs_input": False,
        "stop_reason": "",
        "stop_note": "",
        "stop_error": None,
        "heals": 0,
        "todos": list(todos or []),
        "summary": "",
        "summary_upto": 0,
        "permission": permission
        or {"mode": "default", "yolo_armed": False, "allowlist": []},
        "in_flight": {"llm_call_id": None, "llm_settled": False, "tool_call_ids": []},
        "agent": agent,
    }


def error_payload(message: str, *, retriable: bool = False, fatal: bool = False) -> dict[str, Any]:
    """构造 stop_error 通道值（AgentError dump，字段对齐旧版）。"""
    return AgentError(message=message, retriable=retriable, fatal=fatal).model_dump(by_alias=True)


def stop_reason_of(state: AgentState) -> Literal["", "budget", "max_turns", "provider_error"]:
    """读取当前 stop_reason（类型收窄助手）。"""
    return state.get("stop_reason", "")  # type: ignore[return-value]
