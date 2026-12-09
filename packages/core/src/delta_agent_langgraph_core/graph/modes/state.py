"""模式子图 state schema（ModeState / WorkerInput / PlanItem / NodeOutcome，T09）。

本模块的「模式子图状态」指的是模式图父级（ModeState）与 worker 入参（WorkerInput）
的可序列化通道集合，不是 MVP ReAct 图的 AgentState（两者经独立 schema 隔离）。

通道纪律（§8 红线 4 / A1.4，验收重点）：

- ``node_results`` 是**唯一**带 reducer 的并行写通道（``operator.add``）；
  并行 worker 分支只写它（wrapper 归集 NodeOutcome），无 ``InvalidUpdateError``；
- ``messages`` 用 ``add_messages``，模式级节点（planner/checker/finish）写；
- ``mode_usage`` 为 LastValue 累计通道（无 reducer）：planner/checker 逐次读改写
  （同一 super-step 单写者），承载模式级 LLM 调用（规划/检查）用量，finish 聚合
  时与 node_results 求和得出**全量 usage**（裁决-2，对齐旧版 hydrate 预算重建）；
- 其余 LastValue 通道遵守「同一 super-step 单写者」：plan_text（planner）、
  plan_items / layer（dispatch）、pending（dispatch/collect）、verdict /
  rework_rounds（checker）、usage_totals（finish）、stop_*（dispatch/collect/
  planner 失败路径——不同 super-step，无冲突）；permission 仅运行输入写入。

worker 实现为**预案形态**（spike (m) 证伪主案 output 投影后启用，A5-4）：
wrapper 节点 ``ainvoke`` 七节点 ReAct 编译子图 + 手动确定性
``checkpoint_ns = worker:{agent}:{nonce}``；nonce 由派发节点生成并嵌入 Send 载荷
（载荷随中断任务存检查点，resume 原样重放 → 恢复可达）。worker 对
plan/needs_input/todos 等的写入全部留在子图检查点命名空间，经 NodeOutcome
归集后**只有** ``node_results`` 到达父图。
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph.message import add_messages

from delta_agent_langgraph_shared.types import CamelModel

from ...tools.permissions import PermissionState

__all__ = [
    "ModeState",
    "NodeOutcome",
    "PlanItem",
    "WorkerInput",
    "initial_mode_state",
]


class PlanItem(CamelModel):
    """计划节点（planner/编排器拆解产物；dispatch 落库为 tasks 行）。

    ``depends_on`` 存前序节点 id；``agent`` 为 worker 标签（plan-execute:{seq}）。
    """

    id: str
    seq: int
    title: str
    detail: str = ""
    depends_on: list[str] = []
    agent: str = ""


class NodeOutcome(CamelModel):
    """worker 执行结果（wrapper 归集，经 node_results reducer 合并到父图）。"""

    node_id: str
    seq: int
    status: str  # "completed" | "failed"
    report: str = ""
    usage_delta: dict[str, Any] = {}  # UsageSummary dump（camelCase）
    error: str | None = None


class ModeState(TypedDict):
    """模式图父级 schema（Plan-Execute / Multi-Agent 共用）。

    本模块的「模式子图」指的是编排图，不是多引擎；通道纪律见模块 docstring。
    """

    messages: Annotated[list[AnyMessage], add_messages]
    input_text: str
    permission: PermissionState
    plan_text: str
    plan_items: list[dict[str, Any]]
    node_results: Annotated[list[dict[str, Any]], operator.add]
    mode_usage: dict[str, Any]
    layer: int
    pending: list[str]
    verdict: str
    rework_rounds: int
    usage_totals: dict[str, Any]
    stop_reason: str
    stop_note: str
    stop_error: dict[str, Any] | None


class WorkerInput(TypedDict):
    """worker wrapper 入参（Send 载荷；随中断任务存检查点，resume 原样重放）。"""

    item: dict[str, Any]  # PlanItem dump
    agent: str  # agent 标签（plan-execute:1 / multi-agent:2）
    nonce: str  # 派发批次盐（checkpoint_ns 确定性成分）
    task_text: str  # 节点提示词（node_prompt 产物）
    permission: PermissionState


def initial_mode_state(
    text: str,
    *,
    history: list[AnyMessage] | None = None,
    permission: PermissionState | None = None,
) -> dict[str, Any]:
    """构造模式图一次新运行的初始 state。"""
    return {
        "messages": [*(history or []), HumanMessage(content=text)],
        "input_text": text,
        "permission": permission
        or {"mode": "default", "yolo_armed": False, "allowlist": []},
        "plan_text": "",
        "plan_items": [],
        "node_results": [],
        "mode_usage": {},
        "layer": 0,
        "pending": [],
        "verdict": "",
        "rework_rounds": 0,
        "usage_totals": {},
        "stop_reason": "",
        "stop_note": "",
        "stop_error": None,
    }
