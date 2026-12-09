"""graph.modes —— 模式子图（Plan-Execute / Multi-Agent）。

本模块的「模式子图」指的是以 MVP 七节点 ReAct 图为 worker 执行单元的
LangGraph 编排图（planner/orchestrator → Send 并行派发 → collect/checker → finish），
**不是**多个独立引擎（MVP 图完全复用、不复制不改边），也不是旧版进程内
Worker Pool（调度有意偏离旧版 claim/租约/心跳，改为 LangGraph ``Send`` 原生并行，
A5-3 已裁决）。
"""

from .planning import (
    CHECKER_INSTRUCTION,
    DEFAULT_MAX_NODES,
    PLANNER_INSTRUCTION,
    build_plan_items,
    parse_plan_json,
    topo_layers,
    verdict_of,
)
from .state import (
    ModeState,
    NodeOutcome,
    PlanItem,
    WorkerInput,
    initial_mode_state,
)

__all__ = [
    "CHECKER_INSTRUCTION",
    "DEFAULT_MAX_NODES",
    "PLANNER_INSTRUCTION",
    "ModeState",
    "NodeOutcome",
    "PlanItem",
    "WorkerInput",
    "build_plan_items",
    "initial_mode_state",
    "parse_plan_json",
    "topo_layers",
    "verdict_of",
]
