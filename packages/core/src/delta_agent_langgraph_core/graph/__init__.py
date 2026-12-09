"""graph —— LangGraph 状态图及节点。

本模块的「图」指的是 ReAct 循环的状态图（节点 + 条件边 + 检查点），
不是类图/时序图等 UML 概念。
"""

from .bridge import BridgeContext, EventBridge
from .builder import build_react_graph
from .state import (
    AgentState,
    BudgetState,
    InFlightState,
    PermissionState,
    RunLimits,
    initial_state,
)

__all__ = [
    "AgentState",
    "BridgeContext",
    "BudgetState",
    "EventBridge",
    "InFlightState",
    "PermissionState",
    "RunLimits",
    "build_react_graph",
    "initial_state",
]

# 说明：模式子图（graph.modes）不进本包顶层导出——factory 依赖 session.tasks，
# 而 session.service 顶层导入本包，顶层再导出 modes 会造成导入环（T09）。
# 使用方直接 ``from delta_agent_langgraph_core.graph.modes.factory import
# build_mode_graph``。
