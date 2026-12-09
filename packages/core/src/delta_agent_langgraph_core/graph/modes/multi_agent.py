"""Multi-Agent 模式子图：编排器 / Send 并行 Worker / 检查者闭环（T09-4）。

本模块的「检查者」指的是 Multi-Agent 收口前的审阅调用（verdict pass/fail），
不是权限网关；「Worker」指的是 Send 并行派发的 wrapper 执行单元（预案形态，
见 modes/state.py），不是旧版进程内 Worker Pool 竞争领取协程（**有意偏离**）。

流程（对齐 A4.2）：orchestrator（拆解 JSON）→ dispatch（落库 + 环检测，
cycle 文案「任务拆解失败，终止」）→ Send×N（multi-agent:1..N）→ checker：
- verdict pass / 检查者调用失败（不否定已完成执行）/ 轮次用尽 → 收口；
  收口仍有 failed → cancel_blocked + error（退出码 2）；
- fail 且 ``rework_rounds < review_rounds(=1)`` → failed 重排 queued + 追加
  检查者新计划节点 → 第 2 轮 Send（agent 标签 seq 连续递增）；
- 判 fail 但既无失败节点也无新计划 → 终止。

事件契约与 T09-3 一致：worker 级 done/usage_summary 抑制，唯一 mode 级 done。
"""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from ...prompts import PromptAssembler
from ...session.tasks import PlanTaskStore
from ..state import RunLimits
from .plan_execute import (
    make_checker_node,
    make_collect_node,
    make_dispatch_node,
    make_mode_finish_node,
    make_orchestrator_node,
    make_send_router,
    make_worker_node,
)
from .state import ModeState

__all__ = ["build_multi_agent_graph"]


def build_multi_agent_graph(
    *,
    model: BaseChatModel,
    limits: RunLimits,
    assembler: PromptAssembler,
    tasks: PlanTaskStore,
    react_compiled: Any,
    checkpointer: BaseCheckpointSaver | None = None,
    review_rounds: int = 1,
) -> Any:
    """编译 Multi-Agent 模式图（orchestrator → dispatch → Send×worker → checker 闭环）。"""
    graph = StateGraph(ModeState)
    graph.add_node(
        "orchestrator",
        make_orchestrator_node(model, assembler, limits, mode="multi_agent"),
    )
    graph.add_node(
        "dispatch",
        make_dispatch_node(
            tasks, limits, agent_prefix="multi-agent", cycle_note="任务拆解失败，终止"
        ),
    )
    graph.add_node("worker", make_worker_node(react_compiled))
    # 裁决-1：multi_agent 的 collect 不因 node_failed 提前 stop——failed 交
    # checker 裁决（verdict fail → 返工第二轮 Send；轮次用尽 → 收口 error）。
    graph.add_node(
        "collect", make_collect_node(tasks, limits, stop_on_failure=False)
    )
    graph.add_node(
        "checker",
        make_checker_node(
            model,
            assembler,
            limits,
            tasks,
            agent_prefix="multi-agent",
            review_rounds=review_rounds,
        ),
    )
    graph.add_node("finish", make_mode_finish_node())

    graph.add_edge(START, "orchestrator")
    graph.add_edge("orchestrator", "dispatch")
    graph.add_edge("worker", "collect")
    # dispatch / collect / checker 出边均为条件边：worker Send 列表或收口节点
    #（collect 收口走 checker 审阅，checker 收口走 finish），不用 Command(goto)。
    graph.add_conditional_edges(
        "dispatch",
        make_send_router(terminal="finish", agent_prefix="multi-agent"),
        ["worker", "finish"],
    )
    graph.add_conditional_edges(
        "collect",
        make_send_router(terminal="checker", agent_prefix="multi-agent"),
        ["worker", "checker"],
    )
    graph.add_conditional_edges(
        "checker",
        make_send_router(terminal="finish", agent_prefix="multi-agent"),
        ["worker", "finish"],
    )
    graph.add_edge("finish", END)
    return graph.compile(checkpointer=checkpointer)
