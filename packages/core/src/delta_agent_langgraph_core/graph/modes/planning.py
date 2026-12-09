"""模式子图共享规划底座（T09-3）：规划指令、计划解析、拓扑分层、检查者判定。

本模块的「计划」指的是 Planner/编排器产出的节点拆解 DAG（落 tasks 表），
**不是** todo_write 的临时待办；「检查者」指的是 Multi-Agent 收口前的审阅调用，
不是权限网关。

平移对齐旧版 ``delta_agent_core/engine/planning.py`` / ``multi_agent.py``：
``PLANNER_INSTRUCTION`` / ``CHECKER_INSTRUCTION`` 逐字一致；宽松 JSON 提取；
序号依赖解析（越界/自引用忽略）；解析失败回退单节点（fallback=False 时返回空，
检查者新计划路径）；Kahn 拓扑分层（成环返回 None）；verdict 宽松判定
（``"fail"`` 或「未通过」判 fail，否则 pass）。

**有意偏离（A5-3）**：不复刻旧版 NodeRunner 竞争领取/租约/心跳——并行调度改由
LangGraph ``Send`` 按拓扑层派发（plan_execute.py / multi_agent.py 消费本模块）。
"""

from __future__ import annotations

import json
import uuid
from collections import defaultdict
from typing import Any

from .state import PlanItem

__all__ = [
    "CHECKER_INSTRUCTION",
    "DEFAULT_MAX_NODES",
    "PLANNER_INSTRUCTION",
    "build_plan_items",
    "checker_message_text",
    "node_prompt",
    "parse_plan_json",
    "topo_layers",
    "verdict_of",
]

PLANNER_INSTRUCTION = """
[系统] 当前为规划阶段。请把上面的整体任务拆解为若干可独立执行的小节点，
只输出一个 JSON 数组（不要输出任何其他文字），格式：
[{"title": "节点标题", "detail": "节点要做的具体事情", "depends_on": [前置节点序号]}]
序号从 0 开始；depends_on 引用前置节点的序号，无依赖则为 []。
节点要完整覆盖整体任务，粒度以一次 LLM 会话可完成为宜。
"""

CHECKER_INSTRUCTION = """
[系统] 当前为检查阶段。请审阅上述节点执行结果是否达成整体任务，只输出 JSON
（不要输出任何其他文字）：
- 全部达成：{"verdict": "pass"}
- 存在未达成、需要返工或补充执行的部分：
  {"verdict": "fail", "plan": [{"title": "...", "detail": "...", "depends_on": []}]}
判定要严格：目标未完成、结果与节点描述不符均算 fail；plan 数组描述需要执行的
返工/补充节点（格式与规划阶段一致）。
"""

#: 默认节点数上限（防 Planner 失控输出，对齐旧版）
DEFAULT_MAX_NODES = 8

#: Multi-Agent 检查者闭环轮数上限（对齐旧版 review_rounds=1）
REVIEW_ROUNDS = 1


def parse_plan_json(text: str) -> list[dict[str, Any]]:
    """宽松提取 Planner/检查者输出的 JSON 节点数组（失败返回空列表）。"""
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end <= start:
        return []
    try:
        raw = json.loads(text[start : end + 1])
    except ValueError:
        return []
    if not isinstance(raw, list):
        return []
    return [
        item for item in raw if isinstance(item, dict) and str(item.get("title", "")).strip()
    ]


def build_plan_items(
    plan_text: str,
    fallback_text: str,
    *,
    max_nodes: int = DEFAULT_MAX_NODES,
    fallback: bool = True,
    agent_prefix: str = "",
) -> list[PlanItem]:
    """把规划输出解析为 PlanItem 列表；``fallback=True`` 时解析失败回退单节点
    （fallback_text 即整体任务），``False``（检查者新计划路径）解析为空即返回空。

    序号依赖解析为节点 id；越界/自引用依赖忽略。
    ``agent_prefix`` 非空时节点 agent 标签为 ``{prefix}:{seq}``（seq 1-based，
    对齐旧版 worker_prefix 展示口径）。
    """
    items = parse_plan_json(plan_text)[:max_nodes]
    if not items:
        if not fallback:
            return []
        title = fallback_text.strip().replace("\n", " ")[:40] or "执行任务"
        items = [{"title": title, "detail": fallback_text, "depends_on": []}]
    nodes = [
        PlanItem(
            id=str(uuid.uuid4()),
            seq=index + 1,
            title=str(item.get("title", "")).strip(),
            detail=str(item.get("detail", "")),
        )
        for index, item in enumerate(items)
    ]
    for index, item in enumerate(items):
        for dep in item.get("depends_on") or []:
            if isinstance(dep, int) and 0 <= dep < len(nodes) and dep != index:
                nodes[index].depends_on.append(nodes[dep].id)
    if agent_prefix:
        for node in nodes:
            node.agent = f"{agent_prefix}:{node.seq}"
    return nodes


def topo_layers(nodes: list[PlanItem]) -> list[list[PlanItem]] | None:
    """Kahn 拓扑分层（稳定序：同层保持 seq 序）；成环返回 None。"""
    by_id = {n.id: n for n in nodes}
    indeg = {n.id: 0 for n in nodes}
    dependents: dict[str, list[str]] = defaultdict(list)
    for n in nodes:
        for d in n.depends_on:
            if d in by_id:
                indeg[n.id] += 1
                dependents[d].append(n.id)
    frontier = [n for n in nodes if indeg[n.id] == 0]
    layers: list[list[PlanItem]] = []
    processed = 0
    while frontier:
        layers.append(frontier)
        processed += len(frontier)
        nxt: list[PlanItem] = []
        for n in frontier:
            for m in dependents[n.id]:
                indeg[m] -= 1
                if indeg[m] == 0:
                    nxt.append(by_id[m])
        frontier = nxt
    if processed != len(nodes):
        return None
    return layers


def node_prompt(
    item: PlanItem,
    overall: str,
    results_by_id: dict[str, str],
    title_by_id: dict[str, str],
) -> str:
    """构造节点任务提示词（格式逐字对齐旧版 NodeRunner.node_prompt）。"""
    lines = [f"整体任务：{overall}", "", f"节点任务：{item.title}"]
    if item.detail:
        lines.append(item.detail)
    dep_results = [
        (dep, results_by_id[dep]) for dep in item.depends_on if dep in results_by_id
    ]
    if dep_results:
        lines.append("")
        lines.append("前序节点结果：")
        for dep, result in dep_results:
            lines.append(f"- {title_by_id.get(dep, dep)}：{result}")
    return "\n".join(lines)


def verdict_of(text: str) -> str:
    """宽松判定检查者结论：含 "fail" 或「未通过」判 fail，否则 pass（逐字对齐旧版）。"""
    lowered = text.lower()
    if '"fail"' in lowered or "未通过" in text:
        return "fail"
    return "pass"


def checker_message_text(
    nodes: list[dict[str, Any]], overall: str
) -> str:
    """构造检查者审阅消息（``[status] title：body`` 逐节点，逐字对齐旧版）。

    Args:
        nodes: tasks 表行 dump 列表（status/title/result/error 字段）。
        overall: 整体任务文本。
    """
    lines = [f"整体任务：{overall}", "", "各节点执行结果："]
    for n in nodes:
        status = str(n.get("status") or "queued")
        if status == "completed":
            body = str(n.get("result") or "")
        elif status == "failed":
            body = f"失败：{n.get('error') or 'unknown'}"
        else:
            body = status
        lines.append(f"- [{status}] {n.get('title', '')}：{body}")
    lines.append(CHECKER_INSTRUCTION)
    return "\n".join(lines)
