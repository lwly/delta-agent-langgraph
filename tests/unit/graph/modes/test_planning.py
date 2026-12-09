"""规划底座（T09-3）：计划解析 / 拓扑分层 / 节点提示词 / verdict 判定。"""

from __future__ import annotations

from delta_agent_langgraph_core.graph.modes.planning import (
    CHECKER_INSTRUCTION,
    PLANNER_INSTRUCTION,
    build_plan_items,
    checker_message_text,
    node_prompt,
    parse_plan_json,
    topo_layers,
    verdict_of,
)


def test_parse_plan_json_lenient_extraction() -> None:
    """宽松提取：数组前后有噪声文本也能解析；非 dict 项过滤。"""
    text = '前置说明 [ {"title": "甲", "detail": "", "depends_on": []}, "junk" ] 后置'
    items = parse_plan_json(text)
    assert len(items) == 1
    assert items[0]["title"] == "甲"


def test_parse_plan_json_invalid_returns_empty() -> None:
    """无数组 / 非法 JSON / 非数组 JSON → 空列表。"""
    assert parse_plan_json("完全没有数组") == []
    assert parse_plan_json("[{broken") == []
    assert parse_plan_json('{"not": "array"}') == []


def test_build_plan_items_fallback_single_node() -> None:
    """解析失败 + fallback=True → 单节点回退（整体任务文本）。"""
    items = build_plan_items("no json here", "读取 note.txt 并汇总")
    assert len(items) == 1
    assert items[0].seq == 1
    assert "读取 note.txt" in items[0].title or items[0].detail == "读取 note.txt 并汇总"


def test_build_plan_items_no_fallback_returns_empty() -> None:
    """fallback=False（检查者新计划路径）解析失败 → 空。"""
    assert build_plan_items("garbage", "", fallback=False) == []


def test_build_plan_items_deps_and_agent_labels() -> None:
    """序号依赖转 id（越界/自引用忽略）；agent 标签 {prefix}:{seq}。"""
    plan = (
        '[{"title": "A", "detail": "", "depends_on": []},'
        ' {"title": "B", "detail": "", "depends_on": [0, 1, 99]},'
        ' {"title": "C", "detail": "", "depends_on": [1]}]'
    )
    items = build_plan_items(plan, "", agent_prefix="plan-execute")
    assert [item.seq for item in items] == [1, 2, 3]
    a, b, c = items
    assert b.depends_on == [a.id]  # 自引用 1 与越界 99 被忽略
    assert c.depends_on == [b.id]
    assert [item.agent for item in items] == [
        "plan-execute:1",
        "plan-execute:2",
        "plan-execute:3",
    ]


def test_topo_layers_chain_and_parallel() -> None:
    """并行（同层 2 个，保持 seq 序）+ 链状收口（第 2 层 1 个）。"""
    plan = (
        '[{"title": "A", "detail": "", "depends_on": []},'
        ' {"title": "B", "detail": "", "depends_on": []},'
        ' {"title": "C", "detail": "", "depends_on": [0, 1]}]'
    )
    items = build_plan_items(plan, "")
    layers = topo_layers(items)
    assert layers is not None
    assert [len(layer) for layer in layers] == [2, 1]
    assert layers[1][0].title == "C"


def test_topo_layers_cycle_returns_none() -> None:
    """成环 → None（环检测路径）。"""
    from delta_agent_langgraph_core.graph.modes.state import PlanItem

    x = PlanItem(id="x", seq=1, title="X", depends_on=["y"])
    y = PlanItem(id="y", seq=2, title="Y", depends_on=["x"])
    assert topo_layers([x, y]) is None


def test_node_prompt_includes_overall_and_dep_results() -> None:
    """节点提示词含整体任务 / 节点任务 / 前序结果（逐字格式）。"""
    item = type(
        "N", (), {"id": "b", "title": "汇总", "detail": "给出结论", "depends_on": ["a"]}
    )()
    prompt = node_prompt(item, "整体目标", {"a": "前序产出"}, {"a": "读取"})
    assert "整体任务：整体目标" in prompt
    assert "节点任务：汇总" in prompt
    assert "- 读取：前序产出" in prompt


def test_verdict_of_fail_marks() -> None:
    """fail / 未通过 判 fail；其余 pass。"""
    assert verdict_of('{"verdict": "fail"}') == "fail"
    assert verdict_of("检查未通过") == "fail"
    assert verdict_of('{"verdict": "pass"}') == "pass"
    assert verdict_of("") == "pass"


def test_checker_message_text_lists_nodes() -> None:
    """审阅消息逐节点 [status] title：body；completed 用 result，failed 用 error。"""
    nodes = [
        {"status": "completed", "title": "A", "result": "产出"},
        {"status": "failed", "title": "B", "error": "boom"},
        {"status": "queued", "title": "C"},
    ]
    text = checker_message_text(nodes, "整体任务")
    assert "- [completed] A：产出" in text
    assert "- [failed] B：失败：boom" in text
    assert "- [queued] C：queued" in text
    assert CHECKER_INSTRUCTION in text
    assert PLANNER_INSTRUCTION not in text
