"""E2E：`--mode plan-execute` 退出码矩阵 + JSON 报告契约（T09-5）。

矩阵 0/2/3/4；2 覆盖 provider 失败与计划环检测两条路径。
"""

from __future__ import annotations

import json
import os
from typing import Any

from typer.testing import CliRunner

from delta_agent_langgraph_cli.main import app

runner = CliRunner()


def invoke_run(args: list[str], *, provider: str = "scripted") -> Any:
    """以指定 fake 剧本运行 run --mode plan-execute。"""
    if provider:
        os.environ["DELTA_FAKE_PROVIDER"] = provider
    try:
        return runner.invoke(app, args)
    finally:
        os.environ.pop("DELTA_FAKE_PROVIDER", None)


def parse_report(result: Any) -> dict[str, Any]:
    """从 stdout 提取 JSON 报告。"""
    return json.loads(result.output)


def test_plan_execute_ok_exit_0() -> None:
    """scripted 双层链式计划 → 0，toolCalls 两次 read_file，result 汇总文本。"""
    result = invoke_run(["run", "读取 note.txt 并汇总", "--json", "--mode", "plan-execute"])
    report = parse_report(result)
    assert result.exit_code == 0
    assert report["exitCode"] == 0 and report["status"] == "completed"
    assert report["errorCode"] == ""
    assert [call["name"] for call in report["toolCalls"]] == ["read_file", "read_file"]
    assert "E2E_FAKE_DONE" in report["result"]
    assert report["usage"]["inputTokens"] > 0


def test_plan_execute_provider_error_exit_2() -> None:
    """planner provider 失败 → error 事件 → 2 / engine_fatal。"""
    result = invoke_run(
        ["run", "任务", "--json", "--mode", "plan-execute"], provider="error"
    )
    report = parse_report(result)
    assert result.exit_code == 2
    assert report["errorCode"] == "engine_fatal"
    assert report["status"] == "failed"


def test_plan_execute_cycle_plan_exit_2() -> None:
    """成环计划 → 环检测 error → 2 / engine_fatal。"""
    os.environ["DELTA_FAKE_PLAN_CYCLE"] = "1"
    try:
        result = invoke_run(["run", "任务", "--json", "--mode", "plan-execute"])
    finally:
        os.environ.pop("DELTA_FAKE_PLAN_CYCLE", None)
    report = parse_report(result)
    assert result.exit_code == 2
    assert report["errorCode"] == "engine_fatal"
    assert "计划拆解失败，终止" in report["result"]


def test_plan_execute_max_turns_exit_3() -> None:
    """worker 子图轮次上限 → 3 / max_turns（error 事件含契约文案）。"""
    result = invoke_run(
        ["run", "任务", "--json", "--mode", "plan-execute", "--max-turns", "1"]
    )
    report = parse_report(result)
    assert result.exit_code == 3
    assert report["errorCode"] == "max_turns"


def test_plan_execute_budget_exit_4() -> None:
    """burn 剧本预算耗尽 → 4 / budget_exhausted。"""
    result = invoke_run(
        ["run", "任务", "--json", "--mode", "plan-execute"], provider="burn"
    )
    report = parse_report(result)
    assert result.exit_code == 4
    assert report["errorCode"] == "budget_exhausted"


def test_plan_execute_snake_alias_accepted() -> None:
    """--mode plan_execute（snake 直写）与 kebab 同链路。"""
    result = invoke_run(["run", "读取 note.txt", "--json", "--mode", "plan_execute"])
    assert result.exit_code == 0


def test_plan_execute_tasks_session_isolation() -> None:
    """Bug-2：同 HOME 两次运行，tasks 行按真实 session_id 隔离、互不可见。"""
    import sqlite3
    from pathlib import Path

    first = invoke_run(["run", "任务一", "--json", "--mode", "plan-execute"])
    second = invoke_run(["run", "任务二", "--json", "--mode", "plan-execute"])
    report1, report2 = parse_report(first), parse_report(second)
    assert report1["sessionId"] != report2["sessionId"]
    db = Path.home() / ".delta-lg" / "agent.db"
    conn = sqlite3.connect(db)
    try:
        rows = conn.execute(
            "SELECT session_id, COUNT(*) FROM tasks GROUP BY session_id"
        ).fetchall()
    finally:
        conn.close()
    grouped = dict(rows)
    # 不再全部落 session_id='cli'：两次运行各自归属真实会话、各 2 行
    assert grouped == {report1["sessionId"]: 2, report2["sessionId"]: 2}
    assert "cli" not in grouped


def test_plan_execute_usage_table_full_aggregation() -> None:
    """裁决-2：usage 表全量口径（planner + workers）与报告 usage 一致。

    fake 剧本：5 次 LLM 调用（planner 1 + 每 worker 2 × 2）→ 500/100；
    修复前 usage 表仅 worker 份额 400/80。
    """
    import sqlite3
    from pathlib import Path

    result = invoke_run(["run", "读取 note.txt", "--json", "--mode", "plan-execute"])
    report = parse_report(result)
    assert result.exit_code == 0
    assert report["usage"]["inputTokens"] == 500
    assert report["usage"]["outputTokens"] == 100
    db = Path.home() / ".delta-lg" / "agent.db"
    conn = sqlite3.connect(db)
    try:
        total_in, total_out = conn.execute(
            "SELECT COALESCE(SUM(input_tokens), 0), COALESCE(SUM(output_tokens), 0)"
            " FROM usage"
        ).fetchone()
    finally:
        conn.close()
    assert total_in == 500
    assert total_out == 100
