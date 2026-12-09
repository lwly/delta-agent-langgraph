"""E2E：`--mode multi-agent` 退出码矩阵 + 返工闭环落库断言（T09-5）。

矩阵 0/2/3/4；返工场景经 agent.db tasks 表断言追加节点完成。
"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from delta_agent_langgraph_cli.main import app

runner = CliRunner()


def invoke_run(args: list[str], *, provider: str = "scripted") -> Any:
    """以指定 fake 剧本运行 run --mode multi-agent。"""
    if provider:
        os.environ["DELTA_FAKE_PROVIDER"] = provider
    try:
        return runner.invoke(app, args)
    finally:
        os.environ.pop("DELTA_FAKE_PROVIDER", None)


def parse_report(result: Any) -> dict[str, Any]:
    """从 stdout 提取 JSON 报告。"""
    return json.loads(result.output)


def test_multi_agent_ok_exit_0() -> None:
    """scripted → 0，编排器/worker/checker 全链路收口。"""
    result = invoke_run(["run", "读取 note.txt 并汇总", "--json", "--mode", "multi-agent"])
    report = parse_report(result)
    assert result.exit_code == 0
    assert report["status"] == "completed" and report["errorCode"] == ""
    assert [call["name"] for call in report["toolCalls"]] == ["read_file", "read_file"]


def test_multi_agent_provider_error_exit_2() -> None:
    """编排器 provider 失败 → 2 / engine_fatal。"""
    result = invoke_run(
        ["run", "任务", "--json", "--mode", "multi-agent"], provider="error"
    )
    report = parse_report(result)
    assert result.exit_code == 2 and report["errorCode"] == "engine_fatal"


def test_multi_agent_max_turns_exit_3() -> None:
    """worker 子图轮次上限 → 3 / max_turns。"""
    result = invoke_run(
        ["run", "任务", "--json", "--mode", "multi-agent", "--max-turns", "1"]
    )
    report = parse_report(result)
    assert result.exit_code == 3 and report["errorCode"] == "max_turns"


def test_multi_agent_budget_exit_4() -> None:
    """burn 剧本预算耗尽 → 4 / budget_exhausted。"""
    result = invoke_run(
        ["run", "任务", "--json", "--mode", "multi-agent"], provider="burn"
    )
    report = parse_report(result)
    assert result.exit_code == 4 and report["errorCode"] == "budget_exhausted"


def test_multi_agent_rework_persists_completed_tasks() -> None:
    """fail 判定 + 返工计划：追加节点执行完成，tasks 表 3 行全 completed。"""
    os.environ["DELTA_FAKE_VERDICT"] = "fail"
    try:
        result = invoke_run(["run", "读取 note.txt", "--json", "--mode", "multi-agent"])
    finally:
        os.environ.pop("DELTA_FAKE_VERDICT", None)
    assert result.exit_code == 0
    db = Path.home() / ".delta-lg" / "agent.db"
    conn = sqlite3.connect(db)
    try:
        rows = conn.execute("SELECT seq, status FROM tasks ORDER BY seq ASC").fetchall()
    finally:
        conn.close()
    assert [row[1] for row in rows] == ["completed", "completed", "completed"]
