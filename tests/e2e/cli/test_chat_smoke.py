"""E2E：隔离 HOME + DELTA_FAKE_PROVIDER 三剧本跑通 `delta-lg run --json`。"""

from __future__ import annotations

import json
from typing import Any

from typer.testing import CliRunner

from delta_agent_langgraph_cli.main import app

runner = CliRunner()


def invoke_run(mode: str) -> Any:
    """以指定 fake 剧本运行 run --json。"""
    import os

    os.environ["DELTA_FAKE_PROVIDER"] = mode
    try:
        return runner.invoke(app, ["run", "读取 note.txt", "--json"])
    finally:
        os.environ.pop("DELTA_FAKE_PROVIDER", None)


def parse_report(result: Any) -> dict[str, Any]:
    """从 stdout 提取 JSON 报告。"""
    return json.loads(result.output)


def test_run_scripted_reports_done_and_tool_calls() -> None:
    """scripted：报告含 E2E_FAKE_DONE、toolCalls=[read_file]、usage 字段、退出码 0。"""
    result = invoke_run("scripted")
    report = parse_report(result)
    assert result.exit_code == 0
    assert "E2E_FAKE_DONE" in report["result"]
    assert [call["name"] for call in report["toolCalls"]] == ["read_file"]
    assert report["usage"] == {"inputTokens": 200, "outputTokens": 40, "cost": 0.0}
    assert report["errorCode"] == ""
    assert report["status"] == "completed"
    assert report["sessionId"].startswith("sess_")


def test_run_error_exits_2_engine_fatal() -> None:
    """error 剧本退出码 2（T09-2 修正：error 事件非轮次上限 → engine_fatal）。"""
    result = invoke_run("error")
    report = parse_report(result)
    assert result.exit_code == 2
    assert report["exitCode"] == 2
    assert report["status"] == "failed"
    assert report["errorCode"] == "engine_fatal"
    assert report["usage"]["inputTokens"] == 0


def test_run_burn_exits_4_budget_exhausted() -> None:
    """burn 剧本预算耗尽：退出码 4，budget_exhausted 协议。"""
    result = invoke_run("burn")
    report = parse_report(result)
    assert result.exit_code == 4
    assert report["exitCode"] == 4


def test_run_max_turns_exits_3() -> None:
    """--max-turns 1：guard 轮次上限 → 退出码 3，error 事件含上限文案（M1 回归修复）。"""
    import os

    os.environ["DELTA_FAKE_PROVIDER"] = "scripted"
    try:
        result = runner.invoke(app, ["run", "任务", "--json", "--max-turns", "1"])
    finally:
        os.environ.pop("DELTA_FAKE_PROVIDER", None)
    report = parse_report(result)
    assert result.exit_code == 3
    assert report["exitCode"] == 3
    assert report["errorCode"] == "max_turns"
    assert report["status"] == "failed"
    assert "已达最大轮次上限" in report["result"]


def test_run_persists_delta_lg_only() -> None:
    """红线 5：隔离 HOME 只出现 .delta-lg/agent.db，不触碰 .delta/.delta-py。"""
    invoke_run("scripted")
    from delta_agent_langgraph_shared import ConfigDirs

    home = ConfigDirs.user_dir().parent
    children = {entry.name for entry in home.iterdir()}
    assert ".delta-lg" in children
    assert ".delta" not in children and ".delta-py" not in children


def test_chat_json_matches_run() -> None:
    """chat <任务> --json 与 run --json 同链路（单发分支）。"""
    import os

    os.environ["DELTA_FAKE_PROVIDER"] = "scripted"
    try:
        result = runner.invoke(app, ["chat", "读取 note.txt", "--json"])
    finally:
        os.environ.pop("DELTA_FAKE_PROVIDER", None)
    report = parse_report(result)
    assert result.exit_code == 0
    assert "E2E_FAKE_DONE" in report["result"]
