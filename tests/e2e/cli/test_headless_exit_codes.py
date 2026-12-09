"""E2E：`delta-lg run --json` 退出码 0–5 全协议（T09-2）。

5 经 monkeypatch KeyboardInterrupt 注入（CLI 无法稳定复现真实 SIGINT 竞态）；
1 经显式未知 provider id 触发解析失败。
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

import pytest
from typer.testing import CliRunner

from delta_agent_langgraph_cli.main import app

runner = CliRunner()


def invoke_run(args: list[str], provider: str = "scripted") -> Any:
    """以指定 fake 剧本运行 run。"""
    if provider:
        os.environ["DELTA_FAKE_PROVIDER"] = provider
    try:
        return runner.invoke(app, args)
    finally:
        os.environ.pop("DELTA_FAKE_PROVIDER", None)


def parse_report(result: Any) -> dict[str, Any]:
    """从 stdout 提取 JSON 报告。"""
    return json.loads(result.output)


def test_exit_0_ok() -> None:
    """scripted 正常收尾 → 0。"""
    result = invoke_run(["run", "读取 note.txt", "--json"])
    assert result.exit_code == 0
    report = parse_report(result)
    assert report["exitCode"] == 0
    assert report["status"] == "completed"
    assert report["errorCode"] == ""


def test_exit_1_unknown_provider() -> None:
    """显式未知 provider id 解析失败 → 1 / generic_error。"""
    result = invoke_run(["run", "任务", "--json", "--provider", "no-such-provider"], provider="")
    assert result.exit_code == 1
    assert "no-such-provider" in result.output


def test_exit_2_engine_fatal() -> None:
    """error 剧本 → 2 / engine_fatal。"""
    result = invoke_run(["run", "任务", "--json"], provider="error")
    report = parse_report(result)
    assert result.exit_code == 2
    assert report["exitCode"] == 2 and report["errorCode"] == "engine_fatal"


def test_exit_3_max_turns() -> None:
    """--max-turns 1 → 3 / max_turns，报告含上限文案。"""
    result = invoke_run(["run", "任务", "--json", "--max-turns", "1"])
    report = parse_report(result)
    assert result.exit_code == 3
    assert report["exitCode"] == 3 and report["errorCode"] == "max_turns"
    assert "已达最大轮次上限" in report["result"]


def test_exit_4_budget_exhausted() -> None:
    """burn 剧本预算耗尽 → 4（优先级高于其他判定）。"""
    result = invoke_run(["run", "任务", "--json"], provider="burn")
    report = parse_report(result)
    assert result.exit_code == 4
    assert report["exitCode"] == 4 and report["errorCode"] == "budget_exhausted"


def test_exit_5_keyboard_interrupt(monkeypatch: pytest.MonkeyPatch) -> None:
    """run_headless 内 KeyboardInterrupt → 5 / interrupted。"""
    import delta_agent_langgraph_cli.commands.run as run_cmd

    async def interrupted(*args: Any, **kwargs: Any) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr(run_cmd, "run_headless", interrupted)
    result = invoke_run(["run", "任务", "--json"])
    assert result.exit_code == 5


def test_exit_5_real_sigint_outputs_json_report() -> None:
    """真实 SIGINT（子进程 kill -INT）→ exit 5 **且 stdout 有完整 JSON 报告**。

    Bug-1 验收：asyncio.Runner 首个 SIGINT 取消主任务 → CancelledError 经
    bridge.translate 重抛 → run_headless 产出 interrupted 报告（不再丢报告）。
    1000ms 分片延迟保证信号落在流中（总时长 ≈ 11s）。
    """
    import json as _json
    import signal
    import subprocess
    import time

    env = {
        **os.environ,
        "DELTA_FAKE_PROVIDER": "scripted",
        "DELTA_FAKE_CHUNK_DELAY_MS": "1000",
    }
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "delta_agent_langgraph_cli.main",
            "run",
            "读取 note.txt",
            "--json",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    time.sleep(5.0)  # 越过模块导入，确保已进入流式消费
    proc.send_signal(signal.SIGINT)
    out, _err = proc.communicate(timeout=60)
    assert proc.returncode == 5, f"stderr={_err[-500:]}"
    report = _json.loads(out.strip().splitlines()[-1])
    assert report["exitCode"] == 5
    assert report["status"] == "interrupted"
    assert report["errorCode"] == "interrupted"
