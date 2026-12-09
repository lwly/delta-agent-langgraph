"""E2E：mcp 命令 + MCP 工具链路冒烟（stdio fixture 本地回环，R13 单次拉起断言）。

覆盖：mcp add → list（header 掩码）→ test（连接冒烟 + 工具列举）→ remove；
``DELTA_FAKE_TOOL=mcp__e2e__echo`` 走 fake 链路全链路；stdio 子进程整个运行只
拉起一次（R13，常驻会话）；mcp.json 损坏时 CLI run 降级不阻塞。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from delta_agent_langgraph_cli.main import app

runner = CliRunner()

_SERVER = Path(__file__).parents[2] / "fixtures" / "mcp_stdio_server.py"
_COMMAND = f"{sys.executable} {_SERVER}"


def read_mcp_json(home: Path) -> dict[str, Any]:
    """读隔离 HOME 下的 mcp.json。"""
    return json.loads((home / ".delta-lg" / "mcp.json").read_text())


def add_e2e_server(home: Path) -> Any:
    """注册指向 fixture server 的 stdio 配置（env 传启动日志路径）。"""
    return runner.invoke(
        app,
        [
            "mcp", "add", "e2e",
            "--command", _COMMAND,
            "--env", f"DELTA_MCP_START_LOG={home / 'start.log'}",
            "--env", f"PATH=/usr/bin:/bin:{os.environ.get('PATH', '')}",
        ],
    )


def test_mcp_command_lifecycle(home: Path) -> None:
    """add → list → remove 全生命周期（零连接，纯配置读写）。"""
    result = add_e2e_server(home)
    assert result.exit_code == 0, result.output
    assert "✔ 已写入" in result.output

    listed = runner.invoke(app, ["mcp", "list"])
    assert listed.exit_code == 0
    assert "e2e" in listed.output
    assert "stdio" in listed.output

    # 同名覆盖告警
    again = add_e2e_server(home)
    assert again.exit_code == 0
    assert "将覆盖原条目" in again.output

    removed = runner.invoke(app, ["mcp", "remove", "e2e"])
    assert removed.exit_code == 0
    assert "已从" in removed.output
    assert runner.invoke(app, ["mcp", "list"]).output.count("e2e") == 0


def test_mcp_add_rejects_bad_input(home: Path) -> None:
    """非法名称 / 缺 --command / 未知 transport → 退出码 1。"""
    assert runner.invoke(app, ["mcp", "add", "x", "--command", "uvx"]).exit_code == 1
    assert runner.invoke(app, ["mcp", "add", "okname"]).exit_code == 1
    assert runner.invoke(
        app, ["mcp", "add", "okname", "--transport", "grpc"]
    ).exit_code == 1
    assert not (home / ".delta-lg" / "mcp.json").exists()


def test_mcp_test_connects_and_lists_tools(home: Path) -> None:
    """mcp test：真实 stdio 连接冒烟 + 契约名工具列举（本地回环）。"""
    assert add_e2e_server(home).exit_code == 0
    result = runner.invoke(app, ["mcp", "test", "e2e"])
    assert result.exit_code == 0, result.output
    assert "✔ e2e 连接正常，2 个工具" in result.output
    assert "mcp__e2e__echo" in result.output
    assert "mcp__e2e__slow_echo" in result.output


def test_mcp_test_unknown_server_fails(home: Path) -> None:
    """mcp test 未配置名 → 退出码 1。"""
    result = runner.invoke(app, ["mcp", "test", "ghost"])
    assert result.exit_code == 1
    assert "未找到 MCP 服务器" in result.output


def test_mcp_test_connect_failure(home: Path) -> None:
    """mcp test 连接失败（不存在的命令）→ 退出码 1 且不上抛。"""
    assert runner.invoke(
        app, ["mcp", "add", "ghost", "--command", "/nonexistent-delta-binary-xyz"]
    ).exit_code == 0
    result = runner.invoke(app, ["mcp", "test", "ghost"])
    assert result.exit_code == 1
    assert "连接失败" in result.output


def test_run_with_mcp_tool_via_fake(home: Path) -> None:
    """DELTA_FAKE_TOOL=mcp__e2e__echo：fake 链路 → 常驻会话执行 → R13 单次拉起。"""
    assert add_e2e_server(home).exit_code == 0
    os.environ["DELTA_FAKE_PROVIDER"] = "scripted"
    os.environ["DELTA_FAKE_TOOL"] = "mcp__e2e__echo"
    os.environ["DELTA_FAKE_TOOL_ARGS"] = '{"text":"hi"}'
    try:
        result = runner.invoke(app, ["run", "调用 echo", "--json"])
    finally:
        for key in ("DELTA_FAKE_PROVIDER", "DELTA_FAKE_TOOL", "DELTA_FAKE_TOOL_ARGS"):
            os.environ.pop(key, None)
    report = json.loads(result.output)
    assert result.exit_code == 0, result.output
    assert [call["name"] for call in report["toolCalls"]] == ["mcp__e2e__echo"]
    # R13：整个运行（attach + 1 次工具调用 + aclose）子进程只拉起一次
    assert (home / "start.log").read_text().count("start:") == 1
    # 工具结果经常驻会话真实执行：DB 落库的 tool 行含回显文本
    import asyncio

    from delta_agent_langgraph_core.session.store import SessionStore

    async def read_tool_message() -> list[str]:
        store = await SessionStore.create(home / ".delta-lg" / "agent.db")
        try:
            rows = await store.list_messages(report["sessionId"])
            return [r.content for r in rows if r.role == "tool"]
        finally:
            await store.close()

    tool_contents = asyncio.run(read_tool_message())
    assert any("echo:hi" in content for content in tool_contents), tool_contents


def test_run_degrades_on_corrupted_mcp_json(home: Path) -> None:
    """mcp.json 损坏 → run 告警降级（无 MCP），fake 链路不受阻。"""
    (home / ".delta-lg").mkdir(parents=True)
    (home / ".delta-lg" / "mcp.json").write_text("{broken!!")
    os.environ["DELTA_FAKE_PROVIDER"] = "scripted"
    try:
        result = runner.invoke(app, ["run", "任务", "--json"])
    finally:
        os.environ.pop("DELTA_FAKE_PROVIDER", None)
    report = json.loads(result.output)
    assert result.exit_code == 0
    assert "E2E_FAKE_DONE" in report["result"]


def _write_mcp_json(home: Path, servers: dict[str, Any]) -> None:
    """直接写全局 mcp.json（绕过 add 的 header 加密，构造坏密文场景）。"""
    (home / ".delta-lg").mkdir(parents=True, exist_ok=True)
    (home / ".delta-lg" / "mcp.json").write_text(
        json.dumps({"mcpServers": servers}), encoding="utf-8"
    )


def test_run_degrades_on_bad_cipher_header(home: Path) -> None:
    """坏密文 header server + 好 server 混合：run 降级继续，好 server 正常桥接。

    回归（QA Round 2）：header 解密失败曾逃出 attach 致整个 run exit 1，
    契约要求该 server 进 errors、run 降级完成。
    """
    _write_mcp_json(
        home,
        {
            "broken": {
                "url": "https://mcp.example.com/mcp",
                "headers": {"Authorization": "enc:v1:broken:x:y"},
            },
            "e2e": {
                "command": sys.executable,
                "args": [str(_SERVER)],
                "env": {
                    "DELTA_MCP_START_LOG": str(home / "start.log"),
                    "PATH": f"/usr/bin:/bin:{os.environ.get('PATH', '')}",
                },
            },
        },
    )
    os.environ["DELTA_FAKE_PROVIDER"] = "scripted"
    os.environ["DELTA_FAKE_TOOL"] = "mcp__e2e__echo"
    os.environ["DELTA_FAKE_TOOL_ARGS"] = '{"text":"hi"}'
    try:
        result = runner.invoke(app, ["run", "调用 echo", "--json"])
    finally:
        for key in ("DELTA_FAKE_PROVIDER", "DELTA_FAKE_TOOL", "DELTA_FAKE_TOOL_ARGS"):
            os.environ.pop(key, None)
    assert result.exit_code == 0, result.output  # 不再整 run 中止
    report = json.loads(result.output)
    assert [call["name"] for call in report["toolCalls"]] == ["mcp__e2e__echo"]
    assert (home / "start.log").read_text().count("start:") == 1  # 好 server 正常工作


def test_mcp_test_bad_cipher_header_fails_cleanly(home: Path) -> None:
    """mcp test 坏密文 header → 干净的退出码 1 + 错误消息（无裸 traceback）。"""
    _write_mcp_json(
        home,
        {
            "broken": {
                "url": "https://mcp.example.com/mcp",
                "headers": {"Authorization": "enc:v1:broken:x:y"},
            }
        },
    )
    result = runner.invoke(app, ["mcp", "test", "broken"])
    assert result.exit_code == 1, result.output
    assert "连接失败" in result.output
    assert "解密失败" in result.output
