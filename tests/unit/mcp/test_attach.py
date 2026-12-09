"""McpToolHost / McpAgentTool 单元测试（T07）：改名桥接 / 常驻会话 / 并行语义 / R13。

stdio fixture（tests/fixtures/mcp_stdio_server.py）为本地回环子进程；
启动计数日志断言「子进程只拉起一次」（R13，常驻会话）。
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from pathlib import Path

import pytest

from delta_agent_langgraph_core.mcp import McpServerConfig, McpToolHost, mcp_tool_name
from delta_agent_langgraph_core.mcp.attach import (
    McpAgentTool,
    connection_from_config,
    decrypt_mcp_headers,
)
from delta_agent_langgraph_core.tools.base import ToolContext
from delta_agent_langgraph_core.tools.registry import ToolRegistry
from delta_agent_langgraph_shared import DeltaError

_SERVER = Path(__file__).parents[2] / "fixtures" / "mcp_stdio_server.py"


def stdio_cfg(start_log: Path) -> McpServerConfig:
    """指向 fixture server 的 stdio 配置（env 传启动日志路径）。"""
    return McpServerConfig(
        command=sys.executable,
        args=[str(_SERVER)],
        env={
            "DELTA_MCP_START_LOG": str(start_log),
            "PATH": "/usr/bin:/bin:/usr/local/bin",
            "HOME": str(start_log.parent),
        },
    )


async def attach_stdio(registry: ToolRegistry, start_log: Path) -> McpToolHost:
    """附着 stdio fixture（单服务器）并返回宿主。"""
    host = McpToolHost(registry, {"e2e": stdio_cfg(start_log)})
    errors = await host.attach()
    assert errors == {}, errors
    return host


def make_ctx(home: Path) -> ToolContext:
    """最小执行上下文。"""
    return ToolContext(session_id="t", project_id="t", project_root=home)


# ── 改名桥接 ────────────────────────────────────────────────────────────────


def test_mcp_tool_name_contract() -> None:
    """``mcp__<server>__<tool>`` 逐字段断言（含多级 server 名）。"""
    assert mcp_tool_name("e2e", "echo") == "mcp__e2e__echo"
    assert mcp_tool_name("my-server", "search_web") == "mcp__my-server__search_web"
    assert mcp_tool_name("team_x.v2", "c.d") == "mcp__team_x.v2__c.d"


async def test_renamed_tools_registered(home: Path, tmp_path: Path) -> None:
    """attach 后 registry 中出现 ``mcp__e2e__echo`` / ``mcp__e2e__slow_echo`` 契约名。"""
    registry = ToolRegistry()
    registry.register_builtins()
    start_log = tmp_path / "start.log"
    host = await attach_stdio(registry, start_log)
    try:
        assert host.tool_names("e2e") == [
            "mcp__e2e__echo",
            "mcp__e2e__slow_echo",
        ]
        assert registry.get("mcp__e2e__echo") is not None
        assert registry.get("read_file") is not None  # 内置工具共存
        assert "mcp__e2e__echo" in registry.names()
    finally:
        await host.aclose()


async def test_tool_schema_and_execute(home: Path, tmp_path: Path) -> None:
    """桥接工具 schema 带 text 属性；execute 经常驻 session 得到回显。"""
    registry = ToolRegistry()
    start_log = tmp_path / "start.log"
    host = await attach_stdio(registry, start_log)
    try:
        tool = registry.get("mcp__e2e__echo")
        assert tool is not None
        assert tool.schema["type"] == "object"
        assert tool.schema["properties"]["text"]["type"] == "string"
        result = await tool.execute({"text": "hi"}, make_ctx(home))
        assert result.ok is True
        assert result.output == "echo:hi"
    finally:
        await host.aclose()


async def test_execute_failure_not_raised(home: Path, tmp_path: Path) -> None:
    """ainvoke 抛异常 → 归一为 ok=False（不中断主循环，错误文本回喂）。"""
    registry = ToolRegistry()
    host = await attach_stdio(registry, tmp_path / "start.log")
    try:
        tool = registry.get("mcp__e2e__echo")
        assert tool is not None

        class _Boom:
            async def ainvoke(self, args: dict, **_: object) -> str:
                raise RuntimeError("session dead")

        tool._base = _Boom()
        result = await tool.execute({"text": "hi"}, make_ctx(home))
        assert result.ok is False
        assert "session dead" in result.output
    finally:
        await host.aclose()


# ── R13：stdio 子进程只拉起一次 ────────────────────────────────────────────


async def test_stdio_spawned_once_r13(home: Path, tmp_path: Path) -> None:
    """attach → 多次调用 → aclose：启动日志恰好 1 行（R13 常驻会话）。"""
    registry = ToolRegistry()
    start_log = tmp_path / "start.log"
    host = await attach_stdio(registry, start_log)
    try:
        tool = registry.get("mcp__e2e__echo")
        for i in range(3):
            result = await tool.execute({"text": str(i)}, make_ctx(home))  # type: ignore[arg-type]
            assert result.ok
    finally:
        await host.aclose()
    assert start_log.read_text().count("start:") == 1


async def test_reattach_spawns_new_process(home: Path, tmp_path: Path) -> None:
    """关闭后再 attach → 新子进程（日志第 2 行）；同周期内不复拉。"""
    registry = ToolRegistry()
    start_log = tmp_path / "start.log"
    host = await attach_stdio(registry, start_log)
    await host.aclose()
    host2 = await attach_stdio(registry, start_log)
    try:
        tool = registry.get("mcp__e2e__echo")
        await tool.execute({"text": "again"}, make_ctx(home))  # type: ignore[arg-type]
    finally:
        await host2.aclose()
    assert start_log.read_text().count("start:") == 2


# ── 并行语义（§2.7 对 MCP 工具同样生效）───────────────────────────────────


async def test_parallel_calls_in_execute_batch(home: Path, tmp_path: Path) -> None:
    """两路 slow_echo(300ms) 并发执行：总耗时 ≈ max(300ms) 而非 sum(600ms)。"""
    registry = ToolRegistry()
    host = await attach_stdio(registry, tmp_path / "start.log")
    try:
        ctx = make_ctx(home)
        plans = [
            {
                "call_id": "c1",
                "name": "mcp__e2e__slow_echo",
                "arguments": '{"text":"a","delay_ms":300}',
                "args": {"text": "a", "delay_ms": 300},
                "action": "execute",
                "resolved": None,
            },
            {
                "call_id": "c2",
                "name": "mcp__e2e__slow_echo",
                "arguments": '{"text":"b","delay_ms":300}',
                "args": {"text": "b", "delay_ms": 300},
                "action": "execute",
                "resolved": None,
            },
        ]
        started = time.monotonic()
        results = await registry.execute_batch(plans, ctx)  # type: ignore[arg-type]
        elapsed = time.monotonic() - started
        assert [r.ok for r in results] == [True, True]
        assert [r.output for r in results] == ["echo:a", "echo:b"]
        assert elapsed < 0.55, f"并行未生效：{elapsed:.2f}s >= 0.55s"
    finally:
        await host.aclose()


# ── 连接失败容错 ────────────────────────────────────────────────────────────


async def test_attach_failure_isolated(home: Path, tmp_path: Path) -> None:
    """坏配置（不存在的命令）不阻塞好配置；错误按 server 名上报。"""
    registry = ToolRegistry()
    host = McpToolHost(
        registry,
        {
            "ghost": McpServerConfig(command="/nonexistent-delta-binary-xyz"),
            "e2e": stdio_cfg(tmp_path / "start.log"),
        },
    )
    errors = await host.attach()
    try:
        assert set(errors) == {"ghost"}
        assert registry.get("mcp__e2e__echo") is not None
        assert registry.get("mcp__ghost__anything") is None
    finally:
        await host.aclose()


async def test_attach_bad_cipher_header_isolated(
    home: Path, tmp_path: Path
) -> None:
    """坏密文 header（enc:v1:，典型：配置拷自其他机器）不逃出 attach。

    契约（attach docstring / runtime）：单服务器连接失败（含 header 解密失败
    等配置级错误）归入 errors dict，attach 不抛出，好 server 正常桥接。
    """
    registry = ToolRegistry()
    bad = McpServerConfig(
        url="https://mcp.example.com/mcp",
        headers={"Authorization": "enc:v1:broken:x:y"},  # base64 可解码但 GCM 校验必败
    )
    host = McpToolHost(
        registry, {"broken": bad, "e2e": stdio_cfg(tmp_path / "start.log")}
    )
    errors = await host.attach()  # 不应抛出（契约）
    try:
        assert set(errors) == {"broken"}, errors
        assert "解密失败" in errors["broken"]
        assert registry.get("mcp__e2e__echo") is not None  # 好 server 正常桥接
        assert registry.get("mcp__broken__anything") is None
        result = await registry.get("mcp__e2e__echo").execute(  # type: ignore[union-attr]
            {"text": "ok"}, make_ctx(home)
        )
        assert result.ok is True
        assert result.output == "echo:ok"  # 好 server 的工具可真实执行
    finally:
        await host.aclose()


def _start_pids(start_log: Path) -> list[int]:
    """从启动日志解析已拉起的 stdio 子进程 pid 列表。"""
    return [
        int(line.split(":", 1)[1])
        for line in start_log.read_text().splitlines()
        if line.startswith("start:")
    ]


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


async def test_reattach_without_aclose_closes_old_stack(home: Path, tmp_path: Path) -> None:
    """重复 attach 不泄漏：旧 AsyncExitStack 先关闭，旧 stdio 子进程退出。"""
    registry = ToolRegistry()
    start_log = tmp_path / "start.log"
    host = McpToolHost(registry, {"e2e": stdio_cfg(start_log)})
    assert await host.attach() == {}
    first_pids = _start_pids(start_log)
    assert len(first_pids) == 1
    assert await host.attach() == {}  # 第二次 attach：旧 stack 先关，新会话正常
    for _ in range(20):  # 等旧子进程退出（最多约 2s）
        if not _pid_alive(first_pids[0]):
            break
        await asyncio.sleep(0.1)
    assert not _pid_alive(first_pids[0]), "旧 stdio 子进程未随旧 stack 关闭（泄漏）"
    assert len(_start_pids(start_log)) == 2  # 第二次 attach 拉起了新进程
    await host.aclose()


async def test_aclose_idempotent(home: Path, tmp_path: Path) -> None:
    """aclose 幂等（二次调用无副作用）。"""
    host = McpToolHost(ToolRegistry(), {"e2e": stdio_cfg(tmp_path / "start.log")})
    await host.attach()
    await host.aclose()
    await host.aclose()
    assert host.tool_names("e2e") == []


# ── HTTP 配置映射 / header 解密 ────────────────────────────────────────────


def test_connection_stdio_mapping(tmp_path: Path) -> None:
    """stdio 配置 → StdioConnection dict。"""
    cfg = McpServerConfig(command="uvx", args=["srv"], env={"K": "V"})
    connection = connection_from_config(cfg)
    assert connection == {
        "transport": "stdio",
        "command": "uvx",
        "args": ["srv"],
        "env": {"K": "V"},
    }


def test_connection_http_mapping(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """http 配置 → StreamableHttpConnection dict；enc:v1: header 解密后下发。"""
    # 解密走默认 KeyStore（ConfigDirs.secret_key_path）→ 先隔离 HOME 再加密
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("PYTHON_KEYRING_BACKEND", "keyring.backends.null.Keyring")
    from delta_agent_langgraph_core.providers.keystore import KeyStore

    cipher = KeyStore().encrypt("Bearer sk-secret")
    cfg = McpServerConfig(
        url="https://mcp.example.com/mcp",
        headers={"Authorization": cipher},
        timeout_ms=5000,
    )
    connection = connection_from_config(cfg)
    assert connection["transport"] == "streamable_http"
    assert connection["url"] == "https://mcp.example.com/mcp"
    assert connection["headers"] == {"Authorization": "Bearer sk-secret"}  # 已解密
    assert connection["timeout"] == 5.0


def test_connection_http_plaintext_headers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """明文 header 原样下发（不做 enc:v1: 处理）。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("PYTHON_KEYRING_BACKEND", "keyring.backends.null.Keyring")
    cfg = McpServerConfig(url="https://mcp.example.com/mcp", headers={"X-Token": "plain"})
    connection = connection_from_config(cfg)
    assert connection["headers"] == {"X-Token": "plain"}


def test_decrypt_headers_passthrough_and_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """明文 header 原样通过；enc:v1: 解密失败抛 DeltaError（不泄露密文）。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    assert decrypt_mcp_headers({"A": "plain"}) == {"A": "plain"}
    assert decrypt_mcp_headers(None) == {}
    with pytest.raises(DeltaError) as excinfo:
        decrypt_mcp_headers({"A": "enc:v1:x:y:z"})
    assert "重新配置" in str(excinfo.value)


async def test_mcp_agent_tool_wraps_base_tool(home: Path, tmp_path: Path) -> None:
    """McpAgentTool 直接构造：改名 + schema 提取 + danger 保持 safe。"""
    registry = ToolRegistry()
    host = await attach_stdio(registry, tmp_path / "start.log")
    try:
        base = host.tool_names("e2e")
        assert base  # 已注册
        tool = registry.get("mcp__e2e__echo")
        assert isinstance(tool, McpAgentTool)
        assert tool.danger == "safe"
        assert tool.name == "mcp__e2e__echo"
    finally:
        await host.aclose()


# ── HTTP transport（本地 streamable HTTP 回环）─────────────────────────────


class _HttpServer:
    """进程内 streamable HTTP MCP server（daemon 线程 + uvicorn，随机空闲端口）。"""

    def __init__(self) -> None:
        import socket
        import threading
        import time

        import uvicorn
        from mcp.server.fastmcp import FastMCP

        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        self.port: int = sock.getsockname()[1]
        sock.close()

        mcp = FastMCP("httptest")

        @mcp.tool()
        def echo(text: str) -> str:
            """原样回显（HTTP transport 冒烟）。"""
            return f"echo:{text}"

        def serve() -> None:
            uvicorn.run(
                mcp.streamable_http_app(),
                host="127.0.0.1",
                port=self.port,
                log_level="error",
            )

        self._thread = threading.Thread(target=serve, daemon=True)
        self._thread.start()
        time.sleep(1.5)


_HTTP_SERVER: _HttpServer | None = None


def _http_server() -> _HttpServer:
    global _HTTP_SERVER
    if _HTTP_SERVER is None:
        _HTTP_SERVER = _HttpServer()
    return _HTTP_SERVER


async def test_http_transport_connect(home: Path, tmp_path: Path) -> None:
    """streamable HTTP：配置解析 → 常驻会话 → 工具桥接 → 经 HTTP 回显。"""
    server = _http_server()
    registry = ToolRegistry()
    cfg = McpServerConfig(url=f"http://127.0.0.1:{server.port}/mcp")
    host = McpToolHost(registry, {"remote": cfg})
    errors = await host.attach()
    try:
        assert errors == {}, errors
        assert host.tool_names("remote") == ["mcp__remote__echo"]
        tool = registry.get("mcp__remote__echo")
        result = await tool.execute({"text": "over-http"}, make_ctx(home))  # type: ignore[arg-type]
        assert result.ok is True
        assert result.output == "echo:over-http"
    finally:
        await host.aclose()
