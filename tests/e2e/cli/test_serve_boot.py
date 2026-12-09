"""serve 真实启动 E2E（M4/T10-1 验收②：uvicorn 事件循环托管 + /api 全链路冒烟）。"""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn

from delta_agent_langgraph_cli.commands.serve import resolve_web_dist
from delta_agent_langgraph_host.app import create_app
from delta_agent_langgraph_host.deps import build_deps


@pytest.fixture
async def serve_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """fake Provider 注入 + 隔离 HOME（conftest 已隔离）→ serve 装配零外部依赖。"""
    monkeypatch.setenv("DELTA_FAKE_PROVIDER", "scripted")
    return tmp_path


async def _boot_server(deps_factory, tmp_path: Path):
    """端口 0 启动 uvicorn.Server（后台线程），返回 (base_url, server)。"""
    app = create_app(deps_factory=deps_factory, web_dist_dir=resolve_web_dist(None))
    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not server.started and time.monotonic() < deadline:
        await asyncio.sleep(0.05)
    assert server.started, "uvicorn 未在 30s 内完成启动"
    port = server.servers[0].sockets[0].getsockname()[1]
    return f"http://127.0.0.1:{port}", server


async def test_serve_boots_and_serves_api(serve_env: Path, tmp_path_factory) -> None:
    """uvicorn 托管事件循环内 aiosqlite 装配（红线 8 口径）→ /api 全链路可用。"""
    base_url, server = await _boot_server(
        lambda: build_deps(db_path=serve_env / "agent.db"), serve_env
    )
    try:
        async with httpx.AsyncClient(base_url=base_url, timeout=30) as client:
            # 建项目 → 建会话 → 202 send（事件通道后台跑）
            project = (
                await client.post("/api/projects", json={"root": str(serve_env)})
            ).json()
            assert project["id"]
            session = (
                await client.post(
                    f"/api/projects/{project['id']}/sessions", json={"title": "启动冒烟"}
                )
            ).json()
            assert session["kind"] == "chat"
            accepted = await client.post(
                f"/api/sessions/{session['id']}/messages", json={"input": "读取 note.txt"}
            )
            assert accepted.status_code == 202
            assert accepted.json() == {"ok": True, "running": True}
            # 409 并发
            conflict = await client.post(
                f"/api/sessions/{session['id']}/messages", json={"input": "并发"}
            )
            assert conflict.status_code == 409
            # SSE 连入首帧
            async with client.stream(
                "GET", f"/api/sessions/{session['id']}/events"
            ) as stream:
                assert stream.headers["content-type"].startswith("text/event-stream")
                first_line = ""
                async for line in stream.aiter_lines():
                    if line.startswith("data: "):
                        first_line = line
                        break
                assert '"type"' in first_line and "state" in first_line
    finally:
        server.should_exit = True
        await asyncio.sleep(0.2)
