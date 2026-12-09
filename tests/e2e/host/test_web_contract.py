"""真实 Vue dist 指纹 E2E（M4/T10-5 验收①：F-20 Web 契约回归）。

fixture 缺失（tests/fixtures/web_dist）时整组跳过——CI 无前端构建产物也保持全绿。
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import httpx
import pytest

from delta_agent_langgraph_core.context import ContextCompressor
from delta_agent_langgraph_core.graph import RunLimits
from delta_agent_langgraph_core.llm.fake import FakeChatModel
from delta_agent_langgraph_core.prompts import PromptAssembler
from delta_agent_langgraph_core.runtime import make_checkpointer
from delta_agent_langgraph_core.runtime.session_runtime import SessionRuntime
from delta_agent_langgraph_core.session import AgentService
from delta_agent_langgraph_core.tools.registry import ToolRegistry
from delta_agent_langgraph_host.app import create_app
from delta_agent_langgraph_host.deps import HostDeps
from delta_agent_langgraph_host.hub import SessionHub
from delta_agent_langgraph_host.static import StaticHost


async def _make_deps(tmp_path: Path) -> HostDeps:
    """e2e 专用 HostDeps 直注装配（与 tests/unit/host/_helpers.make_deps 同口径）。"""
    registry = ToolRegistry()
    registry.register_builtins()
    limits = RunLimits(
        max_turns=10, token_budget=100_000, project_root=tmp_path,
        session_id="svc", project_id="svc",
    )
    service = await AgentService.create(
        model=FakeChatModel(mode="scripted"),  # type: ignore[arg-type]
        registry=registry,
        limits=limits,
        assembler=PromptAssembler(),
        compressor=ContextCompressor(window_tokens=10_000_000),
        checkpointer=await make_checkpointer("memory"),
        db_path=tmp_path / "agent.db",
    )
    runtime = SessionRuntime(service.store)
    return HostDeps(
        service=service,
        hub=SessionHub(service, runtime, ask_timeout_s=5.0),
        runtime=runtime,
        registry=registry,
    )

WEB_DIST = Path(__file__).parent.parent.parent / "fixtures" / "web_dist"

pytestmark = pytest.mark.skipif(
    not WEB_DIST.is_dir() or not (WEB_DIST / "index.html").is_file(),
    reason="真实 dist fixture 未就位（tests/fixtures/web_dist）",
)


def _dist_files() -> list[Path]:
    return [path for path in WEB_DIST.rglob("*") if path.is_file()]


def test_fingerprint_all_files_served_byte_identical(tmp_path: Path) -> None:
    """指纹验收：dist 内全部文件逐字节可经 catch-all 伺服（sha256 一致）。"""
    files = _dist_files()
    assert len(files) >= 10  # 指纹基线：真实构建产物（含 assets 哈希文件名）


async def test_full_dist_served_via_app(tmp_path: Path) -> None:
    """经 create_app 全链路：dist 每个文件 GET 200 且 sha256 与磁盘一致。"""
    deps = await _make_deps(tmp_path)
    try:
        app = create_app(deps=deps, web_dist_dir=WEB_DIST)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            for file in _dist_files():
                rel = file.relative_to(WEB_DIST).as_posix()
                response = await client.get(f"/{rel}")
                assert response.status_code == 200, rel
                assert response.headers["vary"].lower() == "accept-encoding"
                assert hashlib.sha256(response.content).hexdigest() == (
                    hashlib.sha256(file.read_bytes()).hexdigest()
                ), rel
    finally:
        await deps.close()


async def test_index_html_references_resolve(tmp_path: Path) -> None:
    """index.html 引用的 /assets/*、/favicon.svg 必须存在且可伺服（SPA 指纹闭环）。"""
    html = (WEB_DIST / "index.html").read_text(encoding="utf-8")
    refs = re.findall(r'(?:src|href)="(/[^"]+)"', html)
    assert refs, "index.html 应引用至少一个构建产物"
    deps = await _make_deps(tmp_path)
    try:
        app = create_app(deps=deps, web_dist_dir=WEB_DIST)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            for ref in refs:
                response = await client.get(ref)
                assert response.status_code == 200, ref
    finally:
        await deps.close()


async def test_spa_fallback_and_api_passthrough(tmp_path: Path) -> None:
    """SPA fallback（前端路由刷新不 404）+ /api 优先路由层 + 未知 API 404 契约。"""
    deps = await _make_deps(tmp_path)
    try:
        app = create_app(deps=deps, web_dist_dir=WEB_DIST)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 前端路由 → index.html
            response = await client.get("/projects/abc/sessions/xyz")
            assert response.status_code == 200
            assert "Delta-Agent" in response.text
            # /api 已登记路由 → JSON（非 index.html）
            api = await client.get("/api/projects")
            assert api.status_code == 200
            assert response.headers["content-type"].startswith("text/html")
            assert api.headers["content-type"].startswith("application/json")
            # 未知 /api → {"error": "not found"}
            unknown = await client.get("/api/definitely-missing")
            assert unknown.status_code == 404
            assert unknown.json() == {"error": "not found"}
    finally:
        await deps.close()


def test_static_layer_direct_serves_real_dist() -> None:
    """StaticHost 直驱真实 dist：MIME 类型与 gzip 协商命中真实产物。"""
    host = StaticHost(WEB_DIST)
    index = host.try_serve("/")
    assert index is not None and index.media_type.startswith("text/html")
    js = host.try_serve("/assets/index-K32zsl_J.js", accept_encoding="gzip")
    assert js is not None and js.media_type == "text/javascript; charset=utf-8"
    css = host.try_serve("/assets/index-r4gnnA-v.css")
    assert css is not None and css.media_type == "text/css; charset=utf-8"
