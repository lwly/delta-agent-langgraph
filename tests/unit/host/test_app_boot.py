"""create_app 装配单测（M4/T10-4：错误形状 / 鉴权中间件 / catch-all / deps_factory）。"""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from ._helpers import make_client, make_deps


async def test_missing_deps_raises() -> None:
    """deps 与 deps_factory 皆缺省 → 装配拒绝（防静默裸 app）。"""
    from delta_agent_langgraph_host.app import create_app

    with pytest.raises(ValueError):
        create_app()


async def test_error_shape_unified(tmp_path: Path) -> None:
    """错误形状统一 ``{"error": "<message>"}``（TS client.ts L262 契约）。"""
    async with make_client(tmp_path) as (client, _deps):
        # 404 路由兜底（catch-all，无 dist → not found）
        response = await client.get("/api/definitely-not-a-route")
        assert response.status_code == 404
        assert response.json() == {"error": "not found"}
        # session_not_found DeltaError → 404
        response = await client.get("/api/sessions/ghost-session")
        assert response.status_code == 404
        assert response.json() == {"error": "session not found"}
        # 校验错误 → 400
        response = await client.post("/api/projects", json={"unexpected": 1})
        assert response.status_code == 400
        assert "error" in response.json()


async def test_auth_middleware(tmp_path: Path) -> None:
    """A5-9：默认无鉴权；设置 token 后 /api/* 校验 x-delta-auth 与 ?auth=。"""
    async with make_client(tmp_path) as (client, _deps):
        response = await client.get("/api/projects")
        assert response.status_code == 200  # 默认 token 空 → 不启用
    async with make_client(tmp_path, auth_token="secret") as (client, _deps):
        denied = await client.get("/api/projects")
        assert denied.status_code == 401 and denied.json() == {"error": "unauthorized"}
        header_ok = await client.get("/api/projects", headers={"x-delta-auth": "secret"})
        assert header_ok.status_code == 200
        query_ok = await client.get("/api/projects", params={"auth": "secret"})
        assert query_ok.status_code == 200
        # 非 /api 路径不受鉴权（静态/catch-all）
        static_path = await client.get("/")
        assert static_path.status_code == 404  # 无 dist → not found，而非 401


async def test_deps_factory_lifespan(tmp_path: Path) -> None:
    """lifespan 惰性装配：deps_factory 在启动时执行、收尾关闭（serve 进程口径）。"""
    from delta_agent_langgraph_host.app import create_app

    factory_calls: list[int] = []

    async def factory() -> object:
        factory_calls.append(1)
        return await make_deps(tmp_path)

    app = create_app(deps_factory=factory)  # type: ignore[arg-type]
    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/api/projects")
            assert response.status_code == 200
            assert factory_calls == [1]


async def test_catch_all_serves_static(tmp_path: Path) -> None:
    """catch_all：有 dist 时伺服静态资源（web_dist_dir 注入口径）。"""
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html>web</html>", encoding="utf-8")
    deps = await make_deps(tmp_path)
    try:
        from delta_agent_langgraph_host.app import create_app

        app = create_app(deps=deps, web_dist_dir=dist)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/")
            assert response.status_code == 200
            assert "web" in response.text
            # /api 仍优先路由层
            api = await client.get("/api/projects")
            assert api.status_code == 200 and isinstance(api.json(), list)
    finally:
        await deps.close()


async def test_host_deps_close(tmp_path: Path) -> None:
    """HostDeps.close：资源收尾 + service.close（幂等口径）。"""
    deps = await make_deps(tmp_path)
    await deps.close()
    await deps.close()  # 二次 close 不炸
