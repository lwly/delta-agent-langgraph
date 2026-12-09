"""create_app：FastAPI 应用装配（路由注册 + 错误形状 + 降级 + 静态托管）。

错误形状统一 ``{"error": "<message>"}``（TS 契约，client.ts L262 按此解析），
**不是** ``{code,data,message}``。deps 可同步注入（测试）或经 lifespan 惰性
装配（serve 进程：aiosqlite 连接必须绑定 uvicorn 事件循环）。
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from delta_agent_langgraph_shared import DeltaError

from .deps import HostDeps, build_deps
from .http import error_response
from .routes import register_all
from .static import StaticHost

__all__ = ["create_app", "default_deps_factory"]


def create_app(
    deps: HostDeps | None = None,
    deps_factory: Callable[[], Awaitable[HostDeps]] | None = None,
    *,
    web_dist_dir: Path | None = None,
    auth_token: str = "",
) -> FastAPI:
    """装配 FastAPI 应用。

    Args:
        deps: 完整装配的依赖集（测试直注）。
        deps_factory: 惰性装配工厂（serve 进程；lifespan 内执行）。
        web_dist_dir: Vue 构建产物目录（缺省不托管静态资源）。
        auth_token: 预留鉴权（A5-9：默认空 = 无鉴权；设置后 /api/* 校验）。
    """
    if deps is None and deps_factory is None:
        raise ValueError("create_app 需要 deps 或 deps_factory 之一")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if deps_factory is not None:
            app.state.deps = await deps_factory()
        try:
            yield
        finally:
            installed = getattr(app.state, "deps", None)
            if installed is not None:
                await installed.close()

    app = FastAPI(title="delta-agent-langgraph host", lifespan=lifespan)
    if deps is not None:
        app.state.deps = deps
    app.state.static_host = StaticHost(web_dist_dir)
    app.state.auth_token = auth_token

    _register_error_handlers(app)
    _register_auth_middleware(app)
    register_all(app)
    _register_catch_all(app)
    return app


def deps_of(request: Request) -> HostDeps:
    """取请求级依赖集（路由统一入口）。"""
    return request.app.state.deps  # type: ignore[no-any-return]


def _register_error_handlers(app: FastAPI) -> None:
    """HTTPException / 校验错误 / DeltaError / 兜底异常 → ``{"error"}`` 形状。"""

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        detail = exc.detail if isinstance(exc.detail, str) else "error"
        return error_response(exc.status_code, detail)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        return error_response(400, str(exc.errors()[:1]))

    @app.exception_handler(DeltaError)
    async def delta_error(_: Request, exc: DeltaError) -> JSONResponse:
        status = 404 if exc.code == "session_not_found" else 400
        return error_response(status, exc.message)

    @app.exception_handler(Exception)
    async def fallback_error(_: Request, exc: Exception) -> JSONResponse:
        if isinstance(exc, asyncio.CancelledError):
            raise exc
        return error_response(500, str(exc))


def _register_auth_middleware(app: FastAPI) -> None:
    """A5-9 预留鉴权：token 为空不启用（默认）；启用后 /api/* 校验 x-delta-auth/?auth=。"""

    @app.middleware("http")
    async def auth_guard(request: Request, call_next: Any) -> Response:
        token = getattr(request.app.state, "auth_token", "")
        path = request.url.path
        if token and (path == "/api" or path.startswith("/api/")):
            provided = request.headers.get("x-delta-auth") or request.query_params.get("auth")
            if provided != token:
                return error_response(401, "unauthorized")
        return await call_next(request)


def _register_catch_all(app: FastAPI) -> None:
    """静态托管 + 未登记 /api 路由 404 ``{"error":"not found"}``（路由表兜底）。"""

    @app.get("/{full_path:path}")
    @app.head("/{full_path:path}")
    async def catch_all(full_path: str, request: Request) -> Response:
        static_host: StaticHost = request.app.state.static_host
        accept_encoding = request.headers.get("accept-encoding", "")
        response = static_host.try_serve(
            f"/{full_path}" if full_path else "/",
            method=request.method,
            accept_encoding=accept_encoding,
        )
        if response is not None:
            return response
        return error_response(404, "not found")


async def default_deps_factory(**kwargs: Any) -> HostDeps:
    """serve 进程缺省装配工厂（uvicorn 事件循环内执行）。"""
    return await build_deps(**kwargs)
