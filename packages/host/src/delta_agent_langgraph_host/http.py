"""HTTP 助手：依赖取值 / 统一错误形状 / JSON body 读取（路由层共用）。

独立成模块避免 app ↔ routes 循环导入（app 注册 routes，routes 只依赖本模块）。
"""

from __future__ import annotations

from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse

from .deps import HostDeps

__all__ = ["deps_of", "error_json", "error_response", "read_json_body"]


def deps_of(request: Request) -> HostDeps:
    """取请求级依赖集（路由统一入口；app.state.deps 由 create_app/lifespan 注入）。"""
    return request.app.state.deps  # type: ignore[no-any-return]


def error_response(status_code: int, message: str) -> JSONResponse:
    """统一错误形状 ``{"error": message}``（TS 契约，非 {code,data,message}）。"""
    return JSONResponse(status_code=status_code, content={"error": message})


def error_json(status_code: int, message: str) -> dict[str, str]:
    """降级表 / 直接 return 的错误载荷（FastAPI dict 返回为 200 时配合手动状态码）。"""
    return {"error": message}


async def read_json_body(request: Request) -> dict[str, Any]:
    """读 JSON body（空 body / 非 dict 容错为 {}）。"""
    try:
        payload = await request.json()
    except Exception:  # noqa: BLE001 - 空 body / 非 JSON
        return {}
    return payload if isinstance(payload, dict) else {}
