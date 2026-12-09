"""``delta-lg serve``：Web host 启动命令（M4/T10-1）。

本模块的「serve」指的是 host 进程入口（127.0.0.1 绑定 + uvicorn 托管事件循环），
不是 core 图执行（红线 8 不放宽：core 禁 print/stdio；启动横幅属 CLI print 合法层，
serve 命令内不再显式 asyncio.run——事件循环由 uvicorn.run 托管）。

dist 候选链：``--web-dist`` 显式参数 > ``./web-dist``（存在 index.html 时）> 无（仅 /api）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from delta_agent_langgraph_host.app import create_app
from delta_agent_langgraph_host.deps import build_deps

DEFAULT_PORT = 8108


def resolve_web_dist(explicit: str | None) -> Path | None:
    """dist 候选链解析（B3-4 口径）。"""
    if explicit:
        candidate = Path(explicit).expanduser()
        return candidate if candidate.is_dir() else None
    default = Path.cwd() / "web-dist"
    if (default / "index.html").is_file():
        return default
    return None


def serve(
    port: Annotated[int, typer.Option("--port", help="监听端口（默认 8108）")] = DEFAULT_PORT,
    web_dist: Annotated[
        str | None,
        typer.Option("--web-dist", help="Vue 构建产物目录（缺省探测 ./web-dist）"),
    ] = None,
    db: Annotated[
        str | None, typer.Option("--db", help="业务库路径（缺省 ~/.delta-lg/agent.db）")
    ] = None,
    permission: Annotated[
        str, typer.Option("--permission", help="初始权限档 plan|default|yolo")
    ] = "default",
    max_cost: Annotated[float, typer.Option("--max-cost", help="成本预算（USD）")] = 5.0,
    max_turns: Annotated[int, typer.Option("--max-turns", help="最大轮次")] = 50,
) -> None:
    """启动 Web host（仅绑定 127.0.0.1，无鉴权；A5-9 预留 DELTA_LG_AUTH_TOKEN）。"""
    import os

    import uvicorn

    dist_dir = resolve_web_dist(web_dist)
    db_path = Path(db).expanduser() if db else None
    auth_token = os.environ.get("DELTA_LG_AUTH_TOKEN", "")

    async def deps_factory():
        return await build_deps(
            permission=permission,
            max_cost=max_cost,
            max_turns=max_turns,
            db_path=db_path,
            web_dist_dir=dist_dir,
        )

    app = create_app(deps_factory=deps_factory, web_dist_dir=dist_dir, auth_token=auth_token)

    # 启动横幅（对齐 TS serve 口径：URL + 静态资源路径提示）
    print(f"delta-lg serve → http://127.0.0.1:{port}")
    if dist_dir is not None:
        print(f"web dist: {dist_dir}")
    else:
        print("web dist: 未发现构建产物（仅 /api 服务；--web-dist 可指定 Vue dist 目录）")
    if auth_token:
        print("auth: DELTA_LG_AUTH_TOKEN 已设置（/api/* 需 x-delta-auth）")

    uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")


__all__ = ["resolve_web_dist", "serve"]
