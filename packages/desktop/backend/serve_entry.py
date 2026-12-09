"""PyInstaller 打包入口：独立后端二进制（delta-lg-backend）。

复用 ``delta-lg serve`` 的全部逻辑（FastAPI + uvicorn + 静态托管 + /api + SSE），
仅换成 argparse 直连（避免把 typer/click/rich 全量打进去，减小包体）。

用法：delta-lg-backend --port <int> --web-dist <dir> [--db <path>]
"""

from __future__ import annotations

import argparse

from delta_agent_langgraph_cli.commands.serve import serve


def main() -> None:
    parser = argparse.ArgumentParser(prog="delta-lg-backend", description="delta-agent-langgraph Web host")
    parser.add_argument("--port", type=int, default=8108)
    parser.add_argument("--web-dist", default=None, help="Vue 构建产物目录")
    parser.add_argument("--db", default=None, help="业务库路径")
    args = parser.parse_args()
    serve(port=args.port, web_dist=args.web_dist, db=args.db)


if __name__ == "__main__":
    main()
