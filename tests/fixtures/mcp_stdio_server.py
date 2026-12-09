"""最小 stdio MCP server（E2E/unit fixture）：echo 工具 + 启动计数日志（R13 断言）。

每次进程启动向 ``DELTA_MCP_START_LOG`` 指定文件追加一行 ``start:<pid>``；
调用方通过统计该文件行数断言「子进程只拉起一次」（R13，MCP 常驻会话）。

两个工具：
- ``echo``：原样回显（冒烟）；
- ``slow_echo``：sleep ``delay_ms`` 后回显（并行语义断言：两路并发耗时 ≈ max 而非 sum）。
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP

_START_LOG = os.environ.get("DELTA_MCP_START_LOG", "")
if _START_LOG:
    # 每次进程启动追加一行（含 pid），供测试断言子进程拉起次数
    with Path(_START_LOG).open("a", encoding="utf-8") as fh:
        fh.write(f"start:{os.getpid()}\n")

mcp = FastMCP("e2e")


@mcp.tool()
def echo(text: str) -> str:
    """原样回显文本（冒烟工具）。"""
    return f"echo:{text}"


@mcp.tool()
async def slow_echo(text: str, delay_ms: int = 0) -> str:
    """延迟 delay_ms 毫秒后回显文本（并行语义验证用；async 工具真正挂起）。"""
    if delay_ms > 0:
        await asyncio.sleep(delay_ms / 1000)
    return f"echo:{text}"


if __name__ == "__main__":
    mcp.run("stdio")
    sys.exit(0)
