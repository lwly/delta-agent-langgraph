"""delta-lg CLI 入口：typer app 注册 chat / run / resume / models / mcp。

本模块的「入口」指的是进程级命令分发（唯一 asyncio.run 所在命令层），
不是 core 的图执行。
"""

from __future__ import annotations

import typer

from .commands.chat import chat
from .commands.mcp import app as mcp_app
from .commands.models import app as models_app
from .commands.replay import replay
from .commands.resume import resume
from .commands.run import run
from .commands.serve import serve

app = typer.Typer(
    name="delta-lg",
    help="delta-agent LangGraph 版命令行",
    no_args_is_help=True,
)
app.command(name="chat")(chat)
app.command(name="run")(run)
app.command(name="resume")(resume)
app.command(name="serve")(serve)
app.command(name="replay")(replay)
app.add_typer(models_app, name="models")
app.add_typer(mcp_app, name="mcp")


def main() -> None:
    """typer 入口（pyproject [project.scripts] 指向此处）。"""
    app()


if __name__ == "__main__":
    main()
