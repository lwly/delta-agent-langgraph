"""host 路由注册出口（A0.3 三档处置：实现 / stub / 501·404 降级）。"""

from __future__ import annotations

from fastapi import FastAPI

from . import memory, projects, search, session_actions, sessions, skills, system

__all__ = ["register_all"]


def register_all(app: FastAPI) -> None:
    """按 A0.3 路由契约总表注册全部路由组。"""
    for module in (
        projects,
        sessions,
        session_actions,
        search,
        memory,
        skills,
        system,
    ):
        app.include_router(module.router)
