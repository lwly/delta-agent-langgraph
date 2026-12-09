"""项目组路由（A0.3 projects.ts L17–145 契约）。"""

from __future__ import annotations

import subprocess
from pathlib import Path

from fastapi import APIRouter, Request

from ..dto import project_row
from ..http import deps_of, error_response, read_json_body

router = APIRouter()

_IGNORED_DIRS = {
    "node_modules", ".git", "dist", "build", "coverage", ".turbo",
    "__pycache__", ".venv", "venv", ".next", ".cache", ".delta-lg",
}


async def _project_with_count(deps: object, project_id: str, *, chat_only: bool) -> dict | None:
    """项目行 + session_count（chat_only 只计未删 chat 会话）。"""
    store = deps.service.store  # type: ignore[attr-defined]
    row = await store.get_project(project_id)
    if row is None or row.deleted_at is not None:
        return None
    kinds = ["react", "plan_execute", "multi_agent"] if chat_only else None
    count = await store.count_sessions(project_id, kinds=kinds)
    return project_row(row, session_count=count)


@router.get("/api/projects")
async def list_projects(request: Request, session_kind: str | None = None) -> list[dict]:
    """项目列表（?session_kind=chat 只计 chat 会话）。"""
    deps = deps_of(request)
    chat_only = session_kind == "chat"
    store = deps.service.store
    rows = await store.list_projects()
    out: list[dict] = []
    for row in rows:
        kinds = ["react", "plan_execute", "multi_agent"] if chat_only else None
        count = await store.count_sessions(row.id, kinds=kinds)
        out.append(project_row(row, session_count=count))
    return out


@router.post("/api/projects")
async def create_project(request: Request) -> dict:
    """注册或复用项目（body.root 必填；ensure_project 口径：缺失创建/软删复活）。"""
    deps = deps_of(request)
    body = await read_json_body(request)
    root = str(body.get("root", "")).strip()
    if not root:
        return error_response(400, "root is required")
    resolved = str(Path(root).resolve())
    project_id = await deps.service.ensure_project(resolved)
    row = await deps.service.store.get_project(project_id)
    if row is None:
        return error_response(500, "project create failed")
    return project_row(row, session_count=0)


@router.delete("/api/projects/{project_id}")
async def delete_project(project_id: str, request: Request) -> dict:
    """删除项目（confirmName 校验项目名；级联软删其全部会话）。"""
    deps = deps_of(request)
    store = deps.service.store
    body = await read_json_body(request)
    row = await store.get_project(project_id)
    if row is None:
        return error_response(404, "project not found")
    confirm_name = str(body.get("confirmName", ""))
    if confirm_name != row.name:
        return error_response(400, "confirmName does not match project name")
    for session in await store.list_sessions(project_id):
        if deps.hub.is_running(session.id):
            deps.hub.abort(session.id)
        hard = body.get("hard") is True
        if hard:
            await store.hard_delete("session", session.id)
        else:
            await store.soft_delete("session", session.id)
    if body.get("hard") is True:
        await store.hard_delete("project", project_id)
    else:
        await store.soft_delete("project", project_id)
    return {"ok": True}


@router.post("/api/projects/{project_id}/rename")
async def rename_project(project_id: str, request: Request) -> dict:
    """侧栏重命名（仅显示名）。"""
    deps = deps_of(request)
    body = await read_json_body(request)
    name = str(body.get("name", "")).strip()
    if not name:
        return error_response(400, "项目名不能为空")
    store = deps.service.store
    row = await store.get_project(project_id)
    if row is None:
        return error_response(404, "project not found")
    await store.rename_project(project_id, name)
    return {"id": project_id, "name": name}


@router.get("/api/projects/{project_id}/files")
async def project_files(project_id: str, request: Request, q: str | None = None) -> dict:
    """Composer @ 文件引用候选（项目根内相对路径；忽略目录从简）。"""
    deps = deps_of(request)
    store = deps.service.store
    row = await store.get_project(project_id)
    if row is None or row.deleted_at is not None:
        return error_response(404, "project not found")
    root = Path(row.root_path)
    needle = (q or "").strip().lower()
    files: list[str] = []
    if root.is_dir():
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            if any(part in _IGNORED_DIRS for part in path.parts):
                continue
            if needle and needle not in rel.lower():
                continue
            files.append(rel)
            if len(files) >= 200:
                break
    return {"files": files}


@router.post("/api/projects/{project_id}/reveal")
async def reveal_project(project_id: str, request: Request) -> dict:
    """在系统文件管理器中打开项目目录。"""
    deps = deps_of(request)
    row = await deps.service.store.get_project(project_id)
    if row is None:
        return error_response(404, "project not found")
    directory = Path(row.root_path)
    if not directory.is_dir():
        return error_response(400, f"目录不存在：{directory}")
    import sys

    cmd = {"Darwin": "open", "Windows": "explorer"}.get(sys.platform) or "xdg-open"
    try:
        subprocess.Popen(  # noqa: S603
            [cmd, str(directory)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        return error_response(500, "无法打开文件管理器")
    return {"ok": True}


@router.get("/api/projects/{project_id}/activity")
@router.get("/api/projects/{project_id}/activity/stream")
async def project_activity(project_id: str, request: Request) -> dict:
    """项目级 activity 聚合：501 降级（A0.3：无消费方在主链路）。"""
    del project_id, request
    return {"error": "项目 activity 聚合能力未装配"}
