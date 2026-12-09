"""Skills 路由（A0.3 skills.ts 契约 + A0.9 双层发现口径）。

层级：user（``~/.delta-lg/skills``）< project（``<root>/.delta-lg/skills``），
同名项目级覆盖用户级；builtin 层恒空数组。skill-hub/market 市场面 501 降级。
"""

from __future__ import annotations

import shutil
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from delta_agent_langgraph_core.skills.layered import SkillState
from delta_agent_langgraph_core.skills.loader import SKILL_FILE, parse_skill_md
from delta_agent_langgraph_shared import ConfigDirs

from ..dto import skill_view
from ..http import deps_of, error_response, read_json_body

router = APIRouter()


async def _project_root(deps: object, project_id: str | None) -> Path | None:
    """projectId → 项目根目录（异步查询）。"""
    if not project_id:
        return None
    row = await deps.service.store.get_project(project_id)  # type: ignore[attr-defined]
    if row is None or row.deleted_at is not None:
        return None
    return Path(row.root_path)


@router.get("/api/skills")
async def list_skills(request: Request, projectId: str | None = None) -> dict:
    """技能候选（双层发现，只读元数据 {skills, errors}）。"""
    deps = deps_of(request)
    root = await _project_root(deps, projectId)
    if projectId and root is None:
        return error_response(404, "project not found")
    state = SkillState(root)
    errors: list[str] = []
    skills = [
        {"name": skill.name, "description": skill.description, "layer": skill.source}
        for skill in state.all_defs()
    ]
    return {"skills": skills, "errors": errors}


@router.get("/api/skills/detail")
async def skills_detail(request: Request, projectId: str | None = None) -> dict:
    """分层原始发现 + 合并视图（layers/availability/shadowing；builtin 恒空）。"""
    deps = deps_of(request)
    root = await _project_root(deps, projectId)
    if projectId and root is None:
        return error_response(404, "project not found")
    dirs = {
        "builtin": None,
        "user": str(ConfigDirs.user_file("skills")),
        "project": str(ConfigDirs.project_file(root, "skills")) if root else None,
    }
    errors: list[str] = []
    per_layer: dict[str, list[dict]] = {"builtin": [], "user": [], "project": []}
    by_name: dict[str, dict] = {}
    availability: dict[str, list[str]] = {}
    for layer in ("builtin", "user", "project"):
        base = dirs[layer]
        if layer == "builtin" or not base:
            continue
        base_path = Path(base)
        if not base_path.is_dir():
            continue
        for skill_dir in sorted(base_path.iterdir()):
            skill_file = skill_dir / SKILL_FILE
            if not skill_dir.is_dir() or not skill_file.is_file():
                continue
            try:
                text = skill_file.read_text(encoding="utf-8")
            except OSError as exc:
                errors.append(f"{skill_dir.name}: {exc}")
                continue
            skill = parse_skill_md(text, skill_file, layer)
            prev = by_name.get(skill.name)
            view = skill_view(skill, shadowing=prev["layer"] if prev else None)
            per_layer[layer].append(view)
            by_name[skill.name] = view
            availability.setdefault(skill.name, []).append(layer)
    return {
        "skills": list(by_name.values()),
        "layers": per_layer,
        "availability": availability,
        "errors": errors,
    }


@router.post("/api/skills/{name}")
async def save_skill(name: str, request: Request) -> dict:
    """新建/覆盖用户级或项目级 Skill（SKILL.md 写盘，frontmatter 含 triggers/toolsAllowlist）。"""
    deps = deps_of(request)
    body = await read_json_body(request)
    scope = str(body.get("scope", ""))
    if scope not in ("user", "project"):
        return error_response(400, "scope 必须是 user 或 project")
    root = await _project_root(deps, str(body.get("projectId") or "") or None)
    if scope == "project" and root is None:
        return error_response(404, "project not found")
    if not _valid_name(name):
        return error_response(400, "Skill 名称只能包含字母、数字、连字符与下划线")
    base = (
        ConfigDirs.user_file("skills")
        if scope == "user"
        else ConfigDirs.project_file(root, "skills")
    )
    skill_dir = base / name
    try:
        skill_dir.mkdir(parents=True, exist_ok=True)
        (skill_dir / SKILL_FILE).write_text(_render_skill_md(body), encoding="utf-8")
    except OSError as exc:
        return error_response(400, str(exc))
    return {"ok": True, "path": str(skill_dir / SKILL_FILE)}


@router.delete("/api/skills/{name}")
async def delete_skill(name: str, request: Request, scope: str | None = None) -> dict:
    """删除用户级/项目级 Skill（整目录移除）。"""
    deps = deps_of(request)
    if scope not in ("user", "project"):
        return error_response(400, "scope 必须是 user 或 project")
    root = await _project_root(deps, request.query_params.get("projectId"))
    if scope == "project" and root is None:
        return error_response(404, "project not found")
    if not _valid_name(name):
        return error_response(400, "Skill 名称非法")
    base = (
        ConfigDirs.user_file("skills")
        if scope == "user"
        else ConfigDirs.project_file(root, "skills")
    )
    skill_dir = base / name
    if not skill_dir.is_dir():
        return error_response(404, f"Skill 不存在：{name}")
    shutil.rmtree(skill_dir, ignore_errors=True)
    return {"ok": True}


# ── 市场面：501 降级（A0.3 skill-hub/market 档）─────────────────────────────


@router.api_route("/api/skill-hub", methods=["GET"])
@router.api_route("/api/skill-hub/{rest:path}", methods=["GET", "POST", "PUT"])
async def skill_hub(rest: str | None = None, request: Request = None) -> JSONResponse:  # type: ignore[assignment]
    """技能市场能力未装配（A0.3/B3-2：501 降级档）。"""
    del rest, request
    return error_response(501, "技能市场能力未装配")


@router.api_route("/api/market", methods=["GET"])
@router.api_route("/api/market/{rest:path}", methods=["GET", "POST"])
async def market(rest: str | None = None, request: Request = None) -> JSONResponse:  # type: ignore[assignment]
    """技能市场能力未装配（A0.3/B3-2：501 降级档）。"""
    del rest, request
    return error_response(501, "技能市场能力未装配")


def _valid_name(name: str) -> bool:
    return bool(name) and all(
        ch.isalnum() or ch in ("-", "_") for ch in name
    )


def _render_skill_md(body: dict) -> str:
    """面板写盘 SKILL.md（frontmatter：description/triggers/toolsAllowlist + 正文）。"""
    description = str(body.get("description", "")).replace("\n", " ")
    triggers = body.get("triggers") or []
    tools = body.get("toolsAllowlist") or []
    triggers_text = (
        ",".join(str(item) for item in triggers) if isinstance(triggers, list) else str(triggers)
    )
    tools_text = (
        ",".join(str(item) for item in tools) if isinstance(tools, list) else str(tools)
    )
    body_text = str(body.get("body", ""))
    frontmatter = [f"description: {description}"]
    if triggers_text:
        frontmatter.append(f"triggers: {triggers_text}")
    if tools_text:
        frontmatter.append(f"toolsAllowlist: {tools_text}")
    return "---\n" + "\n".join(frontmatter) + "\n---\n\n" + body_text + "\n"
