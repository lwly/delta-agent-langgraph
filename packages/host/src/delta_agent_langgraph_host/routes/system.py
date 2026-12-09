"""系统/杂项路由（A0.3 stub 档 + trash 组 + usage 聚合 P1 + 降级表）。"""

from __future__ import annotations

from fastapi import APIRouter, Request

from ..http import deps_of, error_response, read_json_body

router = APIRouter()

_DEGRADE = "能力未装配（本版仅交付核心域，详见 docs/tasks-t10-m4.md A0.3）"


@router.get("/api/tools")
async def list_tools(request: Request) -> dict:
    """工具清单（15 内置 + MCP 登记工具，按登记序）。"""
    deps = deps_of(request)
    entries = []
    for name in deps.registry.names():
        tool = deps.registry.get(name)
        if tool is not None:
            entries.append(
                {"name": tool.name, "description": tool.description, "danger": tool.danger}
            )
    return {"items": entries}


@router.get("/api/status")
async def status(request: Request) -> dict:
    """系统状态 stub（cron 面板消费：{cron:{running:false,mode:'off'}}）。"""
    del request
    return {"cron": {"running": False, "mode": "off"}}


@router.get("/api/plugins")
async def plugins(request: Request) -> dict:
    del request
    return {"plugins": [], "views": []}


@router.get("/api/experts")
async def experts(request: Request) -> dict:
    del request
    return {"experts": [], "errors": []}


@router.get("/api/external-agents")
async def external_agents(request: Request) -> dict:
    del request
    return {"agents": []}


@router.get("/api/sessions/{session_id}/expert")
async def session_expert(session_id: str, request: Request) -> dict:
    del session_id, request
    return {"bound": None, "missing": False, "mode_forced": False}


# ── 回收站组（A0.3 实现）────────────────────────────────────────────────────


@router.get("/api/trash")
async def trash_list(request: Request) -> list[dict]:
    """回收站条目（project + session 两类）。"""
    deps = deps_of(request)
    items = await deps.service.store.list_trash()
    return [
        {
            "kind": item.kind,
            "id": item.id,
            "name": item.name,
            "deleted_at": item.deleted_at,
            **({"project_id": item.project_id} if item.project_id else {}),
        }
        for item in items
    ]


@router.post("/api/trash/restore/{kind}/{item_id}")
async def trash_restore(kind: str, item_id: str, request: Request) -> dict:
    """从回收站恢复（kind = project | session）。"""
    if kind not in ("project", "session"):
        return error_response(400, "kind 必须是 project 或 session")
    deps = deps_of(request)
    ok = await deps.service.store.restore(kind, item_id)
    if not ok:
        return error_response(404, f"{kind} not found in trash")
    return {"ok": True}


@router.delete("/api/trash/{kind}/{item_id}")
async def trash_delete(kind: str, item_id: str, request: Request) -> dict:
    """回收站彻底清除（物理删除；项目级联物理删除全部会话）。"""
    if kind not in ("project", "session"):
        return error_response(400, "kind 必须是 project 或 session")
    deps = deps_of(request)
    ok = await deps.service.store.hard_delete(kind, item_id)
    if not ok:
        return error_response(404, f"{kind} not found")
    return {"ok": True}


@router.post("/api/trash/purge-batch")
async def trash_purge_batch(request: Request) -> dict:
    """回收站批量彻底清除（逐条处理，单条失败不影响其余条目）。"""
    deps = deps_of(request)
    body = await read_json_body(request)
    items = body.get("items")
    if not isinstance(items, list) or not items:
        return error_response(400, "items must contain at least one entry")
    trash_keys = {f"{item.kind}:{item.id}" for item in await deps.service.store.list_trash()}
    purged = 0
    failed: list[dict] = []
    for raw in items:
        if not isinstance(raw, dict) or raw.get("kind") not in ("project", "session"):
            failed.append({"kind": str(raw.get("kind", "")), "id": "", "error": "invalid kind"})
            continue
        kind = str(raw["kind"])
        item_id = str(raw.get("id", ""))
        if not item_id or f"{kind}:{item_id}" not in trash_keys:
            failed.append({"kind": kind, "id": item_id, "error": f"{kind} not found in trash"})
            continue
        try:
            if await deps.service.store.hard_delete(kind, item_id):
                purged += 1
            else:
                failed.append({"kind": kind, "id": item_id, "error": "purge failed"})
        except Exception as exc:  # noqa: BLE001 - 批量口径：单条失败不影响其余
            failed.append({"kind": kind, "id": item_id, "error": str(exc)})
    return {"purged": purged, "failed": failed}


# ── 用量聚合（P1 实现：usage 表聚合，结构对齐 client.ts UsageSummary）────────


def _range_start(range_param: str, now_text: str) -> str:
    """range → created_at 下界（today/7d/30d/all；ISO 字符串比较口径）。"""
    del now_text
    if range_param == "today":
        return _date_prefix(0)
    if range_param == "7d":
        return _date_prefix(-6)
    if range_param == "30d":
        return _date_prefix(-29)
    return ""


def _date_prefix(offset_days: int) -> str:
    from datetime import datetime, timedelta

    day = datetime.now().date() + timedelta(days=offset_days)
    return day.isoformat()


@router.get("/api/usage/summary")
async def usage_summary(
    request: Request, range: str | None = None, project: str | None = None
) -> dict:
    """用量汇总（range=today|7d|30d|all；by_project/by_model 聚合）。"""
    deps = deps_of(request)
    return await _usage_aggregate(deps, range or "all", project)


@router.get("/api/usage/sessions")
async def usage_sessions(
    request: Request, range: str | None = None, project: str | None = None
) -> dict:
    """按会话用量行（UsageSessions 形状）。"""
    deps = deps_of(request)
    conn = deps.service.store.conn
    start = _range_start(range or "all", "")
    sql = (
        "SELECT u.session_id AS session_id, s.project_id AS project_id, s.title AS title,"
        " s.model AS model, SUM(u.input_tokens) AS input_tokens,"
        " SUM(u.output_tokens) AS output_tokens, SUM(u.cost_usd) AS cost_usd,"
        " COUNT(*) AS turns"
        " FROM usage u LEFT JOIN sessions s ON s.id = u.session_id"
        " WHERE (:start = '' OR u.created_at >= :start)"
        " AND (:project = '' OR s.project_id = :project)"
        " GROUP BY u.session_id ORDER BY u.session_id"
    )
    async with conn.execute(sql, {"start": start, "project": project or ""}) as cursor:
        rows = await cursor.fetchall()
    items = [
        {
            "session_id": row["session_id"],
            "project_id": row["project_id"],
            "title": row["title"],
            "model": row["model"],
            "input_tokens": int(row["input_tokens"] or 0),
            "output_tokens": int(row["output_tokens"] or 0),
            "cost_usd": float(row["cost_usd"] or 0.0),
            "turns": int(row["turns"] or 0),
            "sessions": 1,
        }
        for row in rows
    ]
    return {"range": range or "all", "project": project, "items": items}


async def _usage_aggregate(deps: object, range_param: str, project: str | None) -> dict:
    """totals + by_project + by_model 三段聚合（UsageSummary 形状）。"""
    conn = deps.service.store.conn
    start = _range_start(range_param, "")
    base = (
        "SELECT {dim} AS dim, SUM(u.input_tokens) AS input_tokens,"
        " SUM(u.output_tokens) AS output_tokens, SUM(u.cost_usd) AS cost_usd,"
        " COUNT(*) AS turns, COUNT(DISTINCT u.session_id) AS sessions"
        " FROM usage u LEFT JOIN sessions s ON s.id = u.session_id"
        " WHERE (:start = '' OR u.created_at >= :start)"
        " AND (:project = '' OR s.project_id = :project)"
        " GROUP BY {dim}"
    )
    async with conn.execute(
        base.format(dim="s.project_id"), {"start": start, "project": project or ""}
    ) as cursor:
        project_rows = await cursor.fetchall()
    async with conn.execute(
        base.format(dim="u.model"), {"start": start, "project": project or ""}
    ) as cursor:
        model_rows = await cursor.fetchall()
    async with conn.execute(
        "SELECT SUM(u.input_tokens) AS input_tokens, SUM(u.output_tokens) AS output_tokens,"
        " SUM(u.cost_usd) AS cost_usd, COUNT(*) AS turns,"
        " COUNT(DISTINCT u.session_id) AS sessions"
        " FROM usage u LEFT JOIN sessions s ON s.id = u.session_id"
        " WHERE (:start = '' OR u.created_at >= :start)"
        " AND (:project = '' OR s.project_id = :project)",
        {"start": start, "project": project or ""},
    ) as cursor:
        totals_row = await cursor.fetchone()

    def _totals(row: object) -> dict:
        return {
            "input_tokens": int(row["input_tokens"] or 0),
            "output_tokens": int(row["output_tokens"] or 0),
            "cost_usd": float(row["cost_usd"] or 0.0),
            "turns": int(row["turns"] or 0),
            "sessions": int(row["sessions"] or 0),
        }

    totals = _totals(totals_row)
    by_project = []
    for row in project_rows:
        entry = _totals(row)
        entry["project_id"] = row["dim"]
        entry["project_name"] = row["dim"] or ""
        by_project.append(entry)
    by_model = []
    for row in model_rows:
        entry = _totals(row)
        entry["model"] = row["dim"] or ""
        by_model.append(entry)
    return {
        "range": range_param,
        "project": project,
        "totals": totals,
        "by_project": by_project,
        "by_model": by_model,
    }


# ── 设置 / 其余降级表 ────────────────────────────────────────────────────────


@router.get("/api/settings/budget")
async def get_budget(request: Request) -> dict:
    """会话预算设置读（stub：结构含 defaults）。"""
    del request
    return {
        "maxTokens": 200000,
        "maxCostUsd": 5.0,
        "defaults": {"maxTokens": 200000, "maxCostUsd": 5.0},
    }


@router.put("/api/settings/budget")
async def put_budget(request: Request) -> dict:
    del request
    return error_response(501, _DEGRADE)


@router.get("/api/settings/context-window")
async def get_context_window(request: Request) -> dict:
    del request
    return error_response(501, _DEGRADE)


@router.put("/api/settings/context-window")
async def put_context_window(request: Request) -> dict:
    del request
    return error_response(501, _DEGRADE)


@router.get("/api/mcp")
async def get_mcp(request: Request) -> dict:
    """MCP 配置面：P1 可选，默认 501 降级（A5-5）。"""
    del request
    return error_response(501, _DEGRADE)


@router.put("/api/mcp")
async def put_mcp(request: Request) -> dict:
    del request
    return error_response(501, _DEGRADE)


@router.api_route("/api/logs", methods=["GET"])
@router.api_route("/api/logs/{rest:path}", methods=["GET"])
async def logs(rest: str | None = None, request: Request = None) -> dict:  # type: ignore[assignment]
    del rest, request
    return error_response(501, _DEGRADE)


@router.api_route("/api/models/routing", methods=["GET", "PUT"])
async def models_routing(request: Request) -> dict:
    del request
    return error_response(501, _DEGRADE)


@router.api_route("/api/worker-tasks", methods=["GET"])
@router.api_route("/api/worker-tasks/{rest:path}", methods=["GET", "POST"])
async def worker_tasks(rest: str | None = None, request: Request = None) -> dict:  # type: ignore[assignment]
    del rest, request
    return error_response(501, _DEGRADE)


@router.api_route("/api/inbox", methods=["GET"])
@router.api_route("/api/inbox/{rest:path}", methods=["GET", "POST"])
async def inbox(rest: str | None = None, request: Request = None) -> dict:  # type: ignore[assignment]
    del rest, request
    return error_response(501, _DEGRADE)


@router.api_route("/api/router", methods=["GET", "POST"])
async def router_panel(request: Request) -> dict:
    del request
    return error_response(501, _DEGRADE)


@router.api_route("/api/browse", methods=["GET", "POST"])
async def browse(request: Request) -> dict:
    del request
    return error_response(501, _DEGRADE)


@router.api_route("/api/cron", methods=["GET"])
@router.api_route("/api/cron/{rest:path}", methods=["GET", "POST", "PUT", "DELETE"])
async def cron(rest: str | None = None, request: Request = None) -> dict:  # type: ignore[assignment]
    del rest, request
    return error_response(501, _DEGRADE)
