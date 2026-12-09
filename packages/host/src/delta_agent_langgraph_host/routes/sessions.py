"""会话 CRUD / meta / 消息分页 / 权限路由（A0.3 sessions.ts L32–218 契约）。"""

from __future__ import annotations

from fastapi import APIRouter, Request

from ..dto import chat_message, message_page_payload, message_row_with_seq, session_row
from ..http import deps_of, error_response, read_json_body

router = APIRouter()


@router.post("/api/projects/{project_id}/sessions")
async def create_session(project_id: str, request: Request) -> dict:
    """在项目下新建会话（可选 title / model / mode=react|plan_execute|multi_agent）。"""
    deps = deps_of(request)
    body = await read_json_body(request)
    project = await deps.service.store.get_project(project_id)
    if project is None or project.deleted_at is not None:
        return error_response(404, "project not found")
    mode = str(body.get("mode", "react"))
    if mode not in ("react", "plan_execute", "multi_agent"):
        return error_response(
            400, f"非法执行模式：{mode}（可选 react / plan_execute / multi_agent）"
        )
    row = await deps.service.store.create_session(
        project_id,
        title=str(body.get("title") or "New session"),
        mode=mode,
        model=str(body.get("model") or deps.service.model_name or ""),
    )
    return session_row(row)


@router.get("/api/projects/{project_id}/sessions")
async def list_sessions(
    project_id: str,
    request: Request,
    limit: str | None = None,
    before: str | None = None,
    kind: str | None = None,
) -> dict | list[dict]:
    """项目会话列表或游标分页（?limit=&before=&kind=chat）。"""
    deps = deps_of(request)
    store = deps.service.store
    project = await store.get_project(project_id)
    if project is None or project.deleted_at is not None:
        return error_response(404, "project not found")
    kinds = ["react", "plan_execute", "multi_agent"] if kind == "chat" else None
    if limit is not None:
        try:
            limit_n = max(1, min(200, int(limit)))
        except ValueError:
            limit_n = 50
        page = await store.list_sessions_page(
            project_id, limit=limit_n, before=before, kinds=kinds
        )
        return {
            "sessions": [session_row(s) for s in page["sessions"]],
            "has_more": bool(page["has_more"]),
            "next_cursor": page["next_cursor"],
        }
    rows = await store.list_sessions(project_id)
    return [session_row(row) for row in rows]


@router.get("/api/sessions/{session_id}")
async def get_session(session_id: str, request: Request) -> dict:
    """会话详情 + 全量消息历史。"""
    deps = deps_of(request)
    row = await deps.service.store.get_session(session_id)
    if row is None:
        return error_response(404, "session not found")
    messages = await deps.service.store.list_messages(session_id)
    return {
        "session": session_row(row),
        "messages": [chat_message(message) for message in messages],
    }


@router.get("/api/sessions/{session_id}/meta")
async def get_session_meta(session_id: str, request: Request) -> dict:
    """仅会话元信息（首屏历史走 messages 分页端点，F-53）。"""
    deps = deps_of(request)
    row = await deps.service.store.get_session(session_id)
    if row is None:
        return error_response(404, "session not found")
    return {"session": session_row(row)}


@router.get("/api/sessions/{session_id}/messages")
async def list_session_messages(
    session_id: str,
    request: Request,
    limit: str | None = None,
    before: str | None = None,
    after: str | None = None,
) -> dict:
    """消息历史游标分页（limit/before/after；tool 大输出摘要化 4000/1200）。"""
    deps = deps_of(request)
    store = deps.service.store
    row = await store.get_session(session_id)
    if row is None:
        return error_response(404, "session not found")
    try:
        limit_n = max(1, min(500, int(limit))) if limit else 50
    except ValueError:
        limit_n = 50
    before_n = int(before) if before is not None and before.lstrip("-").isdigit() else None
    after_n = int(after) if after is not None and after.lstrip("-").isdigit() else None
    page = await store.list_message_rows(
        session_id, limit=limit_n, before=before_n, after=after_n
    )
    items = [
        {"seq": entry["seq"], "message": chat_message(entry["message"])}
        for entry in page["items"]
    ]
    return message_page_payload(
        items, has_more=bool(page["has_more"]), next_before=page["next_before"]
    )


@router.get("/api/sessions/{session_id}/messages/{seq}/content")
async def get_message_content(session_id: str, seq: str, request: Request) -> dict:
    """tool_result 大字段懒加载：按 seq 取单条消息全文。"""
    deps = deps_of(request)
    if not seq.lstrip("-").isdigit():
        return error_response(400, "seq must be an integer")
    row = await deps.service.store.get_session(session_id)
    if row is None:
        return error_response(404, "session not found")
    message_row = await deps.service.store.get_message_by_seq(session_id, int(seq))
    if message_row is None:
        return error_response(404, "message not found")
    return message_row_with_seq(message_row)


@router.patch("/api/sessions/{session_id}")
async def patch_session(session_id: str, request: Request) -> dict:
    """改名 / 切模型（model 切换下一条消息生效，F-56 口径）。"""
    deps = deps_of(request)
    store = deps.service.store
    row = await store.get_session(session_id)
    if row is None:
        return error_response(404, "session not found")
    body = await read_json_body(request)
    title = body.get("title")
    model = body.get("model")
    await store.touch_session(
        session_id,
        title=str(title) if title is not None else None,
        model=str(model) if model is not None else None,
    )
    return {"ok": True}


@router.get("/api/sessions/{session_id}/permission")
async def get_permission(session_id: str, request: Request) -> dict:
    """会话级权限模式读取。"""
    deps = deps_of(request)
    row = await deps.service.store.get_session(session_id)
    if row is None:
        return error_response(404, "session not found")
    return {"mode": deps.hub.permission_mode(session_id)}


@router.patch("/api/sessions/{session_id}/permission")
async def patch_permission(session_id: str, request: Request) -> dict:
    """设置会话权限模式（yolo 需 confirmed=true 二次确认；非法 mode → 400）。"""
    deps = deps_of(request)
    row = await deps.service.store.get_session(session_id)
    if row is None:
        return error_response(404, "session not found")
    body = await read_json_body(request)
    mode = str(body.get("mode", ""))
    if mode not in ("plan", "default", "yolo"):
        return error_response(400, f"非法权限模式：{mode}（可选 plan / default / yolo）")
    if mode == "yolo" and body.get("confirmed") is not True:
        return error_response(
            400,
            "yolo 模式需二次确认：客户端需弹出确认框并在用户确认后携带 confirmed=true 重试",
        )
    deps.hub.set_permission_mode(session_id, mode)
    return {"ok": True, "mode": mode}


@router.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str, request: Request, hard: str | None = None) -> dict:
    """删除会话（执行中 409；?hard=true 物理删除）。"""
    deps = deps_of(request)
    store = deps.service.store
    row = await store.get_session(session_id)
    if row is None:
        return error_response(404, "session not found")
    if deps.hub.is_running(session_id):
        return error_response(409, "会话执行中，请先暂停或停止后再删除")
    deps.hub.abort(session_id)
    if hard == "true":
        await store.hard_delete("session", session_id)
    else:
        await store.soft_delete("session", session_id)
    return {"ok": True}
