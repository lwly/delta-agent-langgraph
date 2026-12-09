"""记忆面板路由（A0.3 memory.ts 契约 + A0.8 DTO 映射 + A5-6 审批裁决）。"""

from __future__ import annotations

from fastapi import APIRouter, Request

from delta_agent_langgraph_core.memory.store import USER_SCOPE, MemoryStore

from ..dto import memory_item
from ..http import deps_of, error_response, read_json_body

router = APIRouter()


def _store_of(deps: object) -> MemoryStore:
    """会话库共享连接上的 MemoryStore（host 单库单实例）。"""
    return MemoryStore(deps.service.store.conn)  # type: ignore[attr-defined]


def _scope_to_project_id(scope: str) -> str:
    """面板 scope → memories.project_id（'user' → USER_SCOPE；其余原样为项目 id）。"""
    return USER_SCOPE if scope == "user" else scope


@router.get("/api/memory")
async def list_memory(
    request: Request,
    scope: str | None = None,
    kind: str | None = None,
    status: str | None = None,
    q: str | None = None,
) -> dict:
    """记忆列表或召回预览（?q= → {hits}；否则 {items, usage?}）。"""
    store = _store_of(deps_of(request))
    if q:
        entries = await store.recall(q, project_id=None, limit=10)
        return {"hits": [memory_item(entry) for entry in entries]}
    project_id = _scope_to_project_id(scope) if scope else None
    entries = await store.list_entries(project_id=project_id, layer=kind)
    payload: dict = {"items": [memory_item(entry) for entry in entries]}
    if scope:
        payload["usage"] = await store.usage(project_id)
    return payload


@router.get("/api/memory/trash")
async def memory_trash(request: Request) -> list[dict]:
    """记忆回收站（软删除条目）。"""
    store = _store_of(deps_of(request))
    return [memory_item(entry) for entry in await store.list_trash()]


@router.get("/api/memory/export")
async def memory_export(request: Request, scope: str | None = None) -> list[dict]:
    """记忆导出 JSON（含软删条目）。"""
    store = _store_of(deps_of(request))
    project_id = _scope_to_project_id(scope) if scope else None
    return await store.export(project_id)


@router.post("/api/memory")
async def save_memory(request: Request) -> dict:
    """保存记忆（scope='user' → L1 save_fact；项目 scope → L3 save_note，A0.8 写入口）。"""
    store = _store_of(deps_of(request))
    body = await read_json_body(request)
    content = str(body.get("content", "")).strip()
    if not content:
        return error_response(400, "content is required")
    scope = str(body.get("scope", "user"))
    keywords = [
        part.strip()
        for part in str(body.get("keywords", "")).replace("，", ",").split(",")
        if part.strip()
    ]
    if scope == "user":
        entry = await store.save(USER_SCOPE, "l1", content, keywords or None)
    else:
        entry = await store.save(scope, "l3", content, keywords or None)
    return {"ok": True, "action": "created", "id": entry.id, "evicted": []}


@router.post("/api/memory/recall")
async def recall_memory(request: Request) -> list[dict]:
    """记忆召回预览（评分附带；hits 顶到 MemoryItem.score）。"""
    store = _store_of(deps_of(request))
    body = await read_json_body(request)
    query = str(body.get("query", "")).strip()
    scopes = body.get("scopes") if isinstance(body.get("scopes"), list) else []
    top_k = body.get("topK", 5)
    try:
        top_k = max(1, min(50, int(top_k)))
    except (TypeError, ValueError):
        top_k = 5
    if not query:
        return []
    hits = await store.recall(query, project_id=None, limit=top_k)
    # scope 过滤：请求 scope 含 'user' 或未指定项目 → 含用户级；命中评分恒 1.0 占位
    # （评分已在 recall 副作用落库，TS MemoryHit.score 口径由本端点附带）
    wanted = {str(s) for s in scopes}
    out = []
    for index, entry in enumerate(hits):
        item = memory_item(entry, score=1.0 + (len(hits) - index) * 0.01)
        if wanted and "user" not in wanted and entry.project_id == USER_SCOPE:
            continue
        out.append(item)
    return out


@router.post("/api/memory/batch")
async def memory_batch(request: Request) -> dict:
    """批量采纳/拒绝/恢复（A5-6：approve=no-op、reject=软删、restore=恢复）。"""
    store = _store_of(deps_of(request))
    body = await read_json_body(request)
    action = str(body.get("action", ""))
    ids = body.get("ids")
    if action not in ("approve", "reject", "restore") or not isinstance(ids, list) or not ids:
        return error_response(
            400,
            "action must be approve, reject, or restore and ids must contain 1-512 ids",
        )
    results = []
    for entry_id in {str(item) for item in ids}:
        if action == "approve":
            results.append({"id": entry_id, "ok": True})  # no-op（全部 confirmed）
        elif action == "reject":
            results.append({"id": entry_id, "ok": await store.remove(entry_id)})
        else:
            results.append({"id": entry_id, "ok": await store.restore(entry_id)})
    return {"ok": all(item["ok"] for item in results), "results": results}


@router.post("/api/memory/{entry_id}/approve")
async def approve_memory(entry_id: str, request: Request) -> dict:
    """批准记忆（A5-6：本版无 pending 流，恒 no-op {ok:true}）。"""
    del entry_id, request
    return {"ok": True}


@router.post("/api/memory/{entry_id}/reject")
async def reject_memory(entry_id: str, request: Request) -> dict:
    """拒绝记忆（A5-6：软删进记忆回收站，可 restore）。"""
    store = _store_of(deps_of(request))
    return {"ok": await store.remove(entry_id)}


@router.post("/api/memory/{entry_id}/restore")
async def restore_memory(entry_id: str, request: Request) -> dict:
    """从回收站恢复记忆。"""
    store = _store_of(deps_of(request))
    return {"ok": await store.restore(entry_id)}


@router.patch("/api/memory/{entry_id}")
async def update_memory(entry_id: str, request: Request) -> dict:
    """编辑记忆（content / keywords；kind 仅展示标签不改层）。"""
    store = _store_of(deps_of(request))
    body = await read_json_body(request)
    keywords = body.get("keywords")
    parsed_keywords = None
    if keywords is not None:
        parsed_keywords = [
            part.strip()
            for part in str(keywords).replace("，", ",").split(",")
            if part.strip()
        ]
    entry = await store.update(
        entry_id,
        content=str(body["content"]) if body.get("content") is not None else None,
        keywords=parsed_keywords,
    )
    if entry is None:
        return error_response(404, "memory not found")
    return {"ok": True}


@router.delete("/api/memory/{entry_id}")
async def delete_memory(entry_id: str, request: Request, hard: str | None = None) -> dict:
    """停用/删除记忆（?hard=true 物理删除；默认软删进回收站）。"""
    store = _store_of(deps_of(request))
    if hard == "true":
        return {"ok": await store.hard_remove(entry_id)}
    return {"ok": await store.remove(entry_id)}
