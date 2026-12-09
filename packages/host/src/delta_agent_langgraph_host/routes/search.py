"""检索路由（A0.3 search.ts：/api/search 标题检索 + /api/search/messages 全文）。"""

from __future__ import annotations

from fastapi import APIRouter, Request

from ..dto import session_row
from ..http import deps_of

router = APIRouter()


@router.get("/api/search")
async def search_sessions(request: Request, q: str | None = None) -> list[dict]:
    """会话标题检索（LIKE；仅未删除会话）。"""
    deps = deps_of(request)
    rows = await deps.service.store.search_sessions_by_title(q or "")
    return [session_row(row) for row in rows]


@router.get("/api/search/messages")
async def search_messages(
    request: Request, q: str | None = None, mode: str | None = None, limit: str | None = None
) -> list[dict]:
    """F-17 对话检索：FTS5+LIKE 兜底，semantic 降级全文（P1-04 口径）。

    MessageHit DTO：messageId=seq、sessionTitle join、snippet、via='fulltext'。
    """
    del mode  # auto/fulltext 均走全文通道；semantic 占位恒空（SearchService.semantic）
    deps = deps_of(request)
    query = (q or "").strip()
    if not query:
        return []
    try:
        limit_n = max(1, min(100, int(limit))) if limit else 20
    except ValueError:
        limit_n = 20
    from delta_agent_langgraph_core.session.search import SearchService

    service = SearchService(deps.service.store.conn)
    hits = await service.search(query, limit=limit_n)
    out: list[dict] = []
    for hit in hits:
        session = await deps.service.store.get_session(hit.session_id)
        snippet = _snippet(hit.content, query)
        out.append(
            {
                "messageId": hit.seq,
                "sessionId": hit.session_id,
                "sessionTitle": session.title if session is not None else "",
                "role": hit.role,
                "content": hit.content,
                "snippet": snippet,
                "at": hit.created_at,
                "score": 1.0,
                "via": "fulltext",
            }
        )
    return out


def _snippet(content: str, query: str, *, width: int = 160) -> str:
    """命中词附近片段（无命中位置则取头部）。"""
    lowered = content.lower()
    index = lowered.find(query.lower())
    if index < 0:
        return content[:width]
    start = max(0, index - width // 2)
    return content[start : start + width]
