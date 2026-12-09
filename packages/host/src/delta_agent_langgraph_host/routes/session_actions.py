"""会话动作路由：send/abort/pause/confirm/answer/events(SSE)/runs/降级档。

A0.3 sessions-detail.ts 契约；fork/export/git 等不在 M4 范围 → 404/501 降级。
"""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from ..dto import run_summaries_payload, run_timeline_payload
from ..http import deps_of, error_response, read_json_body
from ..sse import SSE_PING_INTERVAL

router = APIRouter()

_SSE_HEADERS = {
    "cache-control": "no-cache",
    "connection": "keep-alive",
}


@router.post("/api/sessions/{session_id}/messages")
async def send_message(session_id: str, request: Request) -> dict:
    """发起一轮对话（202 后台运行，事件走 SSE；input 空 400；运行中 409）。"""
    deps = deps_of(request)
    body = await read_json_body(request)
    row = await deps.service.store.get_session(session_id)
    if row is None:
        return error_response(404, "session not found")
    user_input = str(body.get("input", ""))
    if not user_input.strip() and not isinstance(body.get("images"), list):
        return error_response(400, "input is required")
    if deps.hub.is_running(session_id):
        return error_response(409, "session is running")
    accepted = await deps.hub.send(session_id, user_input)
    if not accepted:
        return error_response(409, "session is running")
    return JSONResponse(status_code=202, content={"ok": True, "running": True})


@router.post("/api/sessions/{session_id}/abort")
async def abort_session(session_id: str, request: Request) -> dict:
    """中止当前运行。"""
    deps = deps_of(request)
    return {"ok": deps.hub.abort(session_id)}


@router.post("/api/sessions/{session_id}/pause")
async def pause_session(session_id: str, request: Request) -> dict:
    """暂停会话（A5-1：abort + status=paused；发消息即恢复；未运行 409）。"""
    deps = deps_of(request)
    row = await deps.service.store.get_session(session_id)
    if row is None:
        return error_response(404, "session not found")
    paused = await deps.hub.pause(session_id)
    if not paused:
        return error_response(409, "会话未在执行中，无需暂停")
    return {"ok": True}


@router.post("/api/sessions/{session_id}/confirm")
async def confirm_request(session_id: str, request: Request) -> dict:
    """确认卡回填（全量应答后由 hub 合成一次 resume；未知 requestId → 404）。"""
    deps = deps_of(request)
    body = await read_json_body(request)
    request_id = str(body.get("requestId", ""))
    decision = body.get("decision")
    if not isinstance(decision, dict):
        return error_response(400, "decision is required")
    ok = deps.hub.confirm(session_id, request_id, decision)
    if not ok:
        return error_response(404, "no pending confirm")
    return {"ok": True}


@router.post("/api/sessions/{session_id}/answer")
async def answer_question(session_id: str, request: Request) -> dict:
    """提问回填（ask_user 的 answer；未知 requestId → 404）。"""
    deps = deps_of(request)
    body = await read_json_body(request)
    request_id = str(body.get("requestId", ""))
    answer = str(body.get("answer", ""))
    ok = deps.hub.answer(session_id, request_id, answer)
    if not ok:
        return error_response(404, "no pending ask")
    return {"ok": True}


@router.get("/api/sessions/{session_id}/events")
async def session_events(session_id: str, request: Request) -> StreamingResponse:
    """SSE HubEvent 推送（连入首帧 state；此后逐事件；15s 心跳；关闭即退订）。"""
    deps = deps_of(request)
    hub = deps.hub
    channel = hub.subscribe(session_id)
    initial = {
        "type": "state",
        "running": hub.is_running(session_id),
        "paused": hub.is_paused(session_id),
    }

    async def generator():
        try:
            async for frame in channel.stream(initial, ping_interval=SSE_PING_INTERVAL):
                yield frame
        finally:
            hub.unsubscribe(session_id, channel)

    return StreamingResponse(
        generator(),
        media_type="text/event-stream",
        headers=_SSE_HEADERS,
    )


@router.get("/api/sessions/{session_id}/runs")
async def list_runs(session_id: str, request: Request) -> list[dict]:
    """F-18 会话回放：任务列表（按 user 消息切分）。"""
    deps = deps_of(request)
    row = await deps.service.store.get_session(session_id)
    if row is None:
        return error_response(404, "session not found")
    rows = await deps.service.store.list_messages_detailed(session_id)
    from delta_agent_langgraph_core.session.runs import build_run_summaries

    return run_summaries_payload(build_run_summaries(rows))


@router.get("/api/sessions/{session_id}/runs/{run_index}")
async def get_run_timeline(session_id: str, run_index: str, request: Request) -> dict:
    """F-18 会话回放：单次任务时间线（不存在 → 404 run not found）。"""
    deps = deps_of(request)
    if not run_index.lstrip("-").isdigit():
        return error_response(400, "run index must be an integer")
    row = await deps.service.store.get_session(session_id)
    if row is None:
        return error_response(404, "session not found")
    rows = await deps.service.store.list_messages_detailed(session_id)
    from delta_agent_langgraph_core.session.runs import build_run_timeline

    timeline = build_run_timeline(rows, int(run_index))
    payload = run_timeline_payload(timeline)
    if payload is None:
        return error_response(404, "run not found")
    return payload


@router.get("/api/running-sessions")
async def running_sessions(request: Request) -> dict:
    """in-process 运行注册表（{ids, projects}）。"""
    deps = deps_of(request)
    return deps.hub.running_sessions()


# ── M4 范围外：404/501 降级档（A0.3 会话动作组）─────────────────────────────


@router.post("/api/sessions/{session_id}/plan")
async def plan_decision(session_id: str, request: Request) -> dict:
    """计划审批回填：404 降级（本版无 plan 审批 interrupt）。"""
    del session_id, request
    return error_response(404, "no pending plan approval")


@router.post("/api/sessions/{session_id}/fork")
async def fork_session(session_id: str, request: Request) -> dict:
    del session_id, request
    return error_response(501, "会话分叉能力未装配")


@router.get("/api/sessions/{session_id}/export")
async def export_session(session_id: str, request: Request) -> dict:
    del session_id, request
    return error_response(501, "会话导出能力未装配")


@router.get("/api/sessions/{session_id}/git")
@router.post("/api/sessions/{session_id}/git")
async def session_git(session_id: str, request: Request) -> dict:
    del session_id, request
    return error_response(501, "git 状态能力未装配")


@router.get("/api/sessions/{session_id}/branches")
async def session_branches(session_id: str, request: Request) -> dict:
    del session_id, request
    return error_response(501, "分支列表能力未装配")


@router.post("/api/sessions/{session_id}/checkout")
async def session_checkout(session_id: str, request: Request) -> dict:
    del session_id, request
    return error_response(501, "分支切换能力未装配")


@router.post("/api/sessions/{session_id}/worktree")
async def session_worktree(session_id: str, request: Request) -> dict:
    del session_id, request
    return error_response(501, "worktree 能力未装配")


@router.post("/api/sessions/{session_id}/terminal")
async def session_terminal(session_id: str, request: Request) -> dict:
    del session_id, request
    return error_response(501, "终端能力未装配")


@router.post("/api/sessions/{session_id}/budget/extend")
async def budget_extend(session_id: str, request: Request) -> dict:
    del session_id, request
    return error_response(501, "任务预算追加能力未装配")


@router.get("/api/sessions/{session_id}/background-tasks")
async def background_tasks(session_id: str, request: Request) -> dict:
    del session_id, request
    return error_response(501, "后台任务能力未装配")


@router.delete("/api/sessions/{session_id}/background-tasks/{task_id}")
async def kill_background_task(session_id: str, task_id: str, request: Request) -> dict:
    del session_id, task_id, request
    return error_response(501, "后台任务能力未装配")


@router.get("/api/sessions/{session_id}/context")
async def session_context(session_id: str, request: Request) -> dict:
    del session_id, request
    return error_response(501, "上下文检视能力未装配")


@router.get("/ws/terminal")
async def ws_terminal(request: Request) -> dict:
    """WS 升级端点：本版不做终端（升级直接关闭，A0.3）。"""
    del request
    return error_response(404, "not found")
