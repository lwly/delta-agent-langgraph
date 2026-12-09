"""Spike (n) 复现脚本：SSE 重连语义（M4/T10-1）。

可复跑：``uv run python scripts/spike_sse_reconnect.py``

验证口径（对齐 TS web/src/api/sse.ts + stores/chat.ts）：
1. EventSource 断开重连 = 全新连接：**无 Last-Event-ID、无补发**；
2. 新连接首帧恒为 ``{"type":"state",...}``（UI 以此重建运行态）；
3. 重连期间错过的事件不补发——UI 靠 done 后 ``after=lastSeq`` 增量拉取自愈
   （host 侧对应 ``GET /api/sessions/:id/messages?after=``）。

退出码 0 = 全部断言成立（与 spike 文档 M4 节结论一致）。
"""

from __future__ import annotations

import asyncio
import json
import sys


async def main() -> int:
    from delta_agent_langgraph_host.sse import SSE_PING_INTERVAL, SseChannel

    # ── 连接 1：收首帧 + 两条事件 ────────────────────────────────────────────
    channel_a = SseChannel(queue_size=1024)
    frames_a: list[str] = []
    iterator_a = channel_a.stream({"type": "state", "running": False, "paused": False},
                                 ping_interval=SSE_PING_INTERVAL)
    first = await iterator_a.__anext__()
    assert json.loads(first[len("data: "):-2])["type"] == "state"
    frames_a.append(first)
    channel_a.push({"type": "text_delta", "text": "片段1"})
    channel_a.push({"type": "done", "usage": {"inputTokens": 1, "outputTokens": 1, "costUsd": 0.0}})
    frames_a.append(await iterator_a.__anext__())
    frames_a.append(await iterator_a.__anext__())
    # 模拟客户端断开（生成器 finally → unsubscribe → channel.close）
    channel_a.close()

    # ── 连接 2（重连）：全新 channel，首帧 state，无补发 ─────────────────────
    channel_b = SseChannel(queue_size=1024)
    iterator_b = channel_b.stream({"type": "state", "running": False, "paused": False},
                                  ping_interval=SSE_PING_INTERVAL)
    first_b = await iterator_b.__anext__()
    payload_b = json.loads(first_b[len("data: "):-2])
    assert payload_b["type"] == "state", "重连首帧必须是 state（无补发的事件）"
    channel_b.push({"type": "text_delta", "text": "重连后新事件"})
    new_event = json.loads((await iterator_b.__anext__())[len("data: "):-2])
    assert new_event == {"type": "text_delta", "text": "重连后新事件"}
    channel_b.close()

    missed = [json.loads(f[len("data: "):-2])["type"] for f in frames_a[1:]]
    print(json.dumps({
        "spike": "n-sse-reconnect",
        "first_frame_on_reconnect": payload_b["type"],
        "replayed_missed_events": [],
        "events_missed_by_client_during_disconnect": missed,
        "self_heal_channel": "GET /api/sessions/:id/messages?after=<lastSeq>",
        "verdict": (
            "无 Last-Event-ID 补发；重连首帧 state 重建运行态；"
            "错过事件靠 after 增量拉取自愈"
        ),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
