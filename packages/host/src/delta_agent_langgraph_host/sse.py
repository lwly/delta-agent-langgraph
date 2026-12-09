"""SseChannel：单订阅者 SSE 通道（帧契约逐字节对齐 TS sessions-stream.ts）。

帧格式：``data: <单行 JSON>\\n\\n``；心跳 ``: ping\\n\\n`` 每 15s（间隔可注入，
测试用小时钟）；无 ``event:`` 字段、无 Last-Event-ID（A0.3 已核实 TS 无补发）。
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

__all__ = ["SSE_PING_INTERVAL", "SseChannel", "sse_frame"]

SSE_PING_INTERVAL = 15.0
"""心跳间隔（秒；TS 端 15_000ms 同口径）。"""


def sse_frame(event: dict[str, Any]) -> str:
    """一条事件的 SSE 帧（单行 JSON + 空行）。"""
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


class SseChannel:
    """per-subscriber 事件队列 + 帧迭代器（客户端断开由生成器 finally 收尾）。"""

    def __init__(self, *, queue_size: int = 1024) -> None:
        self.queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=queue_size)
        self.closed = False

    def push(self, event: dict[str, Any]) -> None:
        """投递一条 HubEvent；慢客户端队列满时丢帧（UI 靠 after=lastSeq 增量拉取自愈）。"""
        if self.closed:
            return
        try:
            self.queue.put_nowait(event)
        except asyncio.QueueFull:
            pass

    def close(self) -> None:
        """标记关闭（退订后不再接收）。"""
        self.closed = True

    async def stream(
        self, initial: dict[str, Any], *, ping_interval: float = SSE_PING_INTERVAL
    ) -> AsyncIterator[str]:
        """SSE 响应体：连入首帧 state → 逐事件帧 → 空闲时心跳。

        Args:
            initial: 首帧（恒为 ``{"type":"state",...}``）。
            ping_interval: 心跳间隔（秒）；测试注入小值加速断言。
        """
        yield sse_frame(initial)
        while not self.closed:
            try:
                event = await asyncio.wait_for(self.queue.get(), timeout=ping_interval)
            except TimeoutError:
                yield ": ping\n\n"
                continue
            yield sse_frame(event)
