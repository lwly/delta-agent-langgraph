"""SSE 帧契约 + SPA 静态托管单测（M4/T10-1/T10-4，逐字节对齐 TS）。"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from delta_agent_langgraph_host.sse import SSE_PING_INTERVAL, SseChannel, sse_frame
from delta_agent_langgraph_host.static import StaticHost

# ── SSE ───────────────────────────────────────────────────────────────────────


def test_sse_frame_bytes() -> None:
    """帧格式：``data: <单行 JSON>\\n\\n``（无 event: 字段）。"""
    frame = sse_frame({"type": "text_delta", "text": "你好"})
    assert frame.startswith("data: ") and frame.endswith("\n\n")
    assert frame.count("\n") == 2  # 单行 JSON
    assert json.loads(frame[len("data: "):-2]) == {"type": "text_delta", "text": "你好"}
    assert SSE_PING_INTERVAL == 15.0


async def test_sse_channel_stream_and_ping() -> None:
    """连入首帧 state → 事件帧 → 空闲心跳；关闭后不再产出。"""
    channel = SseChannel()
    iterator = channel.stream({"type": "state", "running": False, "paused": False},
                              ping_interval=0.01)
    first = await iterator.__anext__()
    assert json.loads(first[len("data: "):-2])["type"] == "state"
    channel.push({"type": "text_delta", "text": "a"})
    second = await asyncio_wait_next(iterator)
    assert json.loads(second[len("data: "):-2]) == {"type": "text_delta", "text": "a"}
    # 空闲 → 心跳注释帧
    ping = await asyncio_wait_next(iterator)
    assert ping == ": ping\n\n"
    channel.close()
    # close 后不再接收：排空残余心跳帧直至流终止，after-close 事件永不出现
    channel.push({"type": "text_delta", "text": "after-close"})
    frames: list[str] = []
    with pytest.raises(StopAsyncIteration):
        while True:
            frames.append(await asyncio_wait_next(iterator))
    assert all("after-close" not in frame for frame in frames)


async def test_sse_channel_drop_on_full_queue() -> None:
    """慢客户端队列满 → 丢帧不炸（UI 靠 after=lastSeq 增量拉取自愈）。"""
    channel = SseChannel(queue_size=2)
    channel.push({"type": "a"})
    channel.push({"type": "b"})
    channel.push({"type": "c"})  # 队列满 → 丢弃
    assert channel.queue.qsize() == 2
    assert channel.queue.get_nowait()["type"] == "a"
    assert channel.queue.get_nowait()["type"] == "b"


async def asyncio_wait_next(iterator) -> str:
    """取下一个产出（直接 anext）。"""
    return await iterator.__anext__()


# ── StaticHost ────────────────────────────────────────────────────────────────


@pytest.fixture
def dist(tmp_path: Path) -> Path:
    """构造最小 dist：index.html + assets/app.js(+.gz) + favicon.svg。"""
    base = tmp_path / "dist"
    (base / "assets").mkdir(parents=True)
    (base / "index.html").write_text("<!DOCTYPE html><html><body>SPA</body></html>",
                                     encoding="utf-8")
    (base / "assets" / "app.js").write_text("console.log('app')", encoding="utf-8")
    (base / "assets" / "app.js.gz").write_bytes(
        gzip.compress(b"console.log('app')")
    )
    (base / "favicon.svg").write_text("<svg/>", encoding="utf-8")
    return base


def test_static_serves_index_and_mime(dist: Path) -> None:
    host = StaticHost(dist)
    response = host.try_serve("/")
    assert response is not None
    assert response.media_type == "text/html; charset=utf-8"
    js = host.try_serve("/assets/app.js")
    assert js is not None and js.media_type == "text/javascript; charset=utf-8"
    svg = host.try_serve("/favicon.svg")
    assert svg is not None and svg.media_type == "image/svg+xml"
    assert "vary" in (js.headers or {})


def test_static_gzip_negotiation(dist: Path) -> None:
    """Accept-Encoding: gzip + .gz 同名命中 → content-encoding: gzip + vary。"""
    host = StaticHost(dist)
    response = host.try_serve("/assets/app.js", accept_encoding="gzip, deflate")
    assert response is not None and response.headers["content-encoding"] == "gzip"
    # 无 gzip 偏好 → 原文件
    plain = host.try_serve("/assets/app.js", accept_encoding="identity")
    assert plain is not None and "content-encoding" not in plain.headers


def test_static_spa_fallback_and_escape(dist: Path) -> None:
    """未命中 → SPA fallback；路径逃逸（../）不伺服 dist 外文件。"""
    host = StaticHost(dist)
    fallback = host.try_serve("/some/client/route")
    assert fallback is not None and fallback.media_type.startswith("text/html")
    assert Path(fallback.path).name == "index.html"
    # 逃逸：dist 外邻座文件不可达（解析后不在 dist 根内 → fallback / None）
    secret = dist.parent / "secret.txt"
    secret.write_text("top secret", encoding="utf-8")
    for path in ("/../secret.txt", "/secret.txt"):
        response = host.try_serve(path)
        assert response is not None and Path(response.path) != secret


def test_static_method_and_api_excluded(dist: Path) -> None:
    """仅 GET/HEAD；/api、/ws 前缀不经静态层（返回 None 交路由）。"""
    host = StaticHost(dist)
    assert host.try_serve("/assets/app.js", method="POST") is None
    assert host.try_serve("/api/projects") is None
    assert host.try_serve("/api/projects", method="GET") is None
    assert host.try_serve("/ws") is None
    assert host.try_serve("/ws/chat", method="GET") is None


def test_static_no_dist_dir(tmp_path: Path) -> None:
    """web_dist_dir=None → 恒 None（仅 /api 服务）。"""
    assert StaticHost(None).try_serve("/") is None
    assert StaticHost(tmp_path / "missing").try_serve("/") is None
