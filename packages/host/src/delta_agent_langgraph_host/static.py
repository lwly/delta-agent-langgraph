"""SPA 静态托管：MIME 表 + 预压缩 .gz 命中 + SPA fallback + 路径逃逸防护。

口径对齐 TS static-host.ts：仅 GET/HEAD；/api 与 /ws 不经本层；命中文件优先
Accept-Encoding: gzip 时的 ``.gz`` 版本（content-encoding: gzip + vary）；
未命中且存在 index.html → SPA fallback；解析后路径逃逸 dist 根 → fallback。
"""

from __future__ import annotations

from pathlib import Path

from fastapi.responses import FileResponse, Response

__all__ = ["MIME", "StaticHost"]

MIME: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
}


class StaticHost:
    """Vue 构建产物托管（web_dist_dir 为空 = 仅 /api 服务）。"""

    def __init__(self, web_dist_dir: Path | None) -> None:
        self._dir = web_dist_dir

    def try_serve(
        self,
        path: str,
        *,
        method: str = "GET",
        accept_encoding: str = "",
    ) -> Response | None:
        """命中返回 Response；未命中（无 dist / 非 GET·HEAD / api 路径）返回 None。"""
        if self._dir is None or method.lower() not in ("get", "head"):
            return None
        if path == "/api" or path.startswith("/api/") or path == "/ws" or path.startswith("/ws/"):
            return None
        base = self._dir.resolve()
        rel = "index.html" if path == "/" else path.lstrip("/")
        candidate = (base / rel).resolve()
        file: Path | None = None
        # 逃逸防护：解析后路径必须仍在 dist 根内（等价 TS startsWith(resolve(dir))）
        if (
            str(candidate) == str(base) or candidate.is_relative_to(base)
        ) and candidate.is_file():
            file = candidate
        if file is None:
            # SPA fallback：非 API 路径未命中磁盘文件 → index.html
            index = base / "index.html"
            file = index if index.is_file() else None
        if file is None:
            return None
        media_type = MIME.get(file.suffix, "application/octet-stream")
        headers = {"vary": "Accept-Encoding"}
        gz = Path(f"{file}.gz")
        if "gzip" in accept_encoding.lower() and gz.is_file():
            return FileResponse(
                gz,
                media_type=media_type,
                headers={**headers, "content-encoding": "gzip"},
            )
        return FileResponse(file, media_type=media_type, headers=headers)
