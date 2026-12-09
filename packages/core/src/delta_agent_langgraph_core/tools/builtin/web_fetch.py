"""web_fetch：HTTP(S) 抓取网页文本（SSRF 防护，danger: safe）。

本模块的「抓取」指的是对公网 URL 的 GET 与文本抽取；私网/loopback/IMDS 地址
全部拒绝，重定向逐跳复验（最多 5 跳），解析失败 fail-closed。
"""

from __future__ import annotations

import asyncio
import ipaddress
import os
import re
import socket
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx

from delta_agent_langgraph_shared import DeltaError, ToolResult

from ..base import AgentTool, ToolContext, fail, ok

MAX_REDIRECTS = 5
DEFAULT_TIMEOUT_S = 30.0
MAX_BODY_BYTES = 1_000_000
MAX_BODY_CHARS = 15_000
ERROR_BODY_CHARS = 500

_V6_FORBIDDEN = [
    ipaddress.ip_network(network)
    for network in (
        "::/128", "::1/128", "fe80::/10", "fc00::/7", "::ffff:0:0/96", "64:ff9b::/96"
    )
]
_CLOSING_TAG_RE = re.compile(r"</(p|div|h[1-6]|li|tr|br|pre)>", re.IGNORECASE)


def request_timeout_s() -> float:
    """读取 DELTA_WEB_FETCH_TIMEOUT_MS（旧版同款环境变量）。"""
    raw = os.environ.get("DELTA_WEB_FETCH_TIMEOUT_MS")
    if raw:
        try:
            value = int(raw)
        except ValueError:
            value = 0
        if value > 0:
            return value / 1000
    return DEFAULT_TIMEOUT_S


def _forbidden_v4(address: str) -> bool:
    """IPv4 私网/保留地址判定。"""
    parts = address.split(".")
    if len(parts) != 4:
        return True
    try:
        first, second = (int(parts[0]), int(parts[1]))
        if any(not 0 <= int(part) <= 255 for part in parts):
            return True
    except ValueError:
        return True
    if first == 0 or first == 10 or first == 127:
        return True
    if first == 169 and second == 254:
        return True
    if first == 172 and 16 <= second <= 31:
        return True
    if first == 192 and second == 168:
        return True
    if first == 100 and 64 <= second <= 127:
        return True
    return False


def _normalize_ipv4_mapped(address: str) -> str:
    """IPv4-mapped IPv6 归一化。"""
    match = re.match(r"^::ffff:(.+)$", address, re.IGNORECASE)
    if not match:
        return address
    tail = match.group(1)
    if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", tail):
        return tail
    pair = re.fullmatch(r"([0-9a-fA-F]{1,4}):([0-9a-fA-F]{1,4})", tail)
    if pair:
        high, low = int(pair.group(1), 16), int(pair.group(2), 16)
        return f"{(high >> 8) & 255}.{high & 255}.{(low >> 8) & 255}.{low & 255}"
    return address


def is_private_or_forbidden_ip(address: str) -> bool:
    """禁用的 IP 一律 True；非 IP 字面量 fail-closed。"""
    ip = _normalize_ipv4_mapped(address)
    try:
        parsed = ipaddress.ip_address(ip)
    except ValueError:
        return True
    if isinstance(parsed, ipaddress.IPv4Address):
        return _forbidden_v4(ip)
    return any(parsed in network for network in _V6_FORBIDDEN)


async def assert_public_url(raw_url: str) -> str:
    """协议 + DNS 双重校验，违规抛 DeltaError。"""
    try:
        split = urlsplit(raw_url)
    except ValueError as exc:
        raise DeltaError(f"invalid url: {raw_url}") from exc
    if not raw_url or split.scheme not in ("http", "https"):
        raise DeltaError(f"unsupported protocol: {split.scheme or '(none)'}")
    host = split.hostname or ""
    if not host:
        raise DeltaError(f"invalid url: {raw_url}")
    try:
        ipaddress.ip_address(host)
        literal = True
    except ValueError:
        literal = False
    if literal:
        if is_private_or_forbidden_ip(host):
            raise DeltaError(f"forbidden address (SSRF blocked): {host}")
        return raw_url
    try:
        infos = await asyncio.wait_for(
            asyncio.to_thread(socket.getaddrinfo, host, None), timeout=request_timeout_s()
        )
    except BaseException as exc:  # noqa: BLE001 - 超时/解析失败 fail-closed
        raise DeltaError(f"dns lookup failed (fail-closed): {host} ({exc})") from exc
    addresses = sorted({str(info[4][0]) for info in infos})
    if not addresses:
        raise DeltaError(f"dns lookup returned no addresses (fail-closed): {host}")
    for address in addresses:
        if is_private_or_forbidden_ip(address):
            raise DeltaError(
                f"host resolves to forbidden address (SSRF blocked): {host} → {address}"
            )
    return raw_url


def html_to_text(html: str) -> str:
    """极小 HTML → 文本转换（M1 范围）。"""
    text = re.sub(r"<script[\s\S]*?</script>", "", html, flags=re.IGNORECASE)
    text = re.sub(r"<style[\s\S]*?</style>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"<!--[\s\S]*?-->", "", text)
    text = _CLOSING_TAG_RE.sub("\n", text)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    for entity, char in (
        ("&nbsp;", " "), ("&amp;", "&"), ("&lt;", "<"),
        ("&gt;", ">"), ("&quot;", '"'), ("&#39;", "'"),
    ):
        text = text.replace(entity, char)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


class WebFetchTool(AgentTool):
    """抓取公网 URL 并返回文本。"""

    name = "web_fetch"
    description = "通过 HTTP(S) 抓取网页并返回其文本内容。"
    schema = {
        "type": "object",
        "properties": {"url": {"type": "string"}},
        "required": ["url"],
    }
    danger = "safe"

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        """抓取并抽取文本；SSRF/网络异常统一回喂。"""
        url = str(args.get("url", ""))
        try:
            current = await assert_public_url(url)
        except DeltaError as exc:
            return fail(str(exc))
        try:
            async with httpx.AsyncClient(
                follow_redirects=False,
                headers={"user-agent": "delta-agent-lg/0.1"},
                timeout=httpx.Timeout(request_timeout_s()),
            ) as client:
                hops = 0
                while True:
                    if ctx.abort.is_set():
                        return fail("抓取已被中止（abort 信号）", "aborted")
                    response = await client.send(client.build_request("GET", current), stream=True)
                    if 300 <= response.status_code < 400:
                        location = response.headers.get("location")
                        await response.aclose()
                        if not location:
                            return fail(f"http {response.status_code}: redirect without location")
                        hops += 1
                        if hops > MAX_REDIRECTS:
                            return fail(f"too many redirects (> {MAX_REDIRECTS})")
                        try:
                            current = await assert_public_url(urljoin(current, location))
                        except DeltaError as exc:
                            return fail(f"redirect blocked: {exc}")
                        continue
                    chunks: list[bytes] = []
                    total = 0
                    truncated = False
                    try:
                        async for chunk in response.aiter_bytes():
                            total += len(chunk)
                            chunks.append(chunk)
                            if total >= MAX_BODY_BYTES:
                                truncated = True
                                break
                            if ctx.abort.is_set():
                                return fail("抓取已被中止（abort 信号）", "aborted")
                    finally:
                        await response.aclose()
                    text = b"".join(chunks).decode("utf-8", "replace")
                    if truncated:
                        text += f"\n...[body too large, truncated at {MAX_BODY_BYTES} bytes]"
                    if not 200 <= response.status_code < 300:
                        return fail(f"http {response.status_code}: {text[:ERROR_BODY_CHARS]}")
                    content_type = response.headers.get("content-type", "")
                    body = html_to_text(text) if "html" in content_type else text
                    if len(body) > MAX_BODY_CHARS:
                        body = body[:MAX_BODY_CHARS] + "\n...[truncated]"
                    return ok(f"[{response.status_code} {content_type}]\n{body}")
        except DeltaError as exc:
            return fail(str(exc))
        except Exception as exc:  # noqa: BLE001 - 网络异常统一回喂
            return fail(str(exc))
