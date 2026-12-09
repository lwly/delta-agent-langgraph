"""ProviderRegistry：models.json CRUD / 启停排序 / 连通性测试 / resolve。

本模块的「Provider 配置」指的是 ``~/.delta-lg/models.json`` 中的 Provider 条目
（CRUD / 默认与探测排序 / 1-token 连通性测试），不是 ChatModel 适配器本身
（构建统一走 llm/factory.py 的 VENDOR_PRESETS）。

落盘格式与旧版同名同结构：``{version: 1, providers: [...]}``，字段 camelCase
（apiKey / baseUrl / default）；``api_key`` 恒为存储形态（keyring:v1 标记或
enc:v1: 密文），明文 Key 绝不落盘。
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Literal

import httpx
from pydantic import BaseModel

from delta_agent_langgraph_shared import ConfigDirs, DeltaError
from delta_agent_langgraph_shared.types import CamelModel

from ..llm.factory import VENDOR_PRESETS
from .keystore import KeyStore

Vendor = Literal["anthropic", "openai-compatible"]

KNOWN_VENDORS: dict[str, Vendor] = {
    "anthropic": "anthropic",
    "openai": "openai-compatible",
    "deepseek": "openai-compatible",
    "qwen": "openai-compatible",
}

__all__ = [
    "KNOWN_VENDORS",
    "ModelsFile",
    "ProviderConfig",
    "ProviderRegistry",
    "ProviderView",
    "TestResult",
    "mask_key",
    "probe_chat",
]

Views = list["ProviderView"]
Ids = list[str]


class ProviderConfig(CamelModel):
    """models.json 中的单条 Provider 配置（``api_key`` 为存储形态非明文）。"""

    id: str
    vendor: Vendor
    api_key: str = ""
    base_url: str | None = None
    model: str | None = None
    enabled: bool = True
    default: bool = False


class ProviderView(BaseModel):
    """对外展示形态（Key 掩码）。"""

    id: str
    vendor: Vendor
    base_url: str | None = None
    model: str | None = None
    enabled: bool
    default: bool
    key_masked: str


class TestResult(BaseModel):
    """连通性测试结果。"""

    ok: bool
    latency_ms: int
    detail: str


class ModelsFile(CamelModel):
    """models.json 顶层结构。"""

    version: int = 1
    providers: list[ProviderConfig] = []


def mask_key(plain: str) -> str:
    """Key 掩码展示（不泄露明文）。"""
    if not plain:
        return "（无法解密：请重新录入 Key）"
    if len(plain) <= 10:
        return f"{plain[:2]}****"
    return f"{plain[:6]}…{plain[-4:]}"


async def probe_chat(
    vendor: str, base_url: str, model: str, api_key: str, timeout_s: float = 15.0
) -> TestResult:
    """1-token 连通性探测（raw httpx；respx 可拦截，零真实网络可测）。

    anthropic：POST {base}/v1/messages（x-api-key 头）；
    openai-compatible：POST {base}/chat/completions（Bearer 头）。
    """
    start = time.monotonic()
    headers: dict[str, str]
    url: str
    body: dict[str, object]
    if vendor == "anthropic":
        base = base_url.rstrip("/") or "https://api.anthropic.com"
        url = f"{base}/v1/messages"
        headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01"}
        body = {
            "model": model,
            "max_tokens": 1,
            "messages": [{"role": "user", "content": "ping"}],
        }
    else:
        base = base_url.rstrip("/")
        if not base:
            return TestResult(
                ok=False,
                latency_ms=_elapsed_ms(start),
                detail="未配置 base_url（该 id 无厂商默认）",
            )
        url = f"{base}/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}"}
        body = {
            "model": model,
            "max_tokens": 1,
            "messages": [{"role": "user", "content": "ping"}],
        }
    try:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            response = await client.post(url, headers=headers, json=body)
        ok = response.status_code < 400
        detail = "连通正常" if ok else f"HTTP {response.status_code}"
        return TestResult(ok=ok, latency_ms=_elapsed_ms(start), detail=detail)
    except Exception as exc:  # noqa: BLE001 - 探测失败统一归一为结果
        return TestResult(ok=False, latency_ms=_elapsed_ms(start), detail=str(exc))


def _elapsed_ms(start: float) -> int:
    return int((time.monotonic() - start) * 1000)


class ProviderRegistry:
    """Provider 配置注册表：CRUD / 启停排序 / 连通性测试。"""

    def __init__(
        self,
        *,
        keystore: KeyStore | None = None,
        file: Path | None = None,
    ) -> None:
        self._keystore = keystore or KeyStore()
        self._file = file or ConfigDirs.user_file("models")

    # ── 落盘 ──────────────────────────────────────────────────────────────

    def _load(self) -> ModelsFile:
        """读 models.json；缺失/损坏/版本不符 → 空库容错。"""
        try:
            raw = json.loads(self._file.read_text("utf-8"))
            parsed = ModelsFile.model_validate(raw)
            if parsed.version == 1:
                return parsed
        except (OSError, ValueError):
            pass  # 缺失/损坏文件 → 空库（下次保存时覆盖）
        return ModelsFile()

    def _save(self, data: ModelsFile) -> None:
        """原子写 models.json（tmp + os.replace）。"""
        self._file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._file.with_name(self._file.name + ".tmp")
        tmp.write_text(data.model_dump_json(by_alias=True, indent=2) + "\n", "utf-8")
        os.replace(tmp, self._file)

    # ── CRUD ──────────────────────────────────────────────────────────────

    def list(self) -> Views:  # noqa: A003 - 方法名对齐旧版 ProviderManager.list
        """列出 Provider（Key 掩码）。"""
        views: Views = []
        for provider in self._load().providers:
            plain = self._keystore.get(provider.id, provider.api_key)
            views.append(
                ProviderView(
                    id=provider.id,
                    vendor=provider.vendor,
                    base_url=provider.base_url,
                    model=provider.model,
                    enabled=provider.enabled,
                    default=provider.default,
                    key_masked=mask_key(plain),
                )
            )
        return views

    def upsert(self, cfg: ProviderConfig, key: str | None = None) -> None:
        """新增或替换 Provider；``key`` 为明文，经 keystore 加密后落盘。

        编辑不留空 key 时沿用原密文；``cfg.default=True`` 时独占默认位。
        """
        data = self._load()
        idx = next((i for i, p in enumerate(data.providers) if p.id == cfg.id), -1)
        if not key and idx < 0:
            raise DeltaError("apiKey 不能为空")
        entry = cfg.model_copy(deep=True)
        if key:
            entry.api_key = self._keystore.set(cfg.id, key)
        else:
            entry.api_key = data.providers[idx].api_key
        if idx >= 0:
            entry.enabled = data.providers[idx].enabled
            entry.default = data.providers[idx].default
            data.providers[idx] = entry
        else:
            data.providers.append(entry)
        if cfg.default:
            self._apply_default(data, cfg.id)
        self._save(data)

    def remove(self, provider_id: str) -> bool:
        """删除 Provider；默认位被删时回退给列表首位 Provider（与旧版一致，
        不论其是否启用；set_enabled 的禁用回退才按「第一个启用的」处理）。"""
        data = self._load()
        idx = next((i for i, p in enumerate(data.providers) if p.id == provider_id), -1)
        if idx < 0:
            return False
        was_default = data.providers[idx].default
        data.providers.pop(idx)
        if was_default and data.providers:
            data.providers[0].default = True
        self._save(data)
        return True

    def set_default(self, provider_id: str) -> None:
        """设置默认 Provider（独占 default 标记）。"""
        data = self._load()
        self._apply_default(data, provider_id)
        self._save(data)

    def set_enabled(self, provider_id: str, enabled: bool) -> None:
        """启停 Provider；禁用默认位时回退给第一个启用的 Provider。"""
        data = self._load()
        target = self._find(data, provider_id)
        target.enabled = enabled
        if not enabled and target.default:
            target.default = False
            for provider in data.providers:
                if provider.enabled:
                    provider.default = True
                    break
        self._save(data)

    def move(self, provider_id: str, direction: Literal["up", "down"]) -> None:
        """调整探测顺序（启停排序）。"""
        data = self._load()
        idx = next((i for i, p in enumerate(data.providers) if p.id == provider_id), -1)
        if idx < 0:
            raise DeltaError(f"未找到 provider: {provider_id}")
        to = idx - 1 if direction == "up" else idx + 1
        if to < 0 or to >= len(data.providers):
            return
        data.providers[idx], data.providers[to] = data.providers[to], data.providers[idx]
        self._save(data)

    def active_ids(self) -> Ids:
        """启用中的 Provider id（default 优先，其余按存储顺序）。"""
        enabled = [p for p in self._load().providers if p.enabled]
        enabled.sort(key=lambda p: not p.default)
        return [p.id for p in enabled]

    @staticmethod
    def _find(data: ModelsFile, provider_id: str) -> ProviderConfig:
        for provider in data.providers:
            if provider.id == provider_id:
                return provider
        raise DeltaError(f"未找到 provider: {provider_id}")

    @staticmethod
    def _apply_default(data: ModelsFile, provider_id: str) -> None:
        ProviderRegistry._find(data, provider_id)  # 存在性校验
        for provider in data.providers:
            provider.default = provider.id == provider_id

    # ── resolve / 连通性 ──────────────────────────────────────────────────

    def stored_config(self, provider_id: str) -> ProviderConfig:
        """按 id 取存储配置（供 resolve / 测试复用）。"""
        return self._find(self._load(), provider_id)

    def decrypted_key(self, cfg: ProviderConfig) -> str:
        """解出明文 Key；不可解密抛错（不泄露密文内容）。"""
        api_key = self._keystore.get(cfg.id, cfg.api_key)
        if not api_key:
            raise DeltaError(f"provider {cfg.id} 的 Key 无法解密（请重新录入）")
        return api_key

    async def test(self, provider_id: str, timeout_s: float = 15.0) -> TestResult:
        """连通性测试：配置了默认模型 → 1-token 探测；未配置则报缺模型。"""
        stored = self.stored_config(provider_id)
        try:
            api_key = self.decrypted_key(stored)
        except DeltaError as exc:
            return TestResult(ok=False, latency_ms=0, detail=exc.message)
        model = stored.model or ""
        if not model:
            return TestResult(ok=False, latency_ms=0, detail="未配置默认模型（--model）")
        vendor = "anthropic" if stored.vendor == "anthropic" else "openai-compatible"
        # base_url 未存时回退厂商 preset（对齐 factory 建模口径）
        base = stored.base_url or ""
        if not base and vendor == "openai-compatible":
            base = VENDOR_PRESETS.get(stored.id, ("", ""))[0]
        return await probe_chat(vendor, base, model, api_key, timeout_s)
