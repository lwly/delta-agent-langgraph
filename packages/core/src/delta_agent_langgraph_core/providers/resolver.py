"""运行时 Provider 解析链（优先级对齐旧版 resolve_provider）。

本模块的「解析」指的是把「显式 id / 环境变量 / 存储配置」归一到 live
ChatModel 实例的决策链，不是 Provider 配置的 CRUD（见 registry.py）。

优先级（对齐旧版）：``DELTA_FAKE_PROVIDER``（E2E 注入，最高）> 显式 id /
``DELTA_PROVIDER``（wanted；**有 wanted 时跳过环境 Key 探测**，直接走存储链
wanted 过滤 —— 防止 vendor preset 的 placeholder Key 短路存储配置）> 各家 Key
环境变量（无 wanted 时按 anthropic → deepseek → qwen → openai 探测）> 存储配置
（``~/.delta-lg/models.json``，``delta-lg models add`` 写入）。

对旧版的唯一偏差（T07 QA 修复确认口径）：wanted 命中的 vendor 存储未命中时，
若对应环境 Key 存在则回退 env 构建（旧版直接报错）；两者皆缺才抛 ``DeltaError``。
"""

from __future__ import annotations

import os

from langchain_core.language_models.chat_models import BaseChatModel

from delta_agent_langgraph_shared import DeltaError

from ..llm.factory import (
    ENV_PROVIDER_KEYS,
    FAKE_MODES,
    ChatModelFactory,
    ModelConfig,
)
from .keystore import KeyStore
from .registry import ProviderRegistry

__all__ = ["resolve_model"]

#: 已知 vendor 名（wanted 可直接映射 factory 构建分支的取值）
_KNOWN_PROVIDERS = ("anthropic", "openai", "deepseek", "qwen")


def _env_key(provider: str) -> str:
    """按厂商取 API Key 环境变量值（无约定返回空串）。"""
    entry = ENV_PROVIDER_KEYS.get(provider)
    return os.environ.get(entry[0], "") if entry else ""


def _env_fallback_build(wanted: str) -> BaseChatModel:
    """wanted vendor 用环境 Key 构建（模型取 DELTA_MODEL，缺省用厂商默认）。"""
    return ChatModelFactory.build(
        ModelConfig(provider=wanted, model=os.environ.get("DELTA_MODEL") or "")
    )


def resolve_model(
    explicit_id: str | None = None,
    *,
    registry: ProviderRegistry | None = None,
    keystore: KeyStore | None = None,
) -> BaseChatModel:
    """按优先级链解析可用的 ChatModel；全部失败抛 ``DeltaError``。

    Args:
        explicit_id: 显式 Provider id（--provider / DELTA_PROVIDER）。
        registry: 存储注册表（缺省新建，读 models.json）。
        keystore: Key 解密器（供存储路径解密）。
    """
    reg = registry or ProviderRegistry(keystore=keystore or KeyStore())
    errors: list[str] = []

    # 0) DELTA_FAKE_PROVIDER 最高优先（E2E 注入，不受存储链影响）
    fake_mode = os.environ.get("DELTA_FAKE_PROVIDER", "")
    if fake_mode in FAKE_MODES:
        return ChatModelFactory.build(ModelConfig(provider="fake", model=fake_mode))

    wanted = explicit_id or os.environ.get("DELTA_PROVIDER") or ""

    # 1) 显式 fake 语法（不受存储链影响）：
    #    - ``fake:burn`` 等带前缀写法（未知 mode 回退 scripted）；
    #    - 裸 fake mode（``--provider scripted/error/burn``，CLI --provider help
    #      声明的口径，等价旧 factory.build 对 provider ∈ FAKE_MODES 的接受）。
    provider_part, _, mode = wanted.partition(":")
    if wanted and (wanted in FAKE_MODES or provider_part == "fake"):
        selected: str = (
            mode
            if provider_part == "fake" and mode in FAKE_MODES
            else wanted
            if wanted in FAKE_MODES
            else "scripted"
        )
        return ChatModelFactory.build(ModelConfig(provider="fake", model=selected))  # type: ignore[arg-type]

    # 2) wanted 为空：先按 anthropic → deepseek → qwen → openai 探测环境 Key
    #    （对齐旧版口径：无 wanted 时 env 优先于存储），随后落存储配置。
    #    wanted 非空：跳过 env 探测，直接走存储链 wanted 过滤（见 3）。
    if not wanted:
        for provider in ("anthropic", "deepseek", "qwen", "openai"):
            if _env_key(provider):
                return ChatModelFactory.build(ModelConfig(provider=provider))

    # 3) 存储配置路径：active_ids 按 wanted 过滤（存储密钥 + 存储模型，对齐旧版）。
    #    注意必须先于 from_env(wanted)：vendor preset 无 Key 时会用 placeholder
    #    成功构建短路，若先走 from_env(explicit_id) 会让存储链永远不可达
    #    （QA Round 1 高危 Bug）。
    candidates = reg.active_ids()
    if wanted:
        candidates = [pid for pid in candidates if pid == wanted]
    for pid in candidates:
        try:
            cfg = reg.stored_config(pid)
            api_key = reg.decrypted_key(cfg)
            vendor_provider = (
                "anthropic"
                if cfg.vendor == "anthropic"
                else pid
                if pid in ("openai", "deepseek", "qwen")
                else "openai"
            )
            return ChatModelFactory.build(
                ModelConfig(
                    provider=vendor_provider,
                    model=cfg.model or "",
                    base_url=cfg.base_url,
                    api_key=api_key,
                )
            )
        except DeltaError as exc:
            errors.append(f"{pid}: {exc.message}")

    # 4) 环境变量 Key 兜底：
    #    - 有 wanted（vendor 名）：存储未命中时仅当对应环境 Key 存在才回退 env
    #      构建；两者皆缺 → 报 DeltaError（不返回 placeholder 延迟失败）。
    #    - 无 wanted：env 探测已在 2 落空 → 报 DeltaError。
    if wanted:
        if wanted in _KNOWN_PROVIDERS and _env_key(wanted):
            return _env_fallback_build(wanted)
        hint = f"\n存储配置解析失败：\n  {chr(10).join(errors)}" if errors else ""
        raise DeltaError(
            f"未找到可用的 Provider（尝试顺序：{wanted}）。"
            f"请设置 {ENV_PROVIDER_KEYS.get(wanted, ('对应 API Key', ''))[0]}"
            " 环境变量，或运行 `delta-lg models add` 保存配置。"
            f"{hint}"
        )

    hint = f"\n存储配置解析失败：\n  {chr(10).join(errors)}" if errors else ""
    raise DeltaError(
        "未找到可用的 Provider（尝试顺序：anthropic/deepseek/qwen/openai）。"
        "请设置对应 API Key（ANTHROPIC_API_KEY / DEEPSEEK_API_KEY /"
        " DASHSCOPE_API_KEY / OPENAI_API_KEY），或设置 DELTA_PROVIDER，"
        "或运行 `delta-lg models add` 保存配置。"
        f"{hint}"
    )
