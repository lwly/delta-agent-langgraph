"""ChatModel 工厂与环境变量解析（T02，M1 仅 Anthropic + Fake）。

本模块的「工厂」指的是把配置/环境变量解析为 LangChain ``BaseChatModel`` 实例，
不是 Provider 配置条目的 CRUD（后者属 T06 的 providers/registry.py）。

优先级对齐旧版 resolver.py：``DELTA_FAKE_PROVIDER`` > 显式 id / ``DELTA_PROVIDER``
> 各家 API Key 环境变量 > 存储配置（M1 未实现，提示 T06）。
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

from delta_agent_langgraph_shared import DeltaError

from .fake import FAKE_MODES, FakeChatModel, FakeMode

#: 家厂商环境变量约定（对齐旧版 resolver.py 的 ENV_PROVIDER_KEYS；qwen 用 DASHSCOPE）
ENV_PROVIDER_KEYS: dict[str, tuple[str, str]] = {
    "anthropic": ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL"),
    "openai": ("OPENAI_API_KEY", "OPENAI_BASE_URL"),
    "deepseek": ("DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL"),
    "qwen": ("DASHSCOPE_API_KEY", "DASHSCOPE_BASE_URL"),
}


def _env_key_for(provider: str) -> str:
    """按厂商取 API Key 环境变量值。"""
    entry = ENV_PROVIDER_KEYS.get(provider)
    return os.environ.get(entry[0], "") if entry else ""


def _env_base_for(provider: str) -> str:
    """按厂商取 base_url 环境变量值。"""
    entry = ENV_PROVIDER_KEYS.get(provider)
    return os.environ.get(entry[1], "") if entry else ""

_DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-4-5"
_DEFAULT_MAX_TOKENS = 4096

_OPENAI_BASE_URL = "https://api.openai.com/v1"
_OPENAI_DEFAULT_MODEL = "gpt-4o"
_DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
_DEEPSEEK_DEFAULT_MODEL = "deepseek-chat"
_QWEN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
_QWEN_DEFAULT_MODEL = "qwen-plus"

#: 厂商 preset（base_url, 默认模型），对齐旧版 openai_compat.py 的 VENDOR_PRESETS 表
VENDOR_PRESETS: dict[str, tuple[str, str]] = {
    "openai": (_OPENAI_BASE_URL, _OPENAI_DEFAULT_MODEL),
    "deepseek": (_DEEPSEEK_BASE_URL, _DEEPSEEK_DEFAULT_MODEL),
    "qwen": (_QWEN_BASE_URL, _QWEN_DEFAULT_MODEL),
}


@dataclass(frozen=True)
class ModelConfig:
    """构建一个 ChatModel 所需的最小配置（M1 子集）。"""

    provider: str = "anthropic"
    model: str = ""
    base_url: str | None = None
    api_key: str | None = None
    max_tokens: int | None = None
    temperature: float | None = None


class ChatModelFactory:
    """ChatModel 构建器（无状态）。"""

    @staticmethod
    def build(cfg: ModelConfig) -> BaseChatModel:
        """按配置构建 ChatModel；不发起网络调用。"""
        provider = cfg.provider.strip().lower()
        if provider == "fake" or provider in FAKE_MODES:
            mode = cfg.model if cfg.model in FAKE_MODES else os.environ.get("DELTA_FAKE_PROVIDER")
            selected = provider if provider in FAKE_MODES else (mode or "scripted")
            return FakeChatModel(mode=selected)  # type: ignore[arg-type]
        if provider == "anthropic":
            model = cfg.model or os.environ.get("DELTA_MODEL") or _DEFAULT_ANTHROPIC_MODEL
            api_key = cfg.api_key or os.environ.get("ANTHROPIC_API_KEY") or "placeholder"
            base_url = cfg.base_url or os.environ.get("ANTHROPIC_BASE_URL")
            kwargs: dict[str, object] = {
                "model": model,
                "api_key": api_key,
                "max_tokens": cfg.max_tokens or _DEFAULT_MAX_TOKENS,
            }
            if base_url:
                kwargs["base_url"] = base_url
            if cfg.temperature is not None:
                kwargs["temperature"] = cfg.temperature
            return ChatAnthropic(**kwargs)  # type: ignore[arg-type]
        if provider in VENDOR_PRESETS:
            base_url_default, model_default = VENDOR_PRESETS[provider]
            model = cfg.model or os.environ.get("DELTA_MODEL") or model_default
            api_key = cfg.api_key or _env_key_for(provider) or "placeholder"
            base_url = cfg.base_url or _env_base_for(provider) or base_url_default
            kwargs_openai: dict[str, object] = {
                "model": model,
                "api_key": api_key,
                "base_url": base_url,
                "max_tokens": cfg.max_tokens or _DEFAULT_MAX_TOKENS,
            }
            if cfg.temperature is not None:
                kwargs_openai["temperature"] = cfg.temperature
            return ChatOpenAI(**kwargs_openai)  # type: ignore[arg-type]
        raise DeltaError(
            f"未知 Provider：{cfg.provider}。可选：anthropic / openai / deepseek /"
            " qwen / fake（fake 另支持 scripted / error / burn）。"
        )

    @staticmethod
    def from_env(explicit_id: str | None = None) -> BaseChatModel:
        """按环境变量链解析 ChatModel（零网络零密钥可跑 Fake）。"""
        fake_mode = os.environ.get("DELTA_FAKE_PROVIDER", "")
        if fake_mode in FAKE_MODES:
            return ChatModelFactory.build(
                ModelConfig(provider="fake", model=fake_mode)
            )

        wanted = explicit_id or os.environ.get("DELTA_PROVIDER") or ""
        if wanted:
            provider, _, mode = wanted.partition(":")
            if provider == "fake":
                selected: FakeMode = (
                    mode if mode in FAKE_MODES else "scripted"  # type: ignore[assignment]
                )
                return ChatModelFactory.build(ModelConfig(provider="fake", model=selected))
            if provider == "anthropic" or provider in VENDOR_PRESETS:
                return ChatModelFactory.build(ModelConfig(provider=provider))
            raise DeltaError(
                f"未找到可用的 Provider（尝试顺序：{wanted}）。"
                "可选：anthropic / openai / deepseek / qwen / fake。"
            )

        # 环境变量 Key 探测顺序对齐旧版：anthropic → deepseek → qwen → openai
        for provider in ("anthropic", "deepseek", "qwen", "openai"):
            if _env_key_for(provider):
                return ChatModelFactory.build(ModelConfig(provider=provider))

        raise DeltaError(
            "未找到可用的 Provider（尝试顺序：anthropic/deepseek/qwen/openai）。"
            "请设置对应 API Key（ANTHROPIC_API_KEY / DEEPSEEK_API_KEY /"
            " DASHSCOPE_API_KEY / OPENAI_API_KEY），或设置 DELTA_PROVIDER，"
            "或运行 `delta-lg models add` 保存配置。"
        )
