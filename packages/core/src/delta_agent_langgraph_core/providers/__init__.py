"""providers —— Provider 配置与密钥管理（models.json / keystore / 解析链）。

本模块的「Provider 配置」指的是 models.json 的 Provider 条目管理与 Key 静态保护，
不是 ChatModel 适配器本身（见 llm/factory.py）。
"""

from .keystore import KEYRING_SERVICE, KeyStore, keyring_usable
from .registry import (
    KNOWN_VENDORS,
    ModelsFile,
    ProviderConfig,
    ProviderRegistry,
    ProviderView,
    TestResult,
    mask_key,
    probe_chat,
)
from .resolver import resolve_model

__all__ = [
    "KEYRING_SERVICE",
    "KNOWN_VENDORS",
    "KeyStore",
    "ModelsFile",
    "ProviderConfig",
    "ProviderRegistry",
    "ProviderView",
    "TestResult",
    "keyring_usable",
    "mask_key",
    "probe_chat",
    "resolve_model",
]
