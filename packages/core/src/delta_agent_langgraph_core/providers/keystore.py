"""API Key 加密存储（keyring 优先 + AES-256-GCM 兜底，K7 v1.1 口径）。

本模块的「Key 加密」指的是 API Key 在本机落盘/钥匙串的静态保护，
不是传输加密（HTTPS 由 httpx 承担），也不是与 TS/旧版密文的互操作。

方案：
- keyring 可用时优先：明文入钥匙串，models.json 存 ``keyring:v1`` 标记；
- 否则 AES-256-GCM 文件加密：master key 为 32 字节随机数，首次使用时生成，
  存 ``~/.delta-lg/secret.key``（权限 0600）；密文格式 ``enc:v1:<iv>:<tag>:<data>``
  （各段 base64，无 salt 段）；
- models.json 中无标记前缀的值按明文处理（便于手工编辑配置）。
"""

from __future__ import annotations

import base64
import os
import sys
from pathlib import Path

import keyring as _keyring_mod
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from delta_agent_langgraph_shared import ConfigDirs

KEYRING_SERVICE = "delta-agent-lg"
_KEYRING_MARKER = "keyring:v1"
_ENC_PREFIX = "enc:v1:"

__all__ = ["KEYRING_SERVICE", "KeyStore", "keyring_usable"]


def keyring_usable() -> bool:
    """探测系统钥匙串是否可用（fail backend / 异常视为不可用）。

    ``PYTHON_KEYRING_BACKEND`` 声明为 null / fail 后端时直接判不可用——
    该环境变量 keyring 包只在 import 时读取，运行期显式覆盖（测试隔离、
    无钥匙串环境）在本函数调用期生效。
    """
    try:
        declared = os.environ.get("PYTHON_KEYRING_BACKEND", "").lower()
        if declared and ("null" in declared or "fail" in declared):
            return False
        backend = _keyring_mod.get_keyring()
        name = f"{type(backend).__module__}.{type(backend).__name__}".lower()
        if "fail" in name:
            return False
        return bool(getattr(backend, "priority", 0))
    except Exception:  # noqa: BLE001 - 任何探测异常都按不可用降级
        return False


class KeyStore:
    """API Key 的存取与加解密（keyring 优先，文件加密兜底）。"""

    def __init__(
        self,
        *,
        keyring_enabled: bool | None = None,
        secret_path: Path | None = None,
    ) -> None:
        self._keyring_enabled = (
            keyring_usable() if keyring_enabled is None else keyring_enabled
        )
        self._secret_path = secret_path or ConfigDirs.secret_key_path()

    def _load_master_key(self) -> bytes:
        """读取或生成 32 字节 master key（0600）。"""
        path = self._secret_path
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            data = path.read_bytes()
            # 严格 32 字节校验（随机字节可能含空白字符，禁用 strip/截断语义）
            if len(data) == 32:
                return data
        key = os.urandom(32)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, key)
        finally:
            os.close(fd)
        if sys.platform != "win32":
            os.chmod(path, 0o600)
        return key

    def encrypt(self, plain: str) -> str:
        """AES-256-GCM 加密为 ``enc:v1:<iv>:<tag>:<data>``。"""
        key = self._load_master_key()
        iv = os.urandom(12)
        ct_with_tag = AESGCM(key).encrypt(iv, plain.encode("utf-8"), None)
        data, tag = ct_with_tag[:-16], ct_with_tag[-16:]
        b64 = base64.b64encode
        return f"{_ENC_PREFIX}{b64(iv).decode()}:{b64(tag).decode()}:{b64(data).decode()}"

    def decrypt(self, stored: str) -> str:
        """解密 ``enc:v1:`` 密文；无前缀按明文返回；不可解密返回空串。"""
        if not stored.startswith(_ENC_PREFIX):
            return stored
        try:
            parts = stored[len(_ENC_PREFIX) :].split(":")
            if len(parts) != 3:
                return ""
            iv, tag, data = (base64.b64decode(part) for part in parts)
            key = self._load_master_key()
            plain = AESGCM(key).decrypt(iv, data + tag, None)
            return plain.decode("utf-8")
        except Exception:  # noqa: BLE001 - 篡改/密钥轮换按不可解密处理
            return ""

    def set(self, key_id: str, key: str) -> str:
        """存入 Key，返回应写入 models.json 的存储形态（标记或密文）。"""
        if self._keyring_enabled:
            try:
                _keyring_mod.set_password(KEYRING_SERVICE, key_id, key)
                return _KEYRING_MARKER
            except Exception:  # noqa: BLE001 - 钥匙串写失败 → 文件加密兜底
                pass
        return self.encrypt(key)

    def get(self, key_id: str, stored: str) -> str:
        """按存储形态解出明文 Key；不可解密返回空串（调用方报错重录）。"""
        if stored == _KEYRING_MARKER:
            try:
                return _keyring_mod.get_password(KEYRING_SERVICE, key_id) or ""
            except Exception:  # noqa: BLE001 - 钥匙串读失败按空处理
                return ""
        return self.decrypt(stored)
