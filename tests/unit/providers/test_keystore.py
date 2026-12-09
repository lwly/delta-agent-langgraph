"""KeyStore 单元测试：AES-256-GCM 往返 / 0600 / keyring 降级 / 容错。

conftest 已置 ``PYTHON_KEYRING_BACKEND=keyring.backends.null.Keyring``（priority 0），
默认路径 ``keyring_usable()`` 为 False → 走文件加密；keyring 路径用 monkeypatch
模拟 set_password/get_password 验证标记写入与降级。
"""

from __future__ import annotations

import os

import pytest

from delta_agent_langgraph_core.providers.keystore import KEYRING_SERVICE, KeyStore, keyring_usable
from delta_agent_langgraph_shared import ConfigDirs

_ENC_PREFIX = "enc:v1:"


def test_keyring_unusable_in_tests() -> None:
    """测试环境 null backend → keyring 不可用（文件加密路径）。"""
    assert keyring_usable() is False


def test_encrypt_decrypt_roundtrip(tmp_path) -> None:
    """加密 → 解密还原明文；密文带 enc:v1: 前缀。"""
    store = KeyStore(keyring_enabled=False, secret_path=tmp_path / "secret.key")
    cipher = store.encrypt("sk-abc123")
    assert cipher.startswith(_ENC_PREFIX)
    assert "sk-abc123" not in cipher
    assert store.decrypt(cipher) == "sk-abc123"


def test_decrypt_plaintext_passthrough(tmp_path) -> None:
    """无前缀的存储值按明文返回（手工编辑配置兼容）。"""
    store = KeyStore(keyring_enabled=False, secret_path=tmp_path / "secret.key")
    assert store.decrypt("plain-key") == "plain-key"


def test_master_key_file_0600(tmp_path) -> None:
    """首次加密生成 secret.key 且权限 0600（POSIX）。"""
    path = tmp_path / "secret.key"
    store = KeyStore(keyring_enabled=False, secret_path=path)
    store.encrypt("sk-test")
    assert path.exists()
    assert len(path.read_bytes()) == 32
    assert os.stat(path).st_mode & 0o777 == 0o600


def test_master_key_reused_across_instances(tmp_path) -> None:
    """两个实例共用同一 secret.key → 密文互通。"""
    path = tmp_path / "secret.key"
    writer = KeyStore(keyring_enabled=False, secret_path=path)
    reader = KeyStore(keyring_enabled=False, secret_path=path)
    cipher = writer.encrypt("sk-shared")
    assert reader.decrypt(cipher) == "sk-shared"


def test_decrypt_tampered_returns_empty(tmp_path) -> None:
    """密文被篡改 / master key 更换 → 解密失败返回空串（不抛异常）。"""
    path = tmp_path / "secret.key"
    store = KeyStore(keyring_enabled=False, secret_path=path)
    cipher = store.encrypt("sk-abc")
    tampered = cipher[:-4] + "AAAA"
    assert store.decrypt(tampered) == ""
    # 换 master key（删除重建为不同随机数）
    path.write_bytes(os.urandom(32))
    assert store.decrypt(cipher) == ""
    # 段数错误
    assert store.decrypt(_ENC_PREFIX + "a:b") == ""


def test_master_key_invalid_length_regenerated(tmp_path) -> None:
    """secret.key 非 32 字节 → 重新生成（旧行为按不存在处理）。"""
    path = tmp_path / "secret.key"
    path.write_bytes(b"short")
    store = KeyStore(keyring_enabled=False, secret_path=path)
    store.encrypt("sk-test")
    assert len(path.read_bytes()) == 32


def test_set_degrades_to_file_encryption(tmp_path) -> None:
    """keyring 不可用 → set 返回 enc:v1: 密文（get 可解出）。"""
    store = KeyStore(keyring_enabled=False, secret_path=tmp_path / "secret.key")
    stored = store.set("deepseek", "sk-deepseek-key")
    assert stored.startswith(_ENC_PREFIX)
    assert store.get("deepseek", stored) == "sk-deepseek-key"


def test_set_uses_keyring_when_available(tmp_path, monkeypatch) -> None:
    """keyring 可用 → 明文入钥匙串，models.json 存 keyring:v1 标记。"""
    passwords: dict[tuple[str, str], str] = {}
    monkeypatch.setattr("keyring.set_password", lambda s, u, p: passwords.__setitem__((s, u), p))
    monkeypatch.setattr("keyring.get_password", lambda s, u: passwords.get((s, u), ""))
    store = KeyStore(keyring_enabled=True, secret_path=tmp_path / "secret.key")
    stored = store.set("deepseek", "sk-kr-key")
    assert stored == "keyring:v1"
    assert passwords[(KEYRING_SERVICE, "deepseek")] == "sk-kr-key"
    assert store.get("deepseek", stored) == "sk-kr-key"


def test_set_keyring_write_failure_degrades(tmp_path, monkeypatch) -> None:
    """钥匙串写失败 → 静默降级文件加密。"""
    def _boom(service: str, user: str, password: str) -> None:
        raise RuntimeError("keyring backend error")

    monkeypatch.setattr("keyring.set_password", _boom)
    store = KeyStore(keyring_enabled=True, secret_path=tmp_path / "secret.key")
    stored = store.set("deepseek", "sk-fallback")
    assert stored.startswith(_ENC_PREFIX)
    assert store.get("deepseek", stored) == "sk-fallback"


def test_get_keyring_missing_returns_empty(tmp_path, monkeypatch) -> None:
    """keyring:v1 标记但钥匙串无值（换机器）→ 返回空串由调用方报错重录。"""
    monkeypatch.setattr("keyring.get_password", lambda s, u: None)
    store = KeyStore(keyring_enabled=True, secret_path=tmp_path / "secret.key")
    assert store.get("deepseek", "keyring:v1") == ""


def test_default_secret_path_is_user_dir() -> None:
    """默认 secret 路径为 ~/.delta-lg/secret.key（ConfigDirs 唯一来源）。"""
    store = KeyStore(keyring_enabled=False)
    expected = ConfigDirs.secret_key_path()
    assert store._secret_path == expected


@pytest.mark.parametrize("backend,priority,expected", [
    ("keyring.backends.null.Keyring", 0, False),
    ("some.backends.chainer", 5, True),
])
def test_keyring_usable_by_priority(tmp_path, monkeypatch, backend, priority, expected) -> None:
    """priority>0 视为可用；fail backend / priority 0 视为不可用（清除 env 覆盖）。"""
    monkeypatch.delenv("PYTHON_KEYRING_BACKEND", raising=False)

    class _FakeBackend:
        pass

    _FakeBackend.__module__ = backend
    _FakeBackend.priority = priority
    monkeypatch.setattr("keyring.get_keyring", lambda: _FakeBackend())
    assert keyring_usable() is expected
