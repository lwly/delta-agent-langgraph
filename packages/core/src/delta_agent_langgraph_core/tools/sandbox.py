"""路径沙箱与命令白名单（§8 红线 7）。

本模块的「沙箱」指的是把工具路径参数 resolve 后限定在 ``ctx.project_root`` 内，
不是 ~/.delta-lg 配置目录隔离（后者由 shared/config.py::ConfigDirs 负责），
也不是容器级沙箱（P2）。

防护：``../`` 逃逸、绝对路径注入、软链接逃逸（含中间目录软链接 + 叶子不存在）、
根目录不存在 fail-closed、复合 shell 元字符不放行。
"""

from __future__ import annotations

import re
from pathlib import Path

from delta_agent_langgraph_shared import SandboxError

COMMAND_WHITELIST: frozenset[str] = frozenset(
    {
        "node", "npm", "npx", "pnpm", "yarn", "tsc", "vitest", "jest",
        "git", "ls", "cat", "head", "tail", "wc", "grep", "find", "echo",
        "python3", "python", "pip", "cargo", "go", "make", "diff", "sort", "uniq",
    }
)

_ASSIGN_PREFIX = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_EXPORT_KEYWORD = re.compile(r"^export(?=\s|$)")
_ASSIGN_UNSAFE = ("$(", "`")
_SHELL_META = re.compile(r";|&&|\|\||\||\n|`|\$\(")


def _consume_plain_assignment(s: str) -> int:
    """消费一个纯环境变量赋值 VAR=value，返回字符数；含命令替换则返回 -1。"""
    match = _ASSIGN_PREFIX.match(s)
    if not match:
        return -1
    rest = s[match.end() :]
    if rest.startswith('"'):
        end = rest.find('"', 1)
        if end == -1:
            return -1
        value_len = end + 1
        unsafe = any(token in rest[1:end] for token in _ASSIGN_UNSAFE)
    elif rest.startswith("'"):
        end = rest.find("'", 1)
        if end == -1:
            return -1
        value_len = end + 1
        unsafe = False
    else:
        value_len = next((i for i, ch in enumerate(rest) if ch.isspace()), len(rest))
        unsafe = any(token in rest[:value_len] for token in _ASSIGN_UNSAFE)
    return -1 if unsafe else match.end() + value_len


def first_command_token(command: str) -> str:
    """取首个真实命令 token：剥离 export 与纯赋值前缀（N10 口径）。"""
    s = command.strip()
    if _EXPORT_KEYWORD.match(s):
        s = s[len("export") :].lstrip()
    while True:
        if not s:
            return ""
        consumed = _consume_plain_assignment(s)
        if consumed >= 0:
            s = s[consumed:].lstrip()
            continue
        if s.startswith(";"):
            s = re.sub(r"^;\s*", "", s, count=1)
            continue
        break
    tokens = s.split()
    return tokens[0] if tokens else ""


def command_allowlist(command: str) -> bool:
    """无 shell 元字符且首 token 在白名单内才免确认。"""
    if _SHELL_META.search(command):
        return False
    return first_command_token(command) in COMMAND_WHITELIST


class PathSandbox:
    """无状态路径沙箱单例（供各内置工具复用）。"""

    def assert_inside(self, root: Path, path: Path) -> Path:
        """校验 path 落在 root 内，返回 resolve 后的绝对路径。"""
        path_str = str(path)
        if not path_str or not path_str.strip():
            raise SandboxError("path is required")
        try:
            root_real = root.resolve(strict=True)
        except OSError as exc:
            raise SandboxError(f"project root not found: {root}") from exc
        resolved = (root_real / path_str).resolve()
        if resolved != root_real and root_real not in resolved.parents:
            raise SandboxError(f"path escapes project sandbox: {path_str}")
        return resolved

    def command_allowlist(self, command: str) -> bool:
        """命令是否命中白名单（复合命令一律不放行）。"""
        return command_allowlist(command)


SANDBOX = PathSandbox()
