"""配置目录约定 —— 路径解析的**唯一来源**（隔离红线实现点，§8 红线 5）。

本模块的「配置目录」指的是 LangGraph 版专属的 ``~/.delta-lg/``（用户级）与
``<root>/.delta-lg/``（项目级），**不是** TS 版 ``~/.delta/`` / ``.delta/``，
也**不是**旧版 ``~/.delta-py/`` / ``.delta-py/``。

🔴 隔离红线：任何代码路径不得读/写 TS 版或旧版配置目录；所有路径解析经过本模块，
业务代码禁止硬编码配置目录字样。``checkpoint_path()`` 为 M2 预留，落到独立
``~/.delta-lg/checkpoints.db``，与 ``agent.db`` 分文件。
"""

from __future__ import annotations

from pathlib import Path

DIR_NAME = ".delta-lg"
"""配置目录名（用户级与项目级共用）。唯一合法取值，禁止在业务代码中另行拼写。"""

FILES: dict[str, str] = {
    # 用户级 ~/.delta-lg/
    "models": "models.json",
    "mcp": "mcp.json",
    "cron": "cron.json",
    "db": "agent.db",
    "checkpoints": "checkpoints.db",
    "secret_key": "secret.key",
    "plugin_trust": "plugin-trust.json",
    # 项目级 <root>/.delta-lg/（mcp.json / models.json 同名复用）
    "agent_md": "agent.md",
    "skills": "skills",
}
"""语义名 → 文件/目录名 的唯一映射。新增配置文件先在此登记。"""


class ConfigDirs:
    """全部基于 ``~/.delta-lg`` 与 ``<root>/.delta-lg`` 的路径解析。

    home 解析依赖 ``Path.home()``（POSIX 读 HOME，Windows 读 USERPROFILE），
    测试可通过隔离 HOME/USERPROFILE 实现零污染。
    """

    @staticmethod
    def user_dir() -> Path:
        """用户级配置目录 ``~/.delta-lg/``。"""
        return Path.home() / DIR_NAME

    @staticmethod
    def project_dir(root: Path) -> Path:
        """项目级配置目录 ``<root>/.delta-lg/``。"""
        return root / DIR_NAME

    @staticmethod
    def db_path() -> Path:
        """独立会话库 ``~/.delta-lg/agent.db``。"""
        return ConfigDirs.user_dir() / FILES["db"]

    @staticmethod
    def checkpoint_path() -> Path:
        """M2 检查点库 ``~/.delta-lg/checkpoints.db``（与业务库分文件）。"""
        return ConfigDirs.user_dir() / FILES["checkpoints"]

    @staticmethod
    def secret_key_path() -> Path:
        """Key 加密 master key ``~/.delta-lg/secret.key``（权限 0600，M2 落地）。"""
        return ConfigDirs.user_dir() / FILES["secret_key"]

    @staticmethod
    def user_file(key: str) -> Path:
        """按 FILES 语义名取用户级文件路径。"""
        return ConfigDirs.user_dir() / FILES[key]

    @staticmethod
    def project_file(root: Path, key: str) -> Path:
        """按 FILES 语义名取项目级文件路径。"""
        return ConfigDirs.project_dir(root) / FILES[key]
