"""错误分层与 CLI 退出码契约。

本模块的「错误」指的是可抛异常分层（DeltaError 及子类），**不是**事件载荷中的
``AgentError`` 数据模型（见 ``types.py``）。工具失败不抛出中断主循环，而是封装为
``ToolResult(ok=False)`` 作为 Observation 回喂（对齐旧版自愈策略）。

退出码 0–5（T09/M3 起全量生效，语义对齐旧版 ``delta_agent_cli/headless.py``）：

- 0 ``EXIT_OK``：事件流正常收尾（``done``），无 error、预算未耗尽；
- 1 ``EXIT_GENERIC_ERROR``：命令层编排异常（Provider 解析失败、会话不存在等）；
- 2 ``EXIT_ENGINE_FATAL``：流中出现 ``error`` 事件且非轮次上限（provider_error、
  计划环检测、节点执行失败等）；
- 3 ``EXIT_MAX_TURNS``：流中出现 ``error`` 事件且 message 含判定契约文案
  「已达最大轮次上限」（跨版本稳定契约，禁止改动 finish 文案）；
- 4 ``EXIT_BUDGET_EXHAUSTED``：流中出现过 ``budget_warning(used_pct >= 1.0)``，
  优先级高于 failed 判定；
- 5 ``EXIT_INTERRUPTED``：``KeyboardInterrupt``/SIGINT，仍输出 JSON 报告后退出。
"""

from __future__ import annotations


class DeltaError(Exception):
    """所有业务异常的基类。``code`` 为 snake_case 稳定错误码。"""

    code: str = "delta_error"

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code


class ProviderError(DeltaError):
    """LLM Provider 层错误（网络/鉴权/流解析等）。"""

    code = "provider_error"


class ToolError(DeltaError):
    """工具执行错误。引擎捕获后回喂 Observation，不中断主循环。"""

    code = "tool_error"


class SandboxError(DeltaError):
    """路径沙箱/命令白名单拒绝（逃逸防护）。"""

    code = "sandbox_error"


class BudgetExceededError(DeltaError):
    """会话预算（tokens/成本）耗尽。"""

    code = "budget_exceeded"


class StorageError(DeltaError):
    """SQLite 存储/迁移错误。"""

    code = "storage_error"


# ── CLI 退出码契约（0–5 全语义，判定顺序 5/1 → 4 → (3|2) → 0）──────────────
EXIT_OK = 0
EXIT_GENERIC_ERROR = 1
EXIT_ENGINE_FATAL = 2
EXIT_MAX_TURNS = 3
EXIT_BUDGET_EXHAUSTED = 4
EXIT_INTERRUPTED = 5
