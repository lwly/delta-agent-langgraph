"""BudgetPolicy：预算百分比与耗尽文案（纯函数，§2.3 guard 节点）。

本模块的「预算」指的是会话级 tokens/cost 上限（200k / $5），
不是厂商账户配额，也不是单次模型调用的上下文窗口（后者属 context.window_tokens）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

__all__ = ["BudgetPolicy", "GuardVerdict"]


class _LimitsLike(Protocol):
    """BudgetPolicy 只需 limits 的四个预算字段（结构子类型，避免循环依赖）。"""

    token_budget: int
    cost_budget: float
    warn_pct: float


@dataclass
class GuardVerdict:
    """guard 判定结果：pct / 是否耗尽 / 是否预警 / 耗尽文案。"""

    pct: float
    exhausted: bool
    warn: bool
    message: str


class BudgetPolicy:
    """预算百分比计算与文案（无状态；口径平移旧版 BudgetManager.check）。"""

    @staticmethod
    def pct(budget: dict[str, Any], limits: _LimitsLike) -> float:
        """used_pct = max(tokens/token_budget, cost/cost_budget)。"""
        used_tokens = int(budget.get("input_tokens", 0)) + int(budget.get("output_tokens", 0))
        token_pct = used_tokens / limits.token_budget if limits.token_budget else 0.0
        cost = float(budget.get("cost", 0.0))
        cost_pct = cost / limits.cost_budget if limits.cost_budget else 0.0
        return max(token_pct, cost_pct)

    @staticmethod
    def check(
        budget: dict[str, Any], limits: _LimitsLike, warned: bool = False
    ) -> GuardVerdict:
        """综合判定：耗尽 / 预警（每 run 仅一次）/ 正常。"""
        used_tokens = int(budget.get("input_tokens", 0)) + int(budget.get("output_tokens", 0))
        token_pct = used_tokens / limits.token_budget if limits.token_budget else 0.0
        cost = float(budget.get("cost", 0.0))
        cost_pct = cost / limits.cost_budget if limits.cost_budget else 0.0
        pct = max(token_pct, cost_pct)
        if token_pct >= 1.0 or cost_pct >= 1.0:
            message = BudgetPolicy.exhausted_msg(budget, limits)
            return GuardVerdict(pct=pct, exhausted=True, warn=True, message=message)
        warn = pct >= limits.warn_pct and not warned
        return GuardVerdict(pct=pct, exhausted=False, warn=warn, message="")

    @staticmethod
    def exhausted_msg(budget: dict[str, Any], limits: _LimitsLike) -> str:
        """耗尽文案（与旧版一致：优先成本，否则 tokens）。"""
        used_tokens = int(budget.get("input_tokens", 0)) + int(budget.get("output_tokens", 0))
        cost = float(budget.get("cost", 0.0))
        token_pct = used_tokens / limits.token_budget if limits.token_budget else 0.0
        cost_pct = cost / limits.cost_budget if limits.cost_budget else 0.0
        if cost_pct >= 1.0 and token_pct < 1.0:
            return f"成本预算耗尽：已用 {cost:.4f}/{limits.cost_budget}"
        return f"Token 预算耗尽：已用 {used_tokens}/{limits.token_budget}"
