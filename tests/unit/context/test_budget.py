"""T04：BudgetPolicy 纯函数与耗尽文案。"""

from __future__ import annotations

from delta_agent_langgraph_core.context import BudgetPolicy
from delta_agent_langgraph_core.graph.state import RunLimits


def test_pct_uses_max_of_tokens_and_cost() -> None:
    """pct = max(tokens/token_budget, cost/cost_budget)。"""
    limits = RunLimits(token_budget=200_000, cost_budget=5.0)
    assert BudgetPolicy.pct({"input_tokens": 100_000, "output_tokens": 0}, limits) == 0.5
    assert BudgetPolicy.pct({"input_tokens": 0, "output_tokens": 0, "cost": 2.5}, limits) == 0.5
    assert (
        BudgetPolicy.pct(
            {"input_tokens": 150_000, "output_tokens": 0, "cost": 4.5}, limits
        )
        == 0.9
    )


def test_exhausted_message_token_vs_cost() -> None:
    """耗尽文案：成本优先，否则 tokens（与旧版一致）。"""
    limits = RunLimits(token_budget=100, cost_budget=5.0)
    assert (
        BudgetPolicy.exhausted_msg({"input_tokens": 120, "output_tokens": 0}, limits)
        == "Token 预算耗尽：已用 120/100"
    )
    assert (
        BudgetPolicy.exhausted_msg(
            {"input_tokens": 10, "output_tokens": 0, "cost": 6.0}, limits
        )
        == "成本预算耗尽：已用 6.0000/5.0"
    )


def test_check_warn_once() -> None:
    """warning 仅在未 warned 时返回 True。"""
    limits = RunLimits(token_budget=100, cost_budget=5.0, warn_pct=0.8)
    verdict = BudgetPolicy.check({"input_tokens": 80, "output_tokens": 0}, limits)
    assert verdict.warn is True
    assert verdict.exhausted is False
    verdict_again = BudgetPolicy.check(
        {"input_tokens": 80, "output_tokens": 0}, limits, warned=True
    )
    assert verdict_again.warn is False
