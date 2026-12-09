"""错误分层与退出码契约单测（口径对齐旧版 errors.py）。"""

from __future__ import annotations

import pytest

from delta_agent_langgraph_shared.errors import (
    EXIT_BUDGET_EXHAUSTED,
    EXIT_ENGINE_FATAL,
    EXIT_GENERIC_ERROR,
    EXIT_INTERRUPTED,
    EXIT_MAX_TURNS,
    EXIT_OK,
    BudgetExceededError,
    DeltaError,
    ProviderError,
    SandboxError,
    StorageError,
    ToolError,
)


@pytest.mark.parametrize(
    ("exception_type", "code"),
    [
        (DeltaError, "delta_error"),
        (ProviderError, "provider_error"),
        (ToolError, "tool_error"),
        (SandboxError, "sandbox_error"),
        (BudgetExceededError, "budget_exceeded"),
        (StorageError, "storage_error"),
    ],
)
def test_error_codes_and_inheritance(exception_type: type[DeltaError], code: str) -> None:
    error = exception_type("boom")
    assert isinstance(error, DeltaError)
    assert error.code == code
    assert error.message == "boom"
    assert str(error) == "boom"

    custom = exception_type("boom", code="custom_code")
    assert custom.code == "custom_code"


def test_exit_code_contract() -> None:
    assert (EXIT_OK, EXIT_GENERIC_ERROR) == (0, 1)
    assert (EXIT_ENGINE_FATAL, EXIT_MAX_TURNS) == (2, 3)
    assert (EXIT_BUDGET_EXHAUSTED, EXIT_INTERRUPTED) == (4, 5)
