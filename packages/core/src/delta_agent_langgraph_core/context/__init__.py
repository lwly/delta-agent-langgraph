"""context —— 预算与工作集压缩策略。

本模块的「context」指的是即将发给 LLM 的工作集（working set）治理，
不是会话库中的历史消息存储（后者永不删除）。
"""

from .budget import BudgetPolicy, GuardVerdict
from .compressor import CompactionRecord, CompactResult, ContextCompressor, project_working_set
from .token_est import TokenEstimator

__all__ = [
    "BudgetPolicy",
    "CompactResult",
    "CompactionRecord",
    "ContextCompressor",
    "GuardVerdict",
    "TokenEstimator",
    "project_working_set",
]
