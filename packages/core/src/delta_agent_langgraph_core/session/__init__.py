"""session —— 会话库 + AgentService（业务库真相与事件落库）。

本模块的「会话」指的是业务库 agent.db 的项目/会话/消息/用量/压缩记录，
不是 LangGraph 检查点线程（后者属 runtime 包）。
"""

from .db import open_db, transaction
from .migrations import MigrationRunner
from .runs import build_run_summaries, build_run_timeline, split_task_rows
from .search import SearchHit, SearchService
from .service import AgentService, SessionHandle
from .store import (
    MessageRow,
    ProjectRow,
    SessionResultStore,
    SessionRow,
    SessionStore,
    TrashItem,
)
from .tasks import PlanNode, PlanTaskStore

__all__ = [
    "AgentService",
    "MessageRow",
    "MigrationRunner",
    "PlanNode",
    "PlanTaskStore",
    "ProjectRow",
    "SearchHit",
    "SearchService",
    "SessionHandle",
    "SessionResultStore",
    "SessionRow",
    "SessionStore",
    "TrashItem",
    "build_run_summaries",
    "build_run_timeline",
    "open_db",
    "split_task_rows",
    "transaction",
]
