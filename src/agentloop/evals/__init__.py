"""评测：改了 prompt、改了循环、换了模型，到底有没有变好？

既能当库用（`run_suite`），也能从 CLI 跑（`agentloop eval`）。两条路走的是同一套
评分器，所以 CI 里报出来的数字和笔记本上跑出来的数字是同一个意思。
"""

from __future__ import annotations

from .harness import (
    CheckResult,
    EvalReport,
    TaskResult,
    make_judge,
    run_suite,
    run_task,
    write_report,
)
from .tasks import EVAL_NOW, SUITE, SUITES, EvalTask

__all__ = [
    "EVAL_NOW",
    "SUITE",
    "SUITES",
    "CheckResult",
    "EvalReport",
    "EvalTask",
    "TaskResult",
    "make_judge",
    "run_suite",
    "run_task",
    "write_report",
]
