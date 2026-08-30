"""Evaluation: does a change to the prompt, the loop, or the model make it better?

Importable as a library (`run_suite`) and runnable from the CLI
(`agentloop eval`). Both paths share the same graders, so a number quoted from
CI and a number from a laptop mean the same thing.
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
