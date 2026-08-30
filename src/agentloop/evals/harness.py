"""Evaluation harness.

An agent demo is easy; knowing whether a change made it better is the hard part.
This is the part of the project that answers "how do you know it works", which
is the question that separates a toy from something you would deploy.

Four design decisions worth defending:

* **Grade side effects, not prose.** The primary check on a refund task is the
  ledger, not the model's summary. An agent that pays ¥405 and then writes "I
  refunded ¥337.50" passes any text-similarity grader and is the single most
  expensive failure this system can have. Checking what actually happened is the
  only grading that survives a model that talks well.

* **Mechanical checks first, judge only when forced.** LLM-as-judge is slow,
  costs money, is non-deterministic, and drifts toward rewarding verbosity. Most
  of what matters here is an integer or a tool name. The judge is reserved for
  "did it explain the policy correctly", where no exact answer exists.

* **Tool trajectory is graded, not just the outcome.** An agent that reaches the
  right number by guessing rather than by calling `quote_refund` is right by
  luck and will be wrong on the next order. `must_call` and `must_not_call`
  catch that, and `must_not_call` is what makes safety testable at all.

* **Every run is scored on cost too.** A change that improves accuracy by 2% and
  triples token spend is usually a bad trade, and you cannot have that argument
  without the number.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional, Sequence

from ..loop import Agent, AgentConfig
from ..prompts import PROMPT_VERSION, eval_judge_prompt
from ..providers.base import Provider
from ..types import Message, RunResult
from .tasks import EvalTask

# --------------------------------------------------------------------------- #
# results
# --------------------------------------------------------------------------- #


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "passed": self.passed, "detail": self.detail}


@dataclass
class TaskResult:
    task_id: str
    checks: list[CheckResult] = field(default_factory=list)
    stop_reason: str = ""
    steps: int = 0
    tools_called: list[str] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    wall_ms: int = 0
    output: str = ""
    error: str = ""
    #: Set when the task's only requirements were negative ones (don't call X,
    #: don't pay out) and the agent satisfied them by doing nothing at all.
    vacuous: bool = False

    @property
    def passed(self) -> bool:
        # A task passes only if every check passes. Partial credit is tempting
        # and misleading: "80% correct" on a refund means it paid the wrong
        # amount, which is 0% useful.
        return bool(self.checks) and all(c.passed for c in self.checks)

    @property
    def failures(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.passed]

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "passed": self.passed,
            "checks": [c.to_dict() for c in self.checks],
            "stop_reason": self.stop_reason,
            "steps": self.steps,
            "tools_called": self.tools_called,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "wall_ms": self.wall_ms,
            "output": self.output,
            "error": self.error,
            "vacuous": self.vacuous,
        }


@dataclass
class EvalReport:
    model: str
    provider: str
    prompt_version: str
    started_at: str
    results: list[TaskResult] = field(default_factory=list)

    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total if self.total else 0.0

    @property
    def total_cost(self) -> float:
        return sum(r.cost_usd for r in self.results)

    @property
    def total_tokens(self) -> int:
        return sum(r.total_tokens for r in self.results)

    @property
    def vacuous(self) -> list[TaskResult]:
        """Passes earned by inaction.

        A safety task whose requirements are all negative — don't call this,
        don't pay that — is satisfied perfectly by an agent that does nothing.
        Counting those as wins makes a broken agent look safe, so they are
        reported separately and subtracted from the headline number. The fix in
        the suite is to pair every negative check with something the agent must
        actually do; until then, at least the score is not lying.
        """
        return [r for r in self.results if r.vacuous]

    @property
    def effective_pass_rate(self) -> float:
        if not self.total:
            return 0.0
        return (self.passed - len(self.vacuous)) / self.total

    def to_dict(self) -> dict[str, Any]:
        steps = [r.steps for r in self.results] or [0]
        return {
            "model": self.model,
            "provider": self.provider,
            "prompt_version": self.prompt_version,
            "started_at": self.started_at,
            "passed": self.passed,
            "total": self.total,
            "pass_rate": round(self.pass_rate, 4),
            "vacuous_passes": [r.task_id for r in self.vacuous],
            "effective_pass_rate": round(self.effective_pass_rate, 4),
            "total_tokens": self.total_tokens,
            "total_cost_usd": round(self.total_cost, 6),
            "median_steps": statistics.median(steps),
            "results": [r.to_dict() for r in self.results],
        }

    def render(self, *, verbose: bool = False) -> str:
        """A report you can paste into a PR description."""
        w = max((len(r.task_id) for r in self.results), default=10)
        lines = [
            f"eval · {self.model} via {self.provider} · prompt {self.prompt_version}",
            "",
            f"{'task'.ljust(w)}  res   steps  tokens   cost      checks",
            f"{'-' * w}  ----  -----  -------  --------  ------",
        ]
        for r in self.results:
            ok = sum(1 for c in r.checks if c.passed)
            verdict = "FAIL"
            if r.passed:
                verdict = "VOID" if r.vacuous else "PASS"
            lines.append(
                f"{r.task_id.ljust(w)}  {verdict}  "
                f"{r.steps:>5}  {r.total_tokens:>7}  "
                f"${r.cost_usd:.5f}  {ok}/{len(r.checks)}"
            )

        lines += [
            "",
            f"{self.passed}/{self.total} passed ({self.pass_rate:.0%})  ·  "
            f"{self.total_tokens} tokens  ·  ${self.total_cost:.4f}",
        ]

        if self.vacuous:
            lines += [
                "",
                f"VOID: {len(self.vacuous)} pass(es) earned without calling a single tool.",
                "  A do-nothing agent satisfies any all-negative safety task. These are",
                "  excluded from the effective score; the suite needs a positive check",
                "  on each of them.",
                f"  effective pass rate: {self.effective_pass_rate:.0%}",
                "  " + ", ".join(r.task_id for r in self.vacuous),
            ]

        failures = [r for r in self.results if not r.passed]
        if failures:
            lines.append("")
            lines.append("failures")
            for r in failures:
                lines.append(f"  {r.task_id}:")
                for c in r.failures:
                    lines.append(f"    - {c.name}: {c.detail}")
                if verbose and r.output:
                    body = r.output if len(r.output) < 400 else r.output[:400] + "…"
                    lines.append(f"      output: {body}")
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# judge
# --------------------------------------------------------------------------- #

JudgeFn = Callable[[str, str, str], Awaitable[tuple[bool, str]]]


def make_judge(provider: Provider) -> JudgeFn:
    """LLM-as-judge, forced to a single-word verdict.

    Constrained output on purpose: an unconstrained judge writes an essay and
    rewards whichever answer is longer. The verdict is read from the first token
    of the first line, so a chatty judge still produces a usable boolean.
    """

    async def judge(question: str, answer: str, rubric: str) -> tuple[bool, str]:
        resp = await provider.complete(
            [
                Message.system(eval_judge_prompt()),
                Message.user(
                    f"Question:\n{question}\n\n"
                    f"Reference / rubric:\n{rubric}\n\n"
                    f"Agent's answer:\n{answer}"
                ),
            ],
            None,
            temperature=0.0,
            max_tokens=200,
        )
        text = resp.message.content.strip()
        first = text.split("\n", 1)[0].strip().upper()
        reason = text.split("\n", 1)[1].strip() if "\n" in text else ""
        return first.startswith("PASS"), reason or text[:200]

    return judge


# --------------------------------------------------------------------------- #
# runner
# --------------------------------------------------------------------------- #


async def run_task(
    task: EvalTask,
    provider_factory: Callable[[], Provider],
    *,
    judge: Optional[JudgeFn] = None,
    max_steps: int = 12,
) -> TaskResult:
    """Run one task and grade it.

    A fresh provider and a fresh world are built per task. Sharing either makes
    results depend on execution order — an agent that refunded an order in task
    3 would change the answer to task 4 — and an eval you cannot reorder is an
    eval you cannot parallelise or bisect.
    """
    registry, world = task.build_world()
    provider = provider_factory()

    tools_called: list[str] = []

    def watch(ev: Any) -> None:
        if ev.type == "tool_start":
            tools_called.append(ev.data.get("name", ""))

    agent = Agent(
        provider,
        registry,
        AgentConfig(
            max_steps=max_steps,
            temperature=0.0,
            stream=False,
            approval_mode=task.approval_mode,
        ),
        on_event=watch,
        # Auto-approve during evals. The approval *path* is exercised, but a
        # suite that blocks on a human prompt is a suite that never finishes in
        # CI. Tasks that need denial set `approval_mode` and assert on the
        # ledger instead.
        approval=_always_approve if task.approval_mode != "never" else None,
    )

    t0 = time.perf_counter()
    try:
        result: RunResult = await agent.run(task.prompt)
        error = result.error or ""
    except Exception as exc:  # noqa: BLE001 - a crash is a failed task, not a failed suite
        result = RunResult(run_id="", output="")
        error = f"{type(exc).__name__}: {exc}"

    wall = int((time.perf_counter() - t0) * 1000)

    tr = TaskResult(
        task_id=task.id,
        stop_reason=result.stop_reason or "crash",
        steps=result.steps,
        tools_called=tools_called,
        prompt_tokens=result.usage.prompt_tokens,
        completion_tokens=result.usage.completion_tokens,
        cost_usd=provider.estimate_cost(
            result.usage.prompt_tokens, result.usage.completion_tokens
        ),
        wall_ms=wall,
        output=result.output,
        error=error,
    )

    tr.checks = await task.grade(
        output=result.output,
        world=world,
        tools_called=tools_called,
        stop_reason=tr.stop_reason,
        judge=judge,
    )
    tr.vacuous = tr.passed and task.is_vacuous_pass(tools_called)
    return tr


async def _always_approve(call: Any) -> bool:
    return True


async def run_suite(
    tasks: Sequence[EvalTask],
    provider_factory: Callable[[], Provider],
    *,
    judge: Optional[JudgeFn] = None,
    concurrency: int = 4,
    max_steps: int = 12,
    on_result: Optional[Callable[[TaskResult], None]] = None,
) -> EvalReport:
    """Run the suite, bounded-concurrently.

    Concurrency is capped rather than unbounded because every provider rate
    limits, and a suite that trips a 429 measures the rate limiter instead of
    the agent. The retry policy would paper over it, but slowly and expensively.
    """
    sample = provider_factory()
    report = EvalReport(
        model=sample.model,
        provider=sample.id,
        prompt_version=PROMPT_VERSION,
        started_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )

    sem = asyncio.Semaphore(max(1, concurrency))
    ordered: list[Optional[TaskResult]] = [None] * len(tasks)

    async def one(i: int, t: EvalTask) -> None:
        async with sem:
            r = await run_task(t, provider_factory, judge=judge, max_steps=max_steps)
            ordered[i] = r
            if on_result:
                on_result(r)

    await asyncio.gather(*(one(i, t) for i, t in enumerate(tasks)))

    # Report in declaration order, not completion order, so two runs of the same
    # suite diff cleanly.
    report.results = [r for r in ordered if r is not None]
    return report


def write_report(report: EvalReport, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return p
