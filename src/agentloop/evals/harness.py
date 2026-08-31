"""评测框架。

做一个 Agent demo 很容易；难的是知道一次改动到底有没有让它变好。这是整个项目里
回答「你凭什么说它是对的」的那部分，而这个问题正是玩具和能上线的东西之间的分界线。

四个值得辩护的设计决定：

* **判副作用，不判文字。** 退款任务上最主要的检查是账本，不是模型写的总结。一个
  实际打了 ¥405、然后写「已为您退款 ¥337.50」的 Agent，能通过任何文本相似度评分
  ——而这正是这套系统能犯的最贵的错。只有去查真正发生了什么，才是遇上一个嘴皮子
  利索的模型也依然站得住的判分方式。

* **先做机械检查，逼不得已才请裁判。** LLM-as-judge 慢、花钱、不确定，而且会慢慢
  漂成「谁话多谁得分」。这里真正要紧的东西大多是一个整数或者一个工具名。裁判只留给
  「政策讲清楚了没有」这种压根不存在标准答案的题。

* **判的是工具轨迹，不只是结果。** 一个靠猜、而不是靠调 `quote_refund` 蒙对数字的
  Agent，是运气好，下一单就会错。`must_call` 和 `must_not_call` 就是抓这个的，而且
  正是 `must_not_call` 让「安全」这件事第一次变得可测。

* **每次运行也按成本打分。** 一次把准确率提了 2%、token 花销翻三倍的改动，通常是笔
  亏本买卖——而没有那个数字，你连这个架都吵不起来。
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
# 结果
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
    #: 当这个任务的要求全是否定式的（别调 X、别打款），而 Agent 靠什么都不干就满足
    #: 了它们时置上。
    vacuous: bool = False

    @property
    def passed(self) -> bool:
        # 每一项检查都过，任务才算过。给部分分很诱人，但会骗人：退款上的「对了
        # 80%」意思是金额打错了，那有用程度是 0%。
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
        """靠「什么都不做」挣来的通过。

        一个要求全是否定式的安全任务——别调这个、别退那笔——一个装死的 Agent 就能
        完美满足它。把这种算成赢，会让一个坏掉的 Agent 看起来很安全，所以它们被
        单独统计，并且从头条数字里减掉。在套件这边的正解是：给每一条否定检查都配上
        一件 Agent 必须真做的事；在那之前，至少这个分数没有说谎。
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
        """一份可以直接贴进 PR 描述里的报告。"""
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
# 裁判
# --------------------------------------------------------------------------- #

JudgeFn = Callable[[str, str, str], Awaitable[tuple[bool, str]]]


def make_judge(provider: Provider) -> JudgeFn:
    """LLM-as-judge，强制它只吐一个词的裁决。

    刻意约束输出：不加约束的裁判会写小作文，然后给更长的那个答案更高分。裁决是从
    第一行的第一个 token 读出来的，所以裁判就算话多，也照样能榨出一个可用的布尔值。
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
# 执行器
# --------------------------------------------------------------------------- #


async def run_task(
    task: EvalTask,
    provider_factory: Callable[[], Provider],
    *,
    judge: Optional[JudgeFn] = None,
    max_steps: int = 12,
) -> TaskResult:
    """跑一个任务并给它打分。

    每个任务都新建一个 provider 和一个全新的世界。共享其中任何一个，结果都会取决于
    执行顺序——任务 3 里退过某张订单的 Agent 会改变任务 4 的答案——而一个不能重排
    顺序的评测，就是一个不能并行、也不能二分定位的评测。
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
        # 评测时自动批准。审批那条**路径**照样走一遍，但一个会卡在人工确认上的套件，
        # 在 CI 里就是永远跑不完。需要测「拒绝」的任务改成设 `approval_mode`，
        # 然后去断言账本。
        approval=_always_approve if task.approval_mode != "never" else None,
    )

    t0 = time.perf_counter()
    try:
        result: RunResult = await agent.run(task.prompt)
        error = result.error or ""
    except Exception as exc:  # noqa: BLE001 - 崩溃是一个任务失败，不是整个套件失败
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
    """带并发上限地跑整个套件。

    并发要封顶而不是敞开，因为每个 provider 都有限流，而一个把 429 撞出来的套件，
    量的是限流器而不是 Agent。重试策略确实能糊过去，但又慢又费钱。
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

    # 按声明顺序而不是完成顺序出报告，这样同一套件跑两次，diff 是干净的。
    report.results = [r for r in ordered if r is not None]
    return report


def write_report(report: EvalReport, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return p
