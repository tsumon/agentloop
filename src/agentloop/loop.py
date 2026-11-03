"""Agent 循环。

这是整个项目的核心，所以值得把「做了什么」和「为什么这么写」讲清楚。

循环本身是经典的 ReAct 形状——思考、行动、观察、重复——但有意思的部分不在
happy path 上，而在这几处：

* **每一种退出都是具名的 `StopReason`。** 一个只能靠模型说「我做完了」来结束的
  循环，上线后一定会挂死、烧钱，或者永远转下去。另外还有五种出口（步数、token、
  墙钟、重复调用、错误），每一种都是**返回**而不是**抛出**，调用方永远拿得到一个
  `RunResult`。

* **基于调用签名的重复检测。** 线上最常见的失败是模型拿同样的参数反复调同一个
  工具，因为观察结果没告诉它想要的东西。对相同签名计数能在大约 2 步内抓到，
  而不是烧完整个步数预算。第一次重复只注入一条纠正提示作为系统观察，只有持续
  重复才中止。**先提示很重要**——模型往往能自己恢复。

* **消息历史任何时刻都对 provider 合法。** 一个带 tool_calls 的 assistant 轮次
  *必须*后接每个调用恰好一条 tool result。所以所有错误路径也都要追加观察。
  少追加一次，产出的历史会被所有 provider 在**下一次**请求时拒绝，故障点比真正
  的原因晚一步暴露，排查起来难得多。

* **上下文压缩，不是截断。** 历史接近模型窗口时，把较早的轮次摘要掉，保留
  system prompt 和最近几轮。从中间删消息会破坏 tool_call/tool_result 的配对；
  从头删会丢掉任务本身。摘要两个问题都避开了。

* **所有事情都发事件。** Web 界面和 tracer 都只是事件的消费者。这是「运行结束
  之后仍然能复盘」的前提，而可复盘基本上就是 Agent 可调试性的全部。
"""

from __future__ import annotations

import asyncio
import math
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, AsyncGenerator, Awaitable, Callable, Optional

from .errors import ProviderError, ProviderNotConfigured
from .prompts import DEFAULT_SYSTEM_PROMPT, LOOP_NUDGE, compaction_prompt
from .providers.base import Provider, count_message_tokens
from .retry import RetryPolicy, with_retry
from .tools.registry import ToolRegistry
from .types import (
    Event,
    LLMResponse,
    Message,
    RunResult,
    StopReason,
    ToolCall,
    ToolResult,
    Usage,
    new_id,
    now_ms,
)

# 每个事件都会回调它。**故意是同步的**：发事件绝不能阻塞循环，也绝不能让事件乱序。
EventSink = Callable[[Event], None]

# 返回 True 放行一次危险调用，False 拒绝。
ApprovalFn = Callable[[ToolCall], Awaitable[bool]]


@dataclass
class AgentConfig:
    """预算和开关。

    默认值的取法是「演示时快速失败，但仍然够用」：12 步足够完成真正的多跳任务，
    又小到即使循环失控也只花掉几分钱而不是几十块。
    """

    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    max_steps: int = 12
    max_tokens_total: int = 120_000
    max_wall_clock_s: float = 300.0
    temperature: float = 0.0
    max_output_tokens: int = 2048

    #: "never" | "dangerous" | "always" —— 哪些调用需要人工审批
    approval_mode: str = "never"

    #: 同一个调用签名重复到这个次数就中止
    loop_threshold: int = 3
    #: 放弃之前，先在第一次重复时注入一条纠正提示
    nudge_on_repeat: bool = True

    #: 历史超过上下文窗口的这个比例就压缩
    compact_at: float = 0.7
    #: 压缩时始终原样保留的最近消息条数
    keep_recent: int = 6

    stream: bool = True
    retry: RetryPolicy = field(default_factory=RetryPolicy)

    def __post_init__(self) -> None:
        if self.approval_mode not in {"never", "dangerous", "always"}:
            raise ValueError("approval_mode must be never, dangerous, or always")
        if not math.isfinite(self.max_wall_clock_s) or self.max_wall_clock_s <= 0:
            raise ValueError("max_wall_clock_s must be finite and positive")
        if self.max_steps < 1 or self.max_tokens_total < 1:
            raise ValueError("step and token budgets must be positive")

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_steps": self.max_steps,
            "max_tokens_total": self.max_tokens_total,
            "max_wall_clock_s": self.max_wall_clock_s,
            "temperature": self.temperature,
            "approval_mode": self.approval_mode,
            "loop_threshold": self.loop_threshold,
            "compact_at": self.compact_at,
            "stream": self.stream,
        }


class Agent:
    """把一次对话跑到结束（或者跑到预算用尽）。

    非线程安全，也不可在并发运行之间复用：一次运行建一个。需要跨越运行存活的
    状态都放在 `RunResult` 里，不放在实例上。
    """

    def __init__(
        self,
        provider: Provider,
        tools: ToolRegistry | None = None,
        config: AgentConfig | None = None,
        *,
        on_event: EventSink | None = None,
        approval: ApprovalFn | None = None,
    ) -> None:
        self.provider = provider
        self.tools = tools or ToolRegistry()
        self.config = config or AgentConfig()
        self._sinks: list[EventSink] = [on_event] if on_event else []
        self.approval = approval

    # -- 事件 --------------------------------------------------------------- #

    def subscribe(self, sink: EventSink) -> None:
        self._sinks.append(sink)

    def _emit(self, type_: str, step: int, run_id: str, **data: Any) -> Event:
        ev = Event(type=type_, data=data, step=step, run_id=run_id)  # type: ignore[arg-type]
        for sink in self._sinks:
            try:
                sink(ev)
            except Exception:  # noqa: BLE001 - 一个坏掉的 sink 不能带走整次运行
                pass
        return ev

    # -- 公开接口 ----------------------------------------------------------- #

    async def run(
        self,
        task: str,
        *,
        history: list[Message] | None = None,
        run_id: str | None = None,
    ) -> RunResult:
        run_id = run_id or new_id("run")
        started = time.perf_counter()
        deadline = started + self.config.max_wall_clock_s

        messages: list[Message] = list(history) if history else []
        if not any(m.role == "system" for m in messages):
            messages.insert(0, Message.system(self.config.system_prompt))
        messages.append(Message.user(task))

        result = RunResult(run_id=run_id, output="")
        signatures: Counter[str] = Counter()
        nudged: set[str] = set()

        self._emit(
            "run_start",
            0,
            run_id,
            task=task,
            model=self.provider.model,
            provider=self.provider.id,
            tools=self.tools.names(),
            config=self.config.to_dict(),
        )

        step = 0
        stop: StopReason = "max_steps"

        try:
            while step < self.config.max_steps:
                step += 1
                self._emit("step_start", step, run_id)

                # -- 花钱之前先查预算 --------------------------------------- #
                if time.perf_counter() > deadline:
                    stop = "timeout"
                    self._emit("guard", step, run_id, guard="timeout",
                               detail=f"exceeded {self.config.max_wall_clock_s}s")
                    break

                if result.usage.total_tokens > self.config.max_tokens_total:
                    stop = "token_budget"
                    self._emit("guard", step, run_id, guard="token_budget",
                               detail=f"used {result.usage.total_tokens}")
                    break

                messages = await asyncio.wait_for(
                    self._maybe_compact(messages, step, run_id),
                    timeout=max(0, deadline - time.perf_counter()),
                )

                # -- 模型这一轮 --------------------------------------------- #
                try:
                    response = await asyncio.wait_for(
                        self._call_model(messages, step, run_id),
                        timeout=max(0, deadline - time.perf_counter()),
                    )
                except ProviderError as exc:
                    result.error = f"{type(exc).__name__}: {exc}"
                    self._emit("error", step, run_id, error=result.error, fatal=True)
                    stop = "error"
                    break

                result.usage = result.usage + response.usage
                messages.append(response.message)

                self._emit(
                    "llm_message",
                    step,
                    run_id,
                    message=response.message.to_dict(),
                    usage=response.usage.to_dict(),
                    finish_reason=response.finish_reason,
                    latency_ms=response.latency_ms,
                    cost_usd=round(
                        self.provider.estimate_cost(
                            response.usage.prompt_tokens, response.usage.completion_tokens
                        ),
                        6,
                    ),
                )

                # -- 没有工具调用就说明模型讲完了 --------------------------- #
                if not response.message.tool_calls:
                    result.output = response.message.content
                    stop = "final_answer"
                    self._emit("step_end", step, run_id, had_tool_calls=False)
                    break

                call_ids = [call.id for call in response.message.tool_calls]
                if any(not cid for cid in call_ids) or len(set(call_ids)) != len(call_ids):
                    raise ValueError("provider returned empty or duplicate tool call IDs")

                # -- 重复调用护栏 ------------------------------------------- #
                aborted = False
                for call in response.message.tool_calls:
                    sig = call.signature()
                    signatures[sig] += 1
                    count = signatures[sig]

                    if count >= self.config.loop_threshold:
                        stop = "loop_detected"
                        self._emit("guard", step, run_id, guard="loop_detected",
                                   detail=f"{call.name} repeated {count}x", signature=sig)
                        aborted = True
                        break

                    if count == 2 and self.config.nudge_on_repeat and sig not in nudged:
                        # 在执行这次重复调用**之前**就提示：让模型下一轮有机会换路子，
                        # 而我们不用为同一次工具调用付两遍钱。
                        nudged.add(sig)
                        self._emit("guard", step, run_id, guard="repeat_nudge",
                                   detail=f"{call.name} repeated", signature=sig)

                if aborted:
                    # 就算要中止，历史里每个调用仍然欠一条观察——调用方可能会
                    # 接着这段对话继续跑。
                    for call in response.message.tool_calls:
                        messages.append(
                            ToolResult(
                                call_id=call.id,
                                name=call.name,
                                ok=False,
                                content="",
                                error="aborted: repeated identical call detected",
                            ).as_message()
                        )
                    break

                # -- 行动 --------------------------------------------------- #
                tool_results = await asyncio.wait_for(
                    self._run_tools(response.message.tool_calls, step, run_id),
                    timeout=max(0, deadline - time.perf_counter()),
                )
                result.tool_results.extend(tool_results)
                for tr in tool_results:
                    messages.append(tr.as_message())

                if nudged and self.config.nudge_on_repeat:
                    repeated = [s for s in nudged if signatures[s] == 2]
                    if repeated:
                        messages.append(Message.system(LOOP_NUDGE))
                        nudged = {s for s in nudged if signatures[s] != 2}

                self._emit(
                    "step_end",
                    step,
                    run_id,
                    had_tool_calls=True,
                    tools_used=[tr.name for tr in tool_results],
                    all_ok=all(tr.ok for tr in tool_results),
                )
            else:
                # while-else：一次 break 都没走，说明是步数预算耗尽
                stop = "max_steps"
                self._emit("guard", step, run_id, guard="max_steps",
                           detail=f"reached {self.config.max_steps} steps")

        except asyncio.TimeoutError:
            stop = "timeout"
            self._emit("guard", step, run_id, guard="timeout",
                       detail=f"exceeded {self.config.max_wall_clock_s}s; side effects may be uncertain")
        except asyncio.CancelledError:
            result.error = "cancelled"
            stop = "error"
            self._emit("error", step, run_id, error="cancelled", fatal=True)
            raise
        except Exception as exc:  # noqa: BLE001 - 呈现出来，但绝不让调用方崩掉
            result.error = f"unhandled {type(exc).__name__}: {exc}"
            stop = "error"
            self._emit("error", step, run_id, error=result.error, fatal=True)

        # Preserve the provider protocol after a timeout during tool execution.
        if messages and messages[-1].role == "assistant" and messages[-1].tool_calls:
            for call in messages[-1].tool_calls:
                messages.append(ToolResult(call_id=call.id, name=call.name, ok=False,
                    content="", error="execution interrupted; side effects may be uncertain").as_message())

        # 因为护栏而停下的运行，仍然欠用户一个答复。拿最后一条 assistant 文本
        # 比返回空字符串好：做到一半的进展通常也有价值。
        if not result.output and stop != "final_answer":
            result.output = self._salvage_output(messages, stop)

        result.messages = messages
        result.steps = step
        result.stop_reason = stop
        result.elapsed_ms = int((time.perf_counter() - started) * 1000)

        self._emit(
            "run_end",
            step,
            run_id,
            output=result.output,
            stop_reason=stop,
            steps=step,
            usage=result.usage.to_dict(),
            elapsed_ms=result.elapsed_ms,
            cost_usd=round(
                self.provider.estimate_cost(
                    result.usage.prompt_tokens, result.usage.completion_tokens
                ),
                6,
            ),
            error=result.error,
        )
        return result

    # -- 调用模型 ----------------------------------------------------------- #

    async def _call_model(
        self, messages: list[Message], step: int, run_id: str
    ) -> LLMResponse:
        schemas = self.tools.schemas() or None
        self._emit("llm_start", step, run_id, model=self.provider.model,
                   messages=len(messages), tools=len(schemas or []))

        def on_retry(attempt: int, delay: float, exc: BaseException) -> None:
            self._emit("guard", step, run_id, guard="retry", attempt=attempt,
                       delay_s=round(delay, 2), detail=f"{type(exc).__name__}: {exc}")

        async def once() -> LLMResponse:
            streaming = getattr(self.provider, "complete_streaming", None)
            if self.config.stream and streaming is not None:
                async def on_text(chunk: str) -> None:
                    self._emit("llm_delta", step, run_id, text=chunk)

                return await streaming(
                    messages,
                    schemas,
                    temperature=self.config.temperature,
                    max_tokens=self.config.max_output_tokens,
                    on_text=on_text,
                )

            if self.config.stream:
                # provider 不支持「边流边组装」：先流式给 UI 看，再做一次非流式
                # 调用拿权威的工具调用。**这条路一次模型回合要付两次钱**，所以只有
                # 确实做不到二合一的 provider 才会走到这里。
                buf: list[str] = []
                async for delta in self.provider.stream(
                    messages,
                    schemas,
                    temperature=self.config.temperature,
                    max_tokens=self.config.max_output_tokens,
                ):
                    if delta.text:
                        buf.append(delta.text)
                        self._emit("llm_delta", step, run_id, text=delta.text)
                    if delta.done:
                        break

            return await self.provider.complete(
                messages,
                schemas,
                temperature=self.config.temperature,
                max_tokens=self.config.max_output_tokens,
            )

        t0 = time.perf_counter()
        response = await with_retry(once, self.config.retry, on_retry=on_retry)
        # 在这里量，而不是信 provider 报的值。循环是唯一能看到整次调用（含重试和
        # 退避等待）的那一层，而这才是读追踪的人心里「这一步花了多久」的意思。
        if not response.latency_ms:
            response.latency_ms = int((time.perf_counter() - t0) * 1000)
        return response

    # -- 工具 --------------------------------------------------------------- #

    async def _run_tools(
        self, calls: list[ToolCall], step: int, run_id: str
    ) -> list[ToolResult]:
        approved: list[ToolCall] = []
        denied: list[ToolResult] = []

        for call in calls:
            self._emit("tool_start", step, run_id, name=call.name,
                       arguments=call.arguments, call_id=call.id)
            if await self._needs_approval(call):
                # 在 await 决定**之前**发。接下来这次运行会 park 在一个只有第二个
                # HTTP 请求才能 set 的 event 上，客户端如果收不到这条事件，就只会
                # 看到一个转圈、没有确认框——和挂死一模一样。
                self._emit("guard", step, run_id, guard="approval_required",
                           detail=f"{call.name} needs approval", call_id=call.id,
                           name=call.name, arguments=call.arguments)
                ok = await self.approval(call) if self.approval else False
                if not ok:
                    self._emit("guard", step, run_id, guard="denied",
                               detail=f"{call.name} not approved", call_id=call.id)
                    denied.append(
                        ToolResult(
                            call_id=call.id,
                            name=call.name,
                            ok=False,
                            content="",
                            error="denied by approval policy; try a different approach",
                            arguments=call.arguments,
                        )
                    )
                    continue
            approved.append(call)

        executed = await self.tools.execute_many(approved)

        # 按模型给出的原始顺序重排——provider 靠 id 匹配结果，但人读追踪是靠位置
        # 匹配的。
        by_id = {tr.call_id: tr for tr in executed + denied}
        ordered = [by_id[c.id] for c in calls if c.id in by_id]

        for tr in ordered:
            self._emit("tool_end", step, run_id, **tr.to_dict())
        return ordered

    async def _needs_approval(self, call: ToolCall) -> bool:
        mode = self.config.approval_mode
        if mode == "always":
            return True
        if mode == "dangerous":
            try:
                return self.tools.get(call.name).dangerous
            except Exception:  # noqa: BLE001 - 未知工具会在 execute() 里正常失败
                return False
        return False

    # -- 上下文管理 --------------------------------------------------------- #

    async def _maybe_compact(
        self, messages: list[Message], step: int, run_id: str
    ) -> list[Message]:
        window = self.provider.info().context_window
        limit = int(window * self.config.compact_at)
        used = count_message_tokens(messages)
        if used < limit:
            return messages

        system = [m for m in messages if m.role == "system"][:1]
        body = [m for m in messages if m.role != "system"]

        keep = self.config.keep_recent
        # 绝不能把 tool_call/tool_result 拆开：往前多留几条，直到保留区的第一条
        # 不是一条孤儿 tool result 为止。
        while keep < len(body) and body[-keep].role == "tool":
            keep += 1

        recent = body[-keep:] if keep < len(body) else body
        older = body[: len(body) - len(recent)]
        if not older:
            return messages

        transcript = "\n".join(
            f"{m.role}: {m.content[:500]}"
            + (f" [calls: {', '.join(tc.name for tc in m.tool_calls)}]" if m.tool_calls else "")
            for m in older
        )

        try:
            summary_resp = await self.provider.complete(
                [
                    Message.system(compaction_prompt()),
                    Message.user(transcript[:20_000]),
                ],
                None,
                temperature=0.0,
                max_tokens=600,
            )
            summary = summary_resp.message.content.strip()
        except Exception:  # noqa: BLE001 - 压缩失败不能让整次运行失败
            summary = f"[{len(older)} earlier messages omitted]"

        self._emit("guard", step, run_id, guard="compacted",
                   detail=f"{len(older)} messages -> summary",
                   tokens_before=used)

        return [
            *system,
            Message.system(f"Summary of earlier conversation:\n{summary}"),
            *recent,
        ]

    # -- 抢救输出 ----------------------------------------------------------- #

    @staticmethod
    def _salvage_output(messages: list[Message], stop: StopReason) -> str:
        for m in reversed(messages):
            if m.role == "assistant" and m.content.strip():
                return f"{m.content}\n\n[run ended early: {stop}]"
        return f"[run ended without an answer: {stop}]"


# --------------------------------------------------------------------------- #
# 流式外观
# --------------------------------------------------------------------------- #


async def run_stream(
    agent: Agent,
    task: str,
    *,
    history: list[Message] | None = None,
    run_id: str | None = None,
) -> AsyncGenerator[Event, None]:
    """边发生边吐事件，然后结束。

    这是从循环的「推」式 sink 到 SSE 端点想要的「拉」式异步迭代器之间的桥。
    这里用无界队列是合适的：生产者只有一次 agent 运行，而丢事件会让追踪失真。

    接受 `run_id` 是为了让调用方能在运行开始**之前**就把 id 定下来。HTTP 层需要
    这个：它的审批回调是按 run id 索引的，必须在构造 `Agent` 的时候就接进去——
    比第一条能透露 id 的事件还早一步。
    """
    queue: asyncio.Queue[Optional[Event]] = asyncio.Queue()
    agent.subscribe(queue.put_nowait)

    async def drive() -> None:
        try:
            await agent.run(task, history=history, run_id=run_id)
        finally:
            queue.put_nowait(None)  # 哨兵

    task_handle = asyncio.create_task(drive())
    drained = False
    try:
        while True:
            ev = await queue.get()
            if ev is None:
                drained = True
                break
            yield ev
    finally:
        if drained:
            # 哨兵是在 `drive` 的 finally 里推的，那时候 task 还没被标记为 done。
            # 在这里 cancel 会把一次真实的崩溃变成被吞掉的 CancelledError，
            # 所以正常排空的情况下一律 await，让异常传给正在迭代的人。
            await task_handle
        else:
            # 消费者放弃了迭代器（客户端断开、或者 break），这次运行已经没人要了。
            # 取消掉，并且保持安静。
            task_handle.cancel()
            try:
                await task_handle
            except asyncio.CancelledError:
                pass
