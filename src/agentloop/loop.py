"""The agent loop.

This is the whole point of the project, so it is worth being explicit about what
it does and why it is written this way.

The loop is the classic ReAct shape — think, act, observe, repeat — but the
interesting parts are not the happy path. They are:

* **Every exit is a named `StopReason`.** A loop that can only end by the model
  saying "done" will hang, burn money, or spin forever in production. There are
  five other ways out (steps, tokens, wall clock, repetition, error) and each one
  is reported rather than raised, so the caller always gets a `RunResult`.

* **Loop detection on tool-call signatures.** The most common real failure is a
  model calling the same tool with the same arguments over and over because the
  observation did not tell it what it wanted. Counting identical signatures
  catches this in ~2 extra steps instead of burning the whole step budget. The
  first repeat gets a nudge injected as a system observation; only a persistent
  repeat aborts. Nudging first matters — models often recover.

* **Message history stays provider-valid at all times.** An assistant turn with
  tool calls *must* be followed by exactly one tool result per call. Every error
  path therefore still appends an observation. Skipping it produces a history
  that every provider rejects on the next request, and the failure surfaces one
  step later where it is much harder to read.

* **Context compaction, not truncation.** When history approaches the model's
  window, older turns are summarised and the system prompt plus the most recent
  turns are kept. Dropping messages from the middle breaks tool_call/tool_result
  pairing; dropping from the front loses the task. Summarising avoids both.

* **Events are emitted for everything.** The web UI and the tracer are both just
  event consumers. That is what makes the run observable after the fact, which is
  most of what makes an agent debuggable at all.
"""

from __future__ import annotations

import asyncio
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Awaitable, Callable, Optional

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

# Callback invoked for every event. Sync on purpose: emitting must never be able
# to block the loop or reorder events.
EventSink = Callable[[Event], None]

# Return True to allow a dangerous tool call, False to deny it.
ApprovalFn = Callable[[ToolCall], Awaitable[bool]]


@dataclass
class AgentConfig:
    """Budgets and switches.

    Defaults are chosen to fail fast in a demo but still be usable: 12 steps is
    enough for genuine multi-hop work and small enough that a runaway loop costs
    cents, not dollars.
    """

    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    max_steps: int = 12
    max_tokens_total: int = 120_000
    max_wall_clock_s: float = 300.0
    temperature: float = 0.0
    max_output_tokens: int = 2048

    #: "never" | "dangerous" | "always" — which calls need human approval
    approval_mode: str = "never"

    #: abort after a tool-call signature repeats this many times
    loop_threshold: int = 3
    #: inject a corrective nudge on the first repeat before giving up
    nudge_on_repeat: bool = True

    #: compact history once it exceeds this fraction of the context window
    compact_at: float = 0.7
    #: recent messages always kept verbatim when compacting
    keep_recent: int = 6

    stream: bool = True
    retry: RetryPolicy = field(default_factory=RetryPolicy)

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
    """Runs one conversation to completion (or to a budget).

    Not thread-safe and not reusable across concurrent runs: create one per run.
    State that must survive a run lives in `RunResult`, not on the instance.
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

    # -- events -------------------------------------------------------------- #

    def subscribe(self, sink: EventSink) -> None:
        self._sinks.append(sink)

    def _emit(self, type_: str, step: int, run_id: str, **data: Any) -> Event:
        ev = Event(type=type_, data=data, step=step, run_id=run_id)  # type: ignore[arg-type]
        for sink in self._sinks:
            try:
                sink(ev)
            except Exception:  # noqa: BLE001 - a broken sink must not kill a run
                pass
        return ev

    # -- public API ---------------------------------------------------------- #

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

                # -- budget checks before spending anything ------------------ #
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

                messages = await self._maybe_compact(messages, step, run_id)

                # -- model turn ---------------------------------------------- #
                try:
                    response = await self._call_model(messages, step, run_id)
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

                # -- no tool calls means the model is done ------------------- #
                if not response.message.tool_calls:
                    result.output = response.message.content
                    stop = "final_answer"
                    self._emit("step_end", step, run_id, had_tool_calls=False)
                    break

                # -- repetition guard --------------------------------------- #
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
                        # Nudge *before* executing the duplicate: the model gets a
                        # chance to change course on the next turn without us
                        # paying for the same tool call twice.
                        nudged.add(sig)
                        self._emit("guard", step, run_id, guard="repeat_nudge",
                                   detail=f"{call.name} repeated", signature=sig)

                if aborted:
                    # History still needs an observation per call, even though we
                    # are bailing out — the caller may resume this conversation.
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

                # -- act ----------------------------------------------------- #
                tool_results = await self._run_tools(
                    response.message.tool_calls, step, run_id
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
                # while-else: the budget ran out without a break
                stop = "max_steps"
                self._emit("guard", step, run_id, guard="max_steps",
                           detail=f"reached {self.config.max_steps} steps")

        except asyncio.CancelledError:
            result.error = "cancelled"
            stop = "error"
            self._emit("error", step, run_id, error="cancelled", fatal=True)
            raise
        except Exception as exc:  # noqa: BLE001 - surface, never crash the caller
            result.error = f"unhandled {type(exc).__name__}: {exc}"
            stop = "error"
            self._emit("error", step, run_id, error=result.error, fatal=True)

        # A run that stopped on a guard still owes the user an answer. Using the
        # last assistant text is better than returning empty: partial progress is
        # usually worth something.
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

    # -- model call ---------------------------------------------------------- #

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
                # Provider has no assembling streamer: stream for the UI, then do
                # one non-streaming call for the authoritative tool calls. Only
                # used by providers that cannot do both at once.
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
        # Measure here rather than trusting the provider. The loop is the only
        # layer that sees the whole call including retries and backoff, which is
        # what "how long did this step take" actually means to whoever is
        # reading the trace.
        if not response.latency_ms:
            response.latency_ms = int((time.perf_counter() - t0) * 1000)
        return response

    # -- tools --------------------------------------------------------------- #

    async def _run_tools(
        self, calls: list[ToolCall], step: int, run_id: str
    ) -> list[ToolResult]:
        approved: list[ToolCall] = []
        denied: list[ToolResult] = []

        for call in calls:
            self._emit("tool_start", step, run_id, name=call.name,
                       arguments=call.arguments, call_id=call.id)
            if await self._needs_approval(call):
                # Emitted *before* awaiting the decision. The run is about to park
                # on an event that only a second HTTP request can set, so a client
                # that never sees this shows a spinner and no prompt — which looks
                # exactly like a hang.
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

        # Reassemble in the model's original order — providers match tool results
        # to calls by id, but humans reading a trace match them by position.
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
            except Exception:  # noqa: BLE001 - unknown tool fails in execute()
                return False
        return False

    # -- context management -------------------------------------------------- #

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
        # Never split a tool_call/tool_result pair: walk back until the first kept
        # message is not an orphaned tool result.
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
        except Exception:  # noqa: BLE001 - compaction must not fail a run
            summary = f"[{len(older)} earlier messages omitted]"

        self._emit("guard", step, run_id, guard="compacted",
                   detail=f"{len(older)} messages -> summary",
                   tokens_before=used)

        return [
            *system,
            Message.system(f"Summary of earlier conversation:\n{summary}"),
            *recent,
        ]

    # -- output salvage ------------------------------------------------------ #

    @staticmethod
    def _salvage_output(messages: list[Message], stop: StopReason) -> str:
        for m in reversed(messages):
            if m.role == "assistant" and m.content.strip():
                return f"{m.content}\n\n[run ended early: {stop}]"
        return f"[run ended without an answer: {stop}]"


# --------------------------------------------------------------------------- #
# streaming façade
# --------------------------------------------------------------------------- #


async def run_stream(
    agent: Agent,
    task: str,
    *,
    history: list[Message] | None = None,
    run_id: str | None = None,
) -> AsyncIterator[Event]:
    """Yield events as they happen, then finish.

    The bridge from the loop's push-based sink to the pull-based async iterator
    the SSE endpoint wants. An unbounded queue is fine here: the producer is one
    agent run, and dropping events would corrupt the trace.

    `run_id` is accepted so a caller can mint the id *before* the run starts.
    The HTTP layer needs that: its approval callback is keyed by run id, and it
    has to be wired into the `Agent` at construction time — one step earlier than
    the first event that would otherwise reveal the id.
    """
    queue: asyncio.Queue[Optional[Event]] = asyncio.Queue()
    agent.subscribe(queue.put_nowait)

    async def drive() -> None:
        try:
            await agent.run(task, history=history, run_id=run_id)
        finally:
            queue.put_nowait(None)  # sentinel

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
            # The sentinel is pushed from `drive`'s `finally`, which runs *before*
            # the task is marked done. Cancelling here would turn a real crash
            # into a swallowed CancelledError, so on a clean drain we always await
            # and let the exception propagate to whoever is iterating.
            await task_handle
        else:
            # Consumer abandoned the iterator (client disconnected, `break`), so
            # the run is no longer wanted. Cancel it and stay quiet.
            task_handle.cancel()
            try:
                await task_handle
            except asyncio.CancelledError:
                pass
