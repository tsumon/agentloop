"""Deterministic provider — no network, no API key.

This exists for three reasons, in order of how much they matter:

1. **The demo runs for anyone who clones the repo.** No key, no signup.
2. **Tests are deterministic.** Agent-loop bugs (double tool calls, dropped
   tool_call_id, guard off-by-one) are control-flow bugs. Asserting on them
   against a live model is flaky and slow; against a script it is neither.
3. **It documents the contract.** Anything the mock can express is something a
   real provider must be able to express.

Two modes:

* `script=[...]` — replay an explicit list of turns. Used by tests.
* default heuristic — inspect the last user message and pick a plausible
  tool call. Used by the zero-config demo.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any, AsyncIterator, Callable, Sequence

from ..types import Delta, LLMResponse, Message, ToolCall, Usage
from .base import ModelInfo, Provider, count_message_tokens

# A scripted turn is either a plain string (final answer) or a list of
# (tool_name, arguments) pairs to request in parallel.
ScriptTurn = str | Sequence[tuple[str, dict[str, Any]]] | Callable[[list[Message]], Any]


#: `12.5% of 3,200` — the phrasing people actually use, which contains no
#: operator the calculator understands until it is rewritten.
_PERCENT_OF = re.compile(
    r"([-+]?\d[\d,]*\.?\d*)\s*(?:%|percent|per\s?cent)\s+(?:of|off)\s+([-+]?\d[\d,]*\.?\d*)",
    re.I,
)

#: A bare expression: two numbers joined by an operator, possibly parenthesised.
#: Requires an operator *between digits* so that "step 3" or "GPT-4" do not
#: register as arithmetic.
_EXPRESSION = re.compile(
    r"[-+(]?\s*\d[\d,\s]*\.?\d*\s*(?:[-+*/^×÷]|\*\*)\s*[-+(]?\s*\d[^a-zA-Z]*"
)


def _as_arithmetic(text: str) -> str | None:
    """Extract something `calculator` can evaluate, or None.

    Returns an expression rather than a bool because the percentage form has to
    be *rewritten*, not just detected: `safe_eval` has no `%`-as-percent
    operator (`%` is modulo there), so passing the user's phrasing through
    verbatim would compute something confidently wrong.
    """
    if m := _PERCENT_OF.search(text):
        pct = m.group(1).replace(",", "")
        base = m.group(2).replace(",", "")
        return f"{pct} / 100 * {base}"

    if m := _EXPRESSION.search(text):
        expr = m.group(0).replace(",", "").strip().rstrip("?？。.、 ")
        # A trailing operator means the regex caught a fragment, not a sum.
        return expr if not expr.endswith(("+", "-", "*", "/", "^", "×", "÷")) else None

    return None


class MockProvider(Provider):
    id = "mock"

    def __init__(
        self,
        model: str = "mock-1",
        *,
        script: Sequence[ScriptTurn] | None = None,
        latency_ms: int = 0,
        fail_times: int = 0,
        fail_with: type[BaseException] | None = None,
    ) -> None:
        super().__init__(model)
        self.script = list(script) if script is not None else None
        self.latency_ms = latency_ms
        self._turn = 0
        self._fail_times = fail_times
        self._fail_with = fail_with
        self._failures = 0

    def info(self) -> ModelInfo:
        return ModelInfo(name=self.model, context_window=32_000)

    # -- main entry ---------------------------------------------------------- #

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        if self.latency_ms:
            await asyncio.sleep(self.latency_ms / 1000)

        # Injected failures let tests exercise the retry policy.
        if self._fail_with and self._failures < self._fail_times:
            self._failures += 1
            raise self._fail_with(f"injected failure {self._failures}")

        msg = self._next_message(messages, tools or [])
        prompt_tokens = count_message_tokens(messages)
        completion_tokens = max(1, len(msg.content) // 4 + 8 * len(msg.tool_calls))
        return LLMResponse(
            message=msg,
            usage=Usage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
            finish_reason="tool_calls" if msg.tool_calls else "stop",
            model=self.model,
            latency_ms=self.latency_ms,
        )

    async def stream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> AsyncIterator[Delta]:
        resp = await self.complete(messages, tools, temperature=temperature, max_tokens=max_tokens)
        # Emit word-by-word so the SSE path in the web UI is genuinely exercised
        # rather than being a single-chunk special case.
        for word in re.findall(r"\S+\s*", resp.message.content):
            await asyncio.sleep(0.012)
            yield Delta(text=word)
        if resp.message.tool_calls:
            yield Delta(tool_call_partial=True)
        yield Delta(done=True)

    async def complete_streaming(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        on_text: Any = None,
    ) -> LLMResponse:
        """Stream text *and* return the assembled response in one model call.

        This exists so the mock matches the real providers' contract. Without
        it the loop takes its fallback path (`stream()` for the UI, then
        `complete()` for the authoritative tool calls) which advances the script
        twice per step — one turn consumed for display, another for the result.
        A test scripting two turns would then exhaust it in a single step.
        """
        resp = await self.complete(
            messages, tools, temperature=temperature, max_tokens=max_tokens
        )
        if on_text is not None:
            for word in re.findall(r"\S+\s*", resp.message.content):
                await asyncio.sleep(0.012)
                await on_text(word)
        return resp

    # -- message selection --------------------------------------------------- #

    def _next_message(self, messages: list[Message], tools: list[dict[str, Any]]) -> Message:
        if self.script is not None:
            if self._turn >= len(self.script):
                return Message.assistant("(script exhausted)")
            turn = self.script[self._turn]
            self._turn += 1
            if callable(turn):
                turn = turn(messages)
            if isinstance(turn, str):
                return Message.assistant(turn)
            return Message.assistant(
                tool_calls=[ToolCall(name=n, arguments=dict(a)) for n, a in turn]
            )
        return self._heuristic(messages, tools)

    # -- zero-config demo behaviour ------------------------------------------ #

    def _heuristic(self, messages: list[Message], tools: list[dict[str, Any]]) -> Message:
        available = {t["name"] for t in tools}
        last_user = next(
            (m.content for m in reversed(messages) if m.role == "user"), ""
        )
        observations = [m for m in messages if m.role == "tool"]

        # Already gathered something? Summarise and stop. Keeps the demo to a
        # tight two-step trace, which is what you want to *look* at.
        if observations:
            body = "\n".join(
                f"- {o.name}: {o.content[:400]}" for o in observations[-4:]
            )
            return Message.assistant(
                "Here is what I found using my tools:\n\n"
                f"{body}\n\n"
                "(Offline mock model: it routes to real tools and shows the real "
                "agent loop, but the prose is templated. Set an API key to get a "
                "real model doing the reasoning.)"
            )

        # First step: pick a tool based on what the question looks like.
        #
        # Order is the whole design here. A real model weighs the question as a
        # whole; a regex cascade commits to whichever pattern it tests first, so
        # the specific patterns have to come before the vague ones. "what is
        # 12.5% of 3,200" contains "what is", and letting the search pattern win
        # that one made the zero-config demo open by searching the web for an
        # arithmetic question — the exact tool-selection failure the project is
        # supposed to be showing off not making.
        if "calculator" in available and (expr := _as_arithmetic(last_user)):
            return Message.assistant(tool_calls=[ToolCall("calculator", {"expression": expr})])

        if "http_get" in available and (url := re.search(r"https?://\S+", last_user)):
            return Message.assistant(tool_calls=[ToolCall("http_get", {"url": url.group(0)})])

        if "web_search" in available and re.search(
            r"搜索|查一下|查查|最新|新闻|search|look up|find out|who is|what is", last_user, re.I
        ):
            return Message.assistant(tool_calls=[ToolCall("web_search", {"query": last_user[:120]})])

        # Writing is checked before reading, because "write a summary to
        # notes.txt" contains a filename and would otherwise be answered by
        # reading that file. It also has to be reachable at all: `write_file` is
        # the only gated tool in the default set, so if the mock can never emit
        # one, the approval flow has nothing to demonstrate offline.
        filename = re.search(r"[\w./-]+\.(?:txt|md|py|json|ya?ml|csv)", last_user)
        wants_write = re.search(
            r"写入|写到|保存|存到|新建文件|write|save|create|append|store|put", last_user, re.I
        )
        if "write_file" in available and wants_write and filename:
            return Message.assistant(
                tool_calls=[
                    ToolCall(
                        "write_file",
                        {
                            "path": filename.group(0),
                            "content": (
                                "Written by the offline mock model.\n"
                                f"Original request: {last_user[:200]}\n"
                            ),
                        },
                    )
                ]
            )

        if "read_file" in available and filename:
            return Message.assistant(
                tool_calls=[ToolCall("read_file", {"path": filename.group(0)})]
            )

        if "list_files" in available and re.search(r"文件|目录|列出|ls|files|directory", last_user, re.I):
            return Message.assistant(tool_calls=[ToolCall("list_files", {"path": "."})])

        if "python" in available and re.search(
            r"计算|算一下|统计|排序|素数|fib|prime|sort|compute|simulate", last_user, re.I
        ):
            return Message.assistant(
                tool_calls=[
                    ToolCall(
                        "python",
                        {"code": "# mock model would write real code here\nprint('hello from sandbox')"},
                    )
                ]
            )

        if "now" in available and re.search(r"时间|日期|今天|几点|date|time|today", last_user, re.I):
            return Message.assistant(tool_calls=[ToolCall("now", {})])

        listing = ", ".join(sorted(available)) or "none"
        return Message.assistant(
            "I'm the offline mock model, so I can't reason about this for real — "
            "but the loop, tools, guards and tracing around me are the actual "
            f"implementation.\n\nTools wired up: {listing}.\n\n"
            "Try `2^10 + 5*3`, or export `OPENAI_API_KEY` / `DEEPSEEK_API_KEY` "
            "and re-run to see a real model drive the same loop."
        )


# --------------------------------------------------------------------------- #
# replay
# --------------------------------------------------------------------------- #


class ReplayProvider(Provider):
    """Replays assistant turns captured in a `.jsonl` trace.

    Lets you re-run a production trace offline after changing the loop and diff
    the behaviour — the cheapest possible regression test for prompt or
    control-flow changes.
    """

    id = "replay"

    def __init__(self, trace_path: str, model: str = "replay") -> None:
        super().__init__(model)
        self.turns: list[Message] = []
        with open(trace_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                ev = json.loads(line)
                if ev.get("type") == "llm_message":
                    self.turns.append(Message.from_dict(ev["data"]["message"]))
        self._i = 0

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        if self._i >= len(self.turns):
            return LLMResponse(message=Message.assistant("(trace exhausted)"), model=self.model)
        msg = self.turns[self._i]
        self._i += 1
        return LLMResponse(
            message=msg,
            usage=Usage(prompt_tokens=count_message_tokens(messages), completion_tokens=1),
            finish_reason="tool_calls" if msg.tool_calls else "stop",
            model=self.model,
        )
