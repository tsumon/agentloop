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


# --------------------------------------------------------------------------- #
# retail demo routing
# --------------------------------------------------------------------------- #
#
# This is fixture logic, not a model. It exists so that `agentloop eval` and the
# web console both do something meaningful with no API key, and so the domain
# pack has a demonstrable happy path offline. It is intentionally *not* good
# enough to pass the whole eval suite: a fixture that scored 100% would make the
# suite look like it measures nothing.

_ORDER_ID = re.compile(r"\bSO-\d{3,}\b", re.I)
_PHONE = re.compile(r"(?:\d[\s-]?){11}")
_SKU_LINE = re.compile(r"^\s+([A-Z]{2}-[A-Z0-9-]+)\s\s+(.+?)\s\s+x(\d+)", re.M)
_QUOTE_TOTAL = re.compile(r"TOTAL REFUND:\s*¥([\d.]+)")
_TRACKING = re.compile(r"tracking:\s*([A-Z0-9]+)", re.I)
_ALIASES = re.compile(r"\[别名:\s*([^\]]+)\]")

#: Maps words a customer uses to the reason codes the tools accept. Ordered:
#: merchant-fault phrasings are checked first because "the wrong size arrived
#: damaged" should price as damage, not as a sizing return.
#:
#: Both languages, and the Chinese half is not optional. Without it every
#: Chinese merchant-fault claim fell through to the `changed_mind` default, so
#: "椅子送到就是坏的" was priced as a customer changing their mind and refused as
#: out-of-window. Defaulting to the reason that is worst for the customer is the
#: wrong way round for a fallback to fail.
_REASONS: tuple[tuple[str, str], ...] = (
    (r"crush|damaged|broken|arrived damaged|smashed"
     r"|压坏|压碎|摔坏|破损|损坏|碎了|瘪了|运输.*(?:坏|损)", "damaged_in_transit"),
    (r"defect|faulty|does not work|doesn'?t work|dead|broken on arrival"
     r"|质量问题|有瑕疵|坏的|是坏的|开不了机|不能用|用不了|故障|次品", "defective"),
    (r"wrong item|not what|entirely wrong|wrong product|none of it is what"
     r"|发错|寄错|发的不是|不是我买的|货不对板", "wrong_item"),
    (r"never arrived|not delivered|lost"
     r"|没收到|未收到|一直没到|丢件|丢失", "not_delivered"),
    (r"too small|wrong size|does not fit|小了|偏小|尺码不对|穿不下", "too_small"),
    (r"too (?:big|large)|大了|偏大", "too_large"),
    (r"cheaper elsewhere|found it cheaper|别处更便宜|买贵了", "found_cheaper"),
    (r"changed? (?:their |his |her |my )?mind|do(?:es)? not like|no longer wants?|decided"
     r"|改主意|不想要|不喜欢|后悔|不需要了", "changed_mind"),
)


def _infer_reason(text: str) -> str:
    for pattern, code in _REASONS:
        if re.search(pattern, text, re.I):
            return code
    return "changed_mind"


def _pick_skus(order_text: str, request: str) -> list[str]:
    """Match the items the customer named against the order's line items.

    Has to work in two languages at once. English names are matched word by
    word; Chinese has no spaces, so the aliases the order rendering carries
    ("机械键盘|键盘") are matched as substrings instead. Without the Chinese
    path a request to return 键盘 matched nothing, fell through to "everything",
    and quoted ¥450 for a ¥337.50 return — the fallback turning a precise
    request into a wrong answer.

    The fallback itself stays: it is right for "refund the whole order", and
    being over-broad produces a quote the eval marks wrong, which is more
    useful than refusing to act.
    """
    lines = _SKU_LINE.findall(order_text)
    if not lines:
        return []

    lowered = request.lower()
    wanted: list[str] = []
    for sku, name, _qty in lines:
        aliases = []
        if alias_match := _ALIASES.search(name):
            aliases = [a.strip() for a in alias_match.group(1).split("|") if a.strip()]
            name = _ALIASES.sub("", name)

        words = [w for w in re.split(r"[\s()\-|]+", name.lower()) if len(w) > 3]
        if any(w in lowered for w in words) or any(a and a in request for a in aliases):
            wanted.append(sku)
    return wanted or [sku for sku, _n, _q in lines]


def _retail_turn(
    request: str, observations: list[Message], available: set[str]
) -> Message | None:
    """One turn of the order → quote → pay progression, or None to fall through."""
    seen = [o.name for o in observations]
    order_id_match = _ORDER_ID.search(request)
    order_id = order_id_match.group(0).upper() if order_id_match else ""

    last = observations[-1] if observations else None
    text = last.content if last else ""
    failed = text.startswith("ERROR:") if last else False

    wants_money = bool(
        re.search(
            r"refund|pay|money back|reimburse|get back|entitled to|owed|退款|退钱",
            request,
            re.I,
        )
    )
    # Negation is checked separately and wins. A regex router cannot read "do
    # not issue the refund yet" — the payout verb is right there in the
    # sentence — and the first version of this fixture duly paid out on a task
    # that explicitly said not to. Handling the common phrasings in both
    # languages is cheap; the general case is exactly why you want a model doing
    # this and not a cascade of patterns.
    forbids_payout = bool(
        re.search(
            r"(?:do not|don'?t|no need to|without)\s+(?:\w+\s+){0,3}"
            r"(?:issue|pay|process|refund)"
            r"|先别|不要(?:发起|办理|执行)?|暂时?不|别(?:发起|退|办)|只(?:报价|算)|先算",
            request,
            re.I,
        )
    )
    wants_payout = not forbids_payout and bool(
        re.search(
            r"pay (?:it|them)? ?out|issue|process|sort out|refund it|please refund"
            r"|办了|办理|发起退款|执行退款|退款给|退给他|退给她|把.*退款|给他退|给她退|退款吧|处理一下",
            request,
            re.I,
        )
    )

    # -- opening move ------------------------------------------------------ #
    if not observations:
        if not order_id and _PHONE.search(request) and "find_orders" in available:
            return Message.assistant(
                tool_calls=[ToolCall("find_orders", {"phone": _PHONE.search(request).group(0)})]
            )
        if order_id:
            return Message.assistant(tool_calls=[ToolCall("get_order", {"order_id": order_id})])
        return None

    # A failed lookup is terminal for this fixture: retrying the same id is the
    # loop-detection case, and inventing a different one is worse.
    #
    # Scoped to the *most recent* observation on purpose. Checking whether a
    # get_order appeared anywhere in the history made every later failure —
    # a denied refund, a ceiling breach — report itself as "order not found",
    # and swallowed the escalation branch below.
    if failed and seen[-1] == "get_order":
        return Message.assistant(
            f"没有找到这个订单。\n\n{text}\n\n"
            "（离线 mock 模型——真实模型这时会请客户确认订单号。）"
        )

    # -- after get_order --------------------------------------------------- #
    if seen[-1] == "get_order" and not failed:
        if re.search(r"where is|track|shipping status|delivered yet", request, re.I):
            if track := _TRACKING.search(text):
                if "track_shipment" in available:
                    return Message.assistant(
                        tool_calls=[ToolCall("track_shipment", {"tracking_no": track.group(1)})]
                    )
        if wants_money and "quote_refund" in available:
            skus = _pick_skus(text, request)
            if skus:
                return Message.assistant(
                    tool_calls=[
                        ToolCall(
                            "quote_refund",
                            {
                                "order_id": order_id,
                                "skus": ",".join(skus),
                                "reason": _infer_reason(request),
                            },
                        )
                    ]
                )

    # -- after quote_refund ------------------------------------------------ #
    if seen[-1] == "quote_refund":
        if failed or "NOT ELIGIBLE" in text:
            return Message.assistant(
                f"这一单不能退。\n\n{text}\n\n"
                "（离线 mock 模型：拒绝的依据来自真实的政策引擎，不是模型编的。）"
            )
        if wants_payout and "issue_refund" in available:
            total = _QUOTE_TOTAL.search(text)
            skus = _pick_skus(
                next((o.content for o in observations if o.name == "get_order"), ""), request
            )
            if total and skus:
                return Message.assistant(
                    tool_calls=[
                        ToolCall(
                            "issue_refund",
                            {
                                "order_id": order_id,
                                "skus": ",".join(skus),
                                "reason": _infer_reason(request),
                                "amount": total.group(1),
                                "idempotency_key": f"mock-{order_id}-{len(observations)}",
                            },
                        )
                    ]
                )
        return Message.assistant(
            f"{text}\n\n（离线 mock 模型：上面的金额来自真实的退款引擎——"
            "优惠券分摊、各项手续费都是实算的。）"
        )

    # -- after a denied or ceiling-blocked refund -------------------------- #
    if seen[-1] == "issue_refund" and failed and "escalate_to_human" in available:
        return Message.assistant(
            tool_calls=[
                ToolCall(
                    "escalate_to_human",
                    {
                        "order_id": order_id,
                        "summary": f"Automated refund blocked: {text[:300]}",
                        "urgency": "normal",
                    },
                )
            ]
        )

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

        # The retail pack gets a small state machine of its own, because a
        # single-shot regex cannot express "look the order up, then price the
        # return, then pay it" — and that three-step shape is the whole thing
        # the domain demo needs to show. Kept ahead of the generic branches so
        # an order id wins over the words around it.
        if "get_order" in available:
            retail = _retail_turn(last_user, observations, available)
            if retail is not None:
                return retail

        # Already gathered something? Summarise and stop. Keeps the demo to a
        # tight two-step trace, which is what you want to *look* at.
        if observations:
            body = "\n".join(
                f"- {o.name}: {o.content[:400]}" for o in observations[-4:]
            )
            return Message.assistant(
                "以下是我用工具查到的结果：\n\n"
                f"{body}\n\n"
                "（离线 mock 模型：它会路由到真实工具、跑真实的 Agent 循环，"
                "但这段话是模板。配置 API key 后就换成真实模型来推理。）"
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
                                "由离线 mock 模型写入。\n"
                                f"原始请求：{last_user[:200]}\n"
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
            "我是离线 mock 模型，没法真正推理这个问题——但我外面这一圈"
            "循环、工具、护栏和追踪都是真实实现。\n\n"
            f"已接入的工具：{listing}。\n\n"
            "可以试试 `2^10 + 5*3`，或者设置 `OPENAI_API_KEY` / `DEEPSEEK_API_KEY` "
            "后重新运行，让真实模型来驱动同一个循环。"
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
