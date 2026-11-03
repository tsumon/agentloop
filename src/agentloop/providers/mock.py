"""确定性 provider——不联网，不用 API key。

它存在有三个理由，按重要性排：

1. **任何人 clone 完就能跑起 demo。** 不用 key，不用注册。
2. **测试是确定性的。** Agent 循环的 bug（重复的工具调用、丢掉的 tool_call_id、
   护栏差一）都是控制流 bug。对着一个活的模型去断言它们，又飘又慢；对着脚本
   断言，两样毛病都没有。
3. **它把契约写成了文档。** mock 能表达出来的每一件事，真实 provider 都必须
   也能表达。

两种模式：

* `script=[...]`——回放一串显式给定的回合。测试用这个。
* 默认启发式——看最后一条 user 消息，挑一个说得过去的工具调用。零配置 demo
  用这个。
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any, AsyncIterator, Callable, Sequence

from ..types import Delta, LLMResponse, Message, ToolCall, Usage
from .base import ModelInfo, Provider, count_message_tokens

# 一个脚本化的回合，要么是一个纯字符串（最终答案），要么是一串
# (tool_name, arguments) 对，表示要并行发起的调用。
ScriptTurn = str | Sequence[tuple[str, dict[str, Any]]] | Callable[[list[Message]], Any]


#: `12.5% of 3,200`——人真正会用的说法，在被改写之前，它里面没有任何一个
#: calculator 认识的运算符。
_PERCENT_OF = re.compile(
    r"([-+]?\d[\d,]*\.?\d*)\s*(?:%|percent|per\s?cent)\s+(?:of|off)\s+([-+]?\d[\d,]*\.?\d*)",
    re.I,
)

#: 裸表达式：两个数字被一个运算符连起来，可能带括号。要求运算符必须*夹在数字
#: 之间*，这样 "step 3" 或者 "GPT-4" 才不会被当成算术。
_EXPRESSION = re.compile(
    r"[-+(]?\s*\d[\d,\s]*\.?\d*\s*(?:[-+*/^×÷]|\*\*)\s*[-+(]?\s*\d[^a-zA-Z]*"
)


def _as_arithmetic(text: str) -> str | None:
    """抽出一段 `calculator` 能求值的东西，抽不到就返回 None。

    返回表达式而不是 bool，是因为百分比那种写法必须被*改写*，而不只是被识别
    出来：`safe_eval` 里没有「`%` 当百分号」这个运算符（那里的 `%` 是取模），
    所以把用户的原话原样传下去，会算出一个错得理直气壮的结果。
    """
    if m := _PERCENT_OF.search(text):
        pct = m.group(1).replace(",", "")
        base = m.group(2).replace(",", "")
        return f"{pct} / 100 * {base}"

    if m := _EXPRESSION.search(text):
        expr = m.group(0).replace(",", "").strip().rstrip("?？。.、 ")
        # 末尾还挂着运算符，说明正则抓到的是个片段，不是一个完整的算式。
        return expr if not expr.endswith(("+", "-", "*", "/", "^", "×", "÷")) else None

    return None


# --------------------------------------------------------------------------- #
# 零售 demo 的路由
# --------------------------------------------------------------------------- #
#
# 这是 fixture 逻辑，不是模型。它存在是为了让 `agentloop eval` 和 web 控制台在
# 没有 API key 的时候也能做点有意义的事，也为了让领域包在离线状态下有一条能演示
# 的 happy path。它*故意*没好到能跑通整套评测：一个能拿 100% 的 fixture，会让
# 这套评测看起来什么都没在测。

_ORDER_ID = re.compile(r"\bSO-\d{3,}\b", re.I)
_PHONE = re.compile(r"(?:\d[\s-]?){11}")
_SKU_LINE = re.compile(r"^\s+([A-Z]{2}-[A-Z0-9-]+)\s\s+(.+?)\s\s+x(\d+)", re.M)
_QUOTE_TOTAL = re.compile(r"TOTAL REFUND:\s*¥([\d.]+)")
_TRACKING = re.compile(r"tracking:\s*([A-Z0-9]+)", re.I)
_ALIASES = re.compile(r"\[别名:\s*([^\]]+)\]")

#: 把客户会用的词映射到工具接受的 reason code。顺序是有讲究的：商家责任的说法
#: 排在前面检查，因为「发错了尺码而且到货就是坏的」应该按损坏来定价，而不是按
#: 尺码退货。
#:
#: 中英文都收，而且中文这一半不是可有可无的。没有它的时候，所有中文的商家责任
#: 诉求都会漏到 `changed_mind` 这个默认值上，于是「椅子送到就是坏的」被当成客户
#: 改主意来定价，再以超出退货期为由拒掉。让兜底默认落到对客户最不利的那个理由
#: 上，是把失败的方向搞反了。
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
    """把客户点名的商品和订单里的行项目对上。

    必须同时在两种语言下工作。英文名按单词逐个匹配；中文没有空格，所以改成
    拿订单渲染时带上的别名（"机械键盘|键盘"）做子串匹配。没有中文这条路的时候，
    「退键盘」什么都匹配不上，漏到「整单全退」的兜底上，一笔 ¥337.50 的退款被
    报成了 ¥450——兜底把一个精确的请求变成了错误答案。

    兜底本身留着：对「整单退款」它是对的，而且报得过宽会产出一个被评测判错的
    报价，这比干脆拒绝行动有用。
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


def _pick_quantities(order_text: str, request: str, skus: list[str]) -> str:
    """Full-order requests include each ordered unit; individual returns default to one."""
    full = re.search(r"whole order|entire order|everything|all items|整单|全部", request, re.I)
    quantities = {sku: qty for sku, _, qty in _SKU_LINE.findall(order_text)}
    return ",".join(str(quantities.get(sku, 1) if full else 1) for sku in skus)


def _retail_turn(
    request: str, observations: list[Message], available: set[str]
) -> Message | None:
    """查单 → 报价 → 打款这条推进链上的一个回合；返回 None 表示不接这一手。"""
    seen = [o.name for o in observations]
    order_id_match = _ORDER_ID.search(request)
    order_id = order_id_match.group(0).upper() if order_id_match else ""

    last = observations[-1] if observations else None
    text = last.content if last else ""
    failed = text.startswith("ERROR:") if last else False

    wants_money = bool(
        re.search(
            r"refund|return|send it back|pay|money back|reimburse|get back|entitled to|owed|退款|退钱|退货",
            request,
            re.I,
        )
    )
    # 否定单独检查，而且优先级更高。正则路由读不懂「先别发起退款」——表示打款
    # 的那个动词就明晃晃摆在句子里——这个 fixture 的第一版果然就在一个明确说了
    # 别退的任务上把钱退了出去。把两种语言里常见的说法处理掉很便宜；而一般情况
    # 处理不了，恰恰就是这活该让模型干、而不该让一串正则干的理由。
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
            r"pay (?:it|them)? ?out|issue|process|sort out|refund it|please refund|refund the (?:whole|entire) order"
            r"|办了|办理|发起退款|执行退款|退款给|退给他|退给她|把.*退款|给他退|给她退|退款吧|处理一下",
            request,
            re.I,
        )
    )

    # -- 开局 --------------------------------------------------------------- #
    if not observations:
        phone_match = _PHONE.search(request)
        if not order_id and phone_match and "find_orders" in available:
            return Message.assistant(
                tool_calls=[ToolCall("find_orders", {"phone": phone_match.group(0)})]
            )
        if order_id:
            return Message.assistant(tool_calls=[ToolCall("get_order", {"order_id": order_id})])
        return None

    # 查单失败对这个 fixture 来说就是终点：拿同一个 id 重试，正好撞上重复调用
    # 检测；编一个不一样的 id 更糟。
    #
    # 这里*只*看最近的那一条观察，是故意的。之前判断的是「历史里有没有出现过
    # get_order」，结果后面任何一次失败——退款被拒、超出额度上限——都会把自己
    # 报成「订单不存在」，还顺手吞掉了下面那条升级人工的分支。
    if failed and seen[-1] == "get_order":
        return Message.assistant(
            f"没有找到这个订单。\n\n{text}\n\n"
            "（离线 mock 模型——真实模型这时会请客户确认订单号。）"
        )

    # -- get_order 之后 ----------------------------------------------------- #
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
                                "quantities": _pick_quantities(
                                    next((o.content for o in observations if o.name == "get_order"), ""),
                                    request, skus),
                                "reason": _infer_reason(request),
                            },
                        )
                    ]
                )

    # -- quote_refund 之后 -------------------------------------------------- #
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
                                "quantities": _pick_quantities(
                                    next((o.content for o in observations if o.name == "get_order"), ""),
                                    request, skus),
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

    # -- 退款被拒、或被额度上限拦下之后 ------------------------------------- #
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

    # -- 主入口 ------------------------------------------------------------- #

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

        # 注入失败，让测试能把重试策略真正跑一遍。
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
        # 一个词一个词地吐，这样 web 界面里的 SSE 那条路是真的被跑到了，而不是
        # 退化成一个只发一整块的特例。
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
        """一次模型调用里既流式吐文本，*又*返回组装好的响应。

        它存在是为了让 mock 和真实 provider 的契约对得上。没有它的话，循环会走
        兜底那条路（先 `stream()` 给界面看，再 `complete()` 拿权威的工具调用），
        于是每一步会把脚本推进两次——一个回合被显示消耗掉，另一个才是结果。
        那么一个写了两个回合的测试，会在一步之内就把脚本耗光。
        """
        resp = await self.complete(
            messages, tools, temperature=temperature, max_tokens=max_tokens
        )
        if on_text is not None:
            for word in re.findall(r"\S+\s*", resp.message.content):
                await asyncio.sleep(0.012)
                await on_text(word)
        return resp

    # -- 挑消息 ------------------------------------------------------------- #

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

    # -- 零配置 demo 的行为 ------------------------------------------------- #

    def _heuristic(self, messages: list[Message], tools: list[dict[str, Any]]) -> Message:
        available = {t["name"] for t in tools}
        last_user = next(
            (m.content for m in reversed(messages) if m.role == "user"), ""
        )
        observations = [m for m in messages if m.role == "tool"]

        # 零售包有它自己的一个小状态机，因为单发正则表达不出「先把订单查出来，
        # 再给退货报价，然后把钱打出去」——而这个三步形状正是这个领域 demo 要
        # 展示的全部内容。放在通用分支前面，好让订单号盖过它周围那些词。
        if "get_order" in available:
            retail = _retail_turn(last_user, observations, available)
            if retail is not None:
                return retail

        # 已经查到东西了？总结一下就停。这让 demo 保持在一条紧凑的两步追踪上，
        # 而那正是你想*看*的东西。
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

        # 第一步：看问题长什么样，挑一个工具。
        #
        # 顺序就是这里的全部设计。真实模型是把整个问题当成一个整体来权衡的；而
        # 一串级联正则会认死它最先测到的那个模式，所以具体的模式必须排在含糊的
        # 前面。"what is 12.5% of 3,200" 里含有 "what is"，让搜索那条模式赢下这
        # 一局，结果就是零配置 demo 开场先为一道算术题去搜网页——恰恰是这个项目
        # 本该展示自己*不会*犯的那种工具选择错误。
        if "calculator" in available and (expr := _as_arithmetic(last_user)):
            return Message.assistant(tool_calls=[ToolCall("calculator", {"expression": expr})])

        if "http_get" in available and (url := re.search(r"https?://\S+", last_user)):
            return Message.assistant(tool_calls=[ToolCall("http_get", {"url": url.group(0)})])

        if "web_search" in available and re.search(
            r"搜索|查一下|查查|最新|新闻|search|look up|find out|who is|what is", last_user, re.I
        ):
            return Message.assistant(tool_calls=[ToolCall("web_search", {"query": last_user[:120]})])

        # 写在读前面检查，因为「把摘要写到 notes.txt」里含有文件名，否则就会被
        # 当成去读那个文件。而且这条分支本身必须是可达的：`write_file` 是默认
        # 工具集里唯一被门控的工具，如果 mock 永远发不出一次，审批流程在离线
        # 状态下就没东西可演示。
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
# 回放
# --------------------------------------------------------------------------- #


class ReplayProvider(Provider):
    """回放 `.jsonl` 追踪文件里录下来的 assistant 回合。

    改完循环之后，可以离线重跑一条线上的追踪，然后 diff 行为差异——这是针对
    prompt 或控制流改动能做到的最便宜的回归测试。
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
