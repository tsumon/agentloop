"""提示词式工具调用：给没有原生 function calling 的模型兜底。

**这是自部署场景里最先撞上的墙。** 云厂商的 API 都支持 `tools` 参数，但企业自己
部署的开源模型情况参差得多：有的版本压根不认这个参数直接 400，有的认但吐回来的
`tool_calls` 结构是坏的，有的只在特定 chat template 下才work。等你发现的时候，
往往已经把模型部署上线了、换不动了。

这一层的做法是：**把工具描述写进 prompt，让模型用一段 JSON 回答，再从文本里解析
出来**，然后伪装成一个正常的 `LLMResponse` 返回。对 `loop.py` 而言完全透明——
循环拿到的还是 `Message.tool_calls`，它不知道也不需要知道这次调用走的是哪条路。

这正是「报文格式只活在 providers/ 里面」这条边界的兑现：一个模型能力上的巨大差异，
被吸收在这一层，上面所有代码一行不改。

## 权衡（面试会问）

**代价一：更费 token。** 工具描述每一轮都要重发，而原生 function calling 里
这部分通常能命中 prompt cache。工具多的时候这笔开销不小。

**代价二：更不可靠。** 模型可能把 JSON 写在解释性文字中间、用单引号、加注释、
或者用 ```json 围栏。解析器必须对这些都宽容——所以下面的提取逻辑比看起来的
「json.loads 一下」要长得多。

**代价三：拿不到并行调用。** 原生接口能一轮返回多个 tool_call；提示词方案里让
小模型可靠地产出多个调用很难，所以这里只要求一个。慢，但正确。

**收益：** 换来的是「模型能力不够时系统仍然可用」。对一个数据不许出内网、只能用
内部部署的 7B 模型的团队来说，这是能不能上线的区别。
"""

from __future__ import annotations

import json
import re
from typing import Any, AsyncIterator, Optional

from ..types import Delta, LLMResponse, Message, ToolCall, Usage
from .base import ModelInfo, Provider

# --------------------------------------------------------------------------- #
# prompt
# --------------------------------------------------------------------------- #

#: 指令刻意写得很死板。小模型对「格式自由度」的容忍很低，给一个必须照抄的骨架，
#: 比描述规则有效得多。要求「只输出 JSON、不要别的」这条会被违反，所以解析器
#: 那边仍然按「JSON 埋在文字里」来处理——但写了这条，违反率明显更低。
_TOOL_PROMPT = """\
You have access to these tools:

{tools}

To use a tool, reply with ONLY a JSON object in this exact form, and nothing else:

{{"tool": "<tool name>", "arguments": {{"<name>": <value>}}}}

Rules:
- Use one tool at a time. Wait for the result before deciding what to do next.
- The JSON must be the entire reply. No explanation before or after it.
- If you do not need a tool, reply normally with your answer and no JSON.
- Never invent a tool that is not in the list above."""


def render_tools(schemas: list[dict[str, Any]]) -> str:
    """把工具 schema 渲染成 prompt 里的一段文本。

    用紧凑的自然语言而不是原始 JSON Schema：小模型读 JSON Schema 的嵌套结构容易
    走神，而参数列表写成一行一个反而更稳。
    """
    blocks: list[str] = []
    for s in schemas:
        params = (s.get("parameters") or {}).get("properties") or {}
        required = set((s.get("parameters") or {}).get("required") or [])
        lines = [f"### {s['name']}", s.get("description", "").strip()]
        if params:
            lines.append("Parameters:")
            for name, spec in params.items():
                mark = "required" if name in required else "optional"
                desc = spec.get("description", "")
                typ = spec.get("type", "any")
                enum = spec.get("enum")
                extra = f", one of {enum}" if enum else ""
                lines.append(f"  - {name} ({typ}, {mark}{extra}): {desc}")
        blocks.append("\n".join(x for x in lines if x))
    return "\n\n".join(blocks)


def build_system_suffix(schemas: list[dict[str, Any]]) -> str:
    return _TOOL_PROMPT.format(tools=render_tools(schemas))


# --------------------------------------------------------------------------- #
# 解析
# --------------------------------------------------------------------------- #

#: ```json ... ``` 围栏。模型被训练成爱加围栏，指令说了不要也照加。
_FENCE = re.compile(r"```(?:json|JSON)?\s*(.+?)```", re.S)


def _candidates(text: str) -> list[str]:
    """从一段回复里挑出所有**可能**是 JSON 对象的片段，按可信度排序。

    不是「找到第一个 `{` 就完事」：模型经常写「我需要查一下订单：{...}」，
    也经常在 JSON 后面补一句解释。所以做法是先摘围栏内容，再做一次括号配平扫描
    把每个平衡的 `{...}` 都抠出来。
    """
    out: list[str] = []

    for m in _FENCE.finditer(text):
        out.append(m.group(1).strip())

    depth = 0
    start = -1
    in_str = False
    escape = False
    for i, ch in enumerate(text):
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                out.append(text[start : i + 1])
                start = -1
            elif depth < 0:
                depth = 0

    # 去重但保持顺序：围栏里的通常也会被括号扫描再抓一次。
    seen: set[str] = set()
    uniq = []
    for c in out:
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    return uniq


def _loads_lenient(blob: str) -> Optional[dict[str, Any]]:
    """尽量把一段文本读成 dict，读不出来返回 None。

    宽容的地方都是实际见过的产出：尾逗号、单引号、Python 的 True/False/None。
    **不宽容的地方**：不去猜结构。一个解析出错误参数的工具调用，比一次干脆的
    解析失败危险得多——后者会变成一条观察，模型下一轮就改对了。
    """
    for attempt in (blob, blob.replace(",\n}", "\n}").replace(",}", "}").replace(",]", "]")):
        try:
            v = json.loads(attempt)
            return v if isinstance(v, dict) else None
        except (json.JSONDecodeError, ValueError):
            pass

    # 单引号 / Python 字面量：只在看起来确实是那种风格时才试，别把合法 JSON
    # 里的撇号也换掉。
    if "'" in blob and '"' not in blob:
        try:
            import ast

            v = ast.literal_eval(blob)
            return v if isinstance(v, dict) else None
        except (ValueError, SyntaxError):
            pass
    return None


def parse_tool_call(text: str, known: set[str]) -> Optional[ToolCall]:
    """从模型回复里解析出一次工具调用，没有就返回 None。

    `known` 是白名单。模型幻觉出一个不存在的工具时，这里返回 None 而不是造一个
    `ToolCall`——让它走「这是一段普通回答」的路径，比让循环去执行一个不存在的
    工具再报错要干净。

    同时兼容几种常见的字段命名（`tool`/`name`/`function`，`arguments`/`args`/
    `parameters`），因为不同模型被微调成不同习惯，而这个成本只是几个 or。
    """
    for blob in _candidates(text):
        obj = _loads_lenient(blob)
        if not obj:
            continue

        name = obj.get("tool") or obj.get("name") or obj.get("function")
        if isinstance(name, dict):  # {"function": {"name": ...}} 这种嵌套形态
            name = name.get("name")
        if not isinstance(name, str) or name not in known:
            continue

        args = obj.get("arguments")
        if args is None:
            args = obj.get("args")
        if args is None:
            args = obj.get("parameters")
        if args is None:
            args = {}
        if isinstance(args, str):
            # 有的模型会把参数再 JSON 编码一层。
            args = _loads_lenient(args) or {}
        if not isinstance(args, dict):
            continue

        return ToolCall(name=name, arguments=args)
    return None


def strip_tool_json(text: str) -> str:
    """把已经被当成工具调用消费掉的 JSON 从展示文本里去掉。

    留着它会让界面上出现一段裸 JSON，读起来像是模型答错了。
    """
    cleaned = _FENCE.sub("", text)
    cleaned = re.sub(r"\{[^{}]*\"(?:tool|name|function)\"[^{}]*\}", "", cleaned, flags=re.S)
    return cleaned.strip()


# --------------------------------------------------------------------------- #
# provider 包装
# --------------------------------------------------------------------------- #


class PromptedToolsProvider(Provider):
    """把任意 provider 包一层，用提示词模拟 function calling。

    对外的接口和别的 provider 完全一致，所以 `loop.py` 分不出区别——这正是目的。
    """

    def __init__(self, inner: Provider) -> None:
        super().__init__(inner.model)
        self.inner = inner
        self.id = f"{inner.id}+prompted"

    def info(self) -> ModelInfo:
        base = self.inner.info()
        # 对外仍然声称支持工具——因为经过这一层之后确实支持了。
        return ModelInfo(
            name=base.name,
            context_window=base.context_window,
            supports_tools=True,
            supports_streaming=base.supports_streaming,
            input_price=base.input_price,
            output_price=base.output_price,
        )

    # -- 消息改写 ------------------------------------------------------------ #

    def _rewrite(
        self, messages: list[Message], tools: list[dict[str, Any]] | None
    ) -> list[Message]:
        """把工具说明并进 system prompt，并把 tool 角色的消息降级成 user 消息。

        降级是必须的：一个不支持 tool calling 的端点，多半也不接受
        `role="tool"` 的消息，会直接 400。
        """
        if not tools:
            return messages

        known = {t["name"] for t in tools}
        out: list[Message] = []
        injected = False

        for m in messages:
            if m.role == "system" and not injected:
                out.append(
                    Message.system(f"{m.content}\n\n{build_system_suffix(tools)}")
                )
                injected = True
            elif m.role == "tool":
                # 观察结果用一个显眼的前缀包起来，免得模型把它当成用户说的话。
                out.append(
                    Message.user(f"[tool result: {m.name}]\n{m.content}")
                )
            elif m.role == "assistant" and m.tool_calls:
                # 把历史上的工具调用改写回它「本来应该长的样子」，这样多轮对话里
                # 模型看到的格式和我们要求它输出的格式是一致的。
                calls = "\n".join(
                    json.dumps(
                        {"tool": c.name, "arguments": c.arguments}, ensure_ascii=False
                    )
                    for c in m.tool_calls
                )
                out.append(Message.assistant(f"{m.content}\n{calls}".strip()))
            else:
                out.append(m)

        if not injected:
            out.insert(0, Message.system(build_system_suffix(tools)))
        return out

    def _postprocess(
        self, resp: LLMResponse, tools: list[dict[str, Any]] | None
    ) -> LLMResponse:
        if not tools or resp.message.tool_calls:
            return resp

        known = {t["name"] for t in tools}
        call = parse_tool_call(resp.message.content, known)
        if call is None:
            return resp

        resp.message = Message.assistant(
            strip_tool_json(resp.message.content),
            tool_calls=[call],
        )
        resp.finish_reason = "tool_calls"
        return resp

    # -- Provider 接口 ------------------------------------------------------- #

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        resp = await self.inner.complete(
            self._rewrite(messages, tools),
            None,  # 底层端点不认 tools 参数，所以不传
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return self._postprocess(resp, tools)

    async def stream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> AsyncIterator[Delta]:
        async for d in self.inner.stream(
            self._rewrite(messages, tools),
            None,
            temperature=temperature,
            max_tokens=max_tokens,
        ):
            yield d

    async def complete_streaming(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        on_text: Any = None,
    ) -> LLMResponse:
        """流式 + 组装，但**工具调用的 JSON 不往界面上吐**。

        用户不需要看到那段协议文本在屏幕上一个字一个字地爬。做法是缓冲住，
        直到能确定这一段不是工具调用的开头为止。
        """
        inner_stream = getattr(self.inner, "complete_streaming", None)
        if inner_stream is None:
            return await self.complete(
                messages, tools, temperature=temperature, max_tokens=max_tokens
            )

        buf: list[str] = []
        suppress = False

        async def relay(chunk: str) -> None:
            nonlocal suppress
            if on_text is None:
                return
            buf.append(chunk)
            joined = "".join(buf).lstrip()
            # 一旦看出开头是 JSON 或围栏，就整段闭嘴。
            if not suppress and (joined.startswith("{") or joined.startswith("```")):
                suppress = True
            if not suppress:
                await on_text(chunk)

        resp = await inner_stream(
            self._rewrite(messages, tools),
            None,
            temperature=temperature,
            max_tokens=max_tokens,
            on_text=relay,
        )
        return self._postprocess(resp, tools)

    async def aclose(self) -> None:
        await self.inner.aclose()
