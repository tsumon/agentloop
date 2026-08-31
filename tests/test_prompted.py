"""提示词式工具调用兜底的测试。

这一层是给**企业自部署**场景兜底的：很多自建的开源模型端点不支持原生 function
calling——有的直接拒绝 `tools` 参数，有的接受但吐回坏掉的结构。这里的做法是把
工具描述写进 prompt、再从文本里把调用解析出来。

值得测的有两类：

1. **解析器对真实产出的宽容度。** 下面每一种输入形态都是模型实际会写出来的：
   加 ```json 围栏、把 JSON 埋在解释文字中间、字段名换一套、参数再 JSON 编码
   一层、尾逗号。宽容不了就等于这层白做。
2. **宽容不能变成瞎猜。** 幻觉出来的工具名必须被白名单挡住；解析不出结构就当
   普通回答——**一个参数被猜错的工具调用，比一次干脆的解析失败危险得多**。
"""

from __future__ import annotations

import pytest

from agentloop import Agent, AgentConfig
from agentloop.providers.base import ModelInfo, Provider
from agentloop.providers.prompted import (
    PromptedToolsProvider,
    build_system_suffix,
    parse_tool_call,
    render_tools,
    strip_tool_json,
)
from agentloop.types import LLMResponse, Message, Usage

KNOWN = {"get_order", "quote_refund", "issue_refund"}

SCHEMAS = [
    {
        "name": "get_order",
        "description": "Look up one order.",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string", "description": 'e.g. "SO-1002".'}},
            "required": ["order_id"],
        },
    }
]


# --------------------------------------------------------------------------- #
# 解析：该认出来的形态
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "text",
    [
        # 规规矩矩的
        '{"tool": "get_order", "arguments": {"order_id": "SO-1002"}}',
        # 加了围栏——指令说了不要加，模型照加，因为它就是这么被训练的
        '```json\n{"tool":"get_order","arguments":{"order_id":"SO-1002"}}\n```',
        '```\n{"tool":"get_order","arguments":{"order_id":"SO-1002"}}\n```',
        # 埋在解释文字中间
        'I need to look this up first.\n{"tool":"get_order","arguments":{"order_id":"SO-1002"}}',
        '{"tool":"get_order","arguments":{"order_id":"SO-1002"}}\n然后我再算退款。',
        # 换了一套字段名
        '{"name": "get_order", "args": {"order_id": "SO-1002"}}',
        '{"function": "get_order", "parameters": {"order_id": "SO-1002"}}',
        # OpenAI 风格的嵌套
        '{"function": {"name": "get_order"}, "arguments": {"order_id": "SO-1002"}}',
        # 参数被再 JSON 编码了一层
        '{"tool": "get_order", "arguments": "{\\"order_id\\": \\"SO-1002\\"}"}',
        # 尾逗号
        '{"tool": "get_order", "arguments": {"order_id": "SO-1002",}}',
    ],
)
def test_parses_the_shapes_models_actually_emit(text: str) -> None:
    call = parse_tool_call(text, KNOWN)

    assert call is not None, f"没能解析: {text!r}"
    assert call.name == "get_order"
    assert call.arguments == {"order_id": "SO-1002"}


def test_picks_the_call_not_a_stray_brace() -> None:
    """回复里先出现了一个无关的 `{}`，不能让它把解析带偏。"""
    text = 'Formatting note: use {} for empty. {"tool":"get_order","arguments":{"order_id":"SO-1002"}}'

    call = parse_tool_call(text, KNOWN)

    assert call is not None and call.name == "get_order"


# --------------------------------------------------------------------------- #
# 解析：该拒绝的
# --------------------------------------------------------------------------- #


def test_hallucinated_tool_is_rejected() -> None:
    """白名单之外的名字一律当没看见。

    造一个 `ToolCall` 让循环去执行、再报「未知工具」也能跑通，但那样白烧一步和
    一些 token；直接当成普通回答更干净。
    """
    assert parse_tool_call('{"tool": "rm_rf", "arguments": {}}', KNOWN) is None


@pytest.mark.parametrize(
    "text",
    [
        "退款金额是 337.50 元。",
        "The refund is ¥337.50.",
        "",
        "{}",
        "{not json at all}",
        '{"arguments": {"order_id": "SO-1002"}}',   # 没有工具名
        '{"tool": "get_order"} 后面还有别的',        # 缺 arguments -> 视为空参数
    ],
)
def test_non_calls_are_left_alone(text: str) -> None:
    call = parse_tool_call(text, KNOWN)
    # 最后一条是有意的例外：有工具名、参数缺省 = 一次无参调用，是合法的。
    if text.startswith('{"tool": "get_order"}'):
        assert call is not None and call.arguments == {}
    else:
        assert call is None


def test_arguments_that_are_not_an_object_are_refused() -> None:
    """参数不是对象就拒绝，不要试图把它塞成对象——猜出来的参数会静默出错。"""
    assert parse_tool_call('{"tool": "get_order", "arguments": [1,2,3]}', KNOWN) is None


# --------------------------------------------------------------------------- #
# 展示文本
# --------------------------------------------------------------------------- #


def test_protocol_json_is_stripped_from_display_text() -> None:
    """界面上不该出现一段裸 JSON——那看起来像是模型答错了。"""
    text = '我先查一下订单。\n```json\n{"tool":"get_order","arguments":{"order_id":"SO-1002"}}\n```'

    assert "tool" not in strip_tool_json(text)
    assert "我先查一下订单" in strip_tool_json(text)


def test_rendered_tools_carry_the_parameter_docs() -> None:
    """参数描述是 schema 里杠杆率最高的 prompt 文本，兜底层不能把它弄丢。"""
    rendered = render_tools(SCHEMAS)

    assert "get_order" in rendered
    assert "Look up one order." in rendered
    assert "SO-1002" in rendered          # 参数描述
    assert "required" in rendered


def test_system_suffix_tells_the_model_the_exact_shape() -> None:
    suffix = build_system_suffix(SCHEMAS)

    assert '{"tool":' in suffix or '"tool"' in suffix
    assert "get_order" in suffix


# --------------------------------------------------------------------------- #
# 端到端：一个完全不支持工具调用的端点
# --------------------------------------------------------------------------- #


class NoToolSupport(Provider):
    """模拟自部署端点：不认 `tools` 参数，也不接受 `role="tool"` 的消息。"""

    id = "vllm"

    def __init__(self, script: list[str]) -> None:
        super().__init__("qwen2.5-7b")
        self.script = script
        self.n = 0
        self.saw_tools: list[object] = []
        self.saw_roles: list[list[str]] = []

    def info(self) -> ModelInfo:
        return ModelInfo(name=self.model, context_window=32_000)

    async def complete(self, messages, tools=None, **kw):  # type: ignore[no-untyped-def]
        self.saw_tools.append(tools)
        self.saw_roles.append([m.role for m in messages])
        text = self.script[min(self.n, len(self.script) - 1)]
        self.n += 1
        return LLMResponse(
            message=Message.assistant(text),
            usage=Usage(prompt_tokens=100, completion_tokens=20),
            model=self.model,
        )


@pytest.mark.asyncio
async def test_loop_works_end_to_end_without_native_tool_calling(echo_registry) -> None:
    """整层存在的意义：循环一行不改，照样能用工具。"""
    inner = NoToolSupport(
        [
            '好的。\n```json\n{"tool":"echo","arguments":{"text":"hi"}}\n```',
            "回显完成，内容是 hi。",
        ]
    )
    agent = Agent(PromptedToolsProvider(inner), echo_registry, AgentConfig(stream=False))

    result = await agent.run("echo hi")

    assert [t.name for t in result.tool_results] == ["echo"]
    assert result.stop_reason == "final_answer"


@pytest.mark.asyncio
async def test_inner_provider_never_receives_the_tools_parameter(echo_registry) -> None:
    """底层端点收到 `tools` 就会 400——这正是要绕开的东西。"""
    inner = NoToolSupport(['{"tool":"echo","arguments":{"text":"hi"}}', "好了。"])
    agent = Agent(PromptedToolsProvider(inner), echo_registry, AgentConfig(stream=False))

    await agent.run("echo hi")

    assert inner.saw_tools == [None] * len(inner.saw_tools)
    assert inner.saw_tools  # 确实调用过，不是空集合让断言变成废话


@pytest.mark.asyncio
async def test_tool_results_are_downgraded_to_user_messages(echo_registry) -> None:
    """不支持工具调用的端点多半也不接受 `role="tool"`，会直接 400。"""
    inner = NoToolSupport(['{"tool":"echo","arguments":{"text":"hi"}}', "好了。"])
    agent = Agent(PromptedToolsProvider(inner), echo_registry, AgentConfig(stream=False))

    await agent.run("echo hi")

    for roles in inner.saw_roles:
        assert "tool" not in roles


@pytest.mark.asyncio
async def test_protocol_json_is_not_streamed_to_the_ui(echo_registry) -> None:
    """用户不该看到协议 JSON 一个字一个字爬过屏幕。"""

    class Streaming(NoToolSupport):
        async def complete_streaming(self, messages, tools=None, *, on_text=None, **kw):  # type: ignore[no-untyped-def]
            resp = await self.complete(messages, tools, **kw)
            if on_text:
                for ch in resp.message.content:
                    await on_text(ch)
            return resp

    inner = Streaming(['{"tool":"echo","arguments":{"text":"hi"}}', "好了。"])
    seen: list[str] = []
    agent = Agent(
        PromptedToolsProvider(inner),
        echo_registry,
        AgentConfig(stream=True),
        on_event=lambda e: seen.append(e.data.get("text", "")) if e.type == "llm_delta" else None,
    )

    await agent.run("echo hi")

    streamed = "".join(seen)
    assert '"tool"' not in streamed
    assert "好了。" in streamed          # 真正的回答仍然要流出来


@pytest.mark.asyncio
async def test_plain_answers_pass_through_untouched(echo_registry) -> None:
    """没有工具调用时，这一层必须完全不留痕迹。"""
    inner = NoToolSupport(["直接回答，不需要工具。"])
    agent = Agent(PromptedToolsProvider(inner), echo_registry, AgentConfig(stream=False))

    result = await agent.run("你好")

    assert result.output == "直接回答，不需要工具。"
    assert result.tool_results == []
