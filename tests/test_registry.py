"""schema 生成、参数转换、执行的测试。

有两条不变量撑着整个系统：

1. schema 从函数签名推导出来，所以不可能和代码漂移。
2. `ToolRegistry.execute()` 永不抛异常——每一种失败都变成一个 `ToolResult`，循环
   可以把它当作观察追加进去。它一旦抛了，消息历史里就会留下一个没有对应 tool
   result 的 assistant tool_call，而这是所有 provider 都会拒的。
"""

from __future__ import annotations

import asyncio
from typing import Literal, Optional

import pytest

from agentloop.errors import ToolError
from agentloop.tools.registry import ToolRegistry, build_tool, json_schema_for
from agentloop.types import ToolCall


# --------------------------------------------------------------------------- #
# schema 生成
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "annotation,want_type",
    [
        (str, "string"),
        (int, "integer"),
        (float, "number"),
        (bool, "boolean"),
        (list, "array"),
        (dict, "object"),
        (list[str], "array"),
        (Optional[str], "string"),
    ],
)
def test_json_schema_types(annotation: object, want_type: str) -> None:
    assert json_schema_for(annotation)["type"] == want_type


def test_literal_becomes_enum() -> None:
    schema = json_schema_for(Literal["a", "b"])
    assert schema["enum"] == ["a", "b"]


def test_unknown_annotation_is_loose_not_fatal() -> None:
    """冷僻的类型标注应该退化成一个宽松的 schema。

    这里要是抛异常，就等于一个写法特别的工具签名，能在 import 阶段把整个注册表
    一起带走。
    """

    class Custom:
        pass

    json_schema_for(Custom)  # 不能抛异常


def test_schema_derived_from_signature() -> None:
    # 下面这段 docstring 的原文会被本测试逐字断言，所以保持英文别动。
    def search(query: str, limit: int = 5, exact: bool = False) -> str:
        """Search things.

        Args:
            query: What to look for.
            limit: How many results.
        """
        return ""

    tool = build_tool(search)
    schema = tool.schema()
    props = schema["parameters"]["properties"]

    assert schema["name"] == "search"
    assert schema["description"].startswith("Search things")
    assert set(props) == {"query", "limit", "exact"}
    # 只有没有默认值的参数才算必填。
    assert schema["parameters"]["required"] == ["query"]
    # Google 风格的 Args: 块会变成参数描述——schema 里杠杆率最高的一段 prompt 文本。
    assert props["query"]["description"] == "What to look for."
    assert props["limit"]["description"] == "How many results."


# --------------------------------------------------------------------------- #
# 参数类型转换
# --------------------------------------------------------------------------- #


def _numeric_tool():
    def add(a: int, b: float) -> str:
        return str(a + b)

    return build_tool(add)


def test_coerces_stringified_numbers() -> None:
    """模型给整数字段传 "5" 是家常便饭。

    拒绝它技术上正确，实际上毫无用处：白白烧掉一轮，去教模型一件 schema 里早就
    写明白了的事。
    """
    tool = _numeric_tool()
    args = tool.validate({"a": "5", "b": "2.5"})
    assert args == {"a": 5, "b": 2.5}


def test_coerces_boolean_strings() -> None:
    def flag(on: bool) -> str:
        return str(on)

    tool = build_tool(flag)
    assert tool.validate({"on": "true"}) == {"on": True}
    assert tool.validate({"on": "false"}) == {"on": False}


def test_drops_unknown_keys() -> None:
    """幻觉出来的多余参数，不该让一次本来合法的调用失败。"""
    tool = _numeric_tool()
    assert tool.validate({"a": 1, "b": 2, "nonsense": "x"}) == {"a": 1, "b": 2.0}


def test_missing_required_argument_is_rejected() -> None:
    tool = _numeric_tool()
    with pytest.raises(ToolError):
        tool.validate({"a": 1})


def test_rejects_unparseable_arguments() -> None:
    """工具调用的 JSON 坏掉时，provider 层就把原文塞进 `__raw__`；校验器把它变成
    一条模型能据此行动的消息。"""
    tool = _numeric_tool()
    with pytest.raises(ToolError):
        tool.validate({"__raw__": '{"a": 1, "b":'})


def test_enum_violation_is_rejected() -> None:
    def pick(mode: Literal["fast", "slow"]) -> str:
        return mode

    tool = build_tool(pick)
    assert tool.validate({"mode": "fast"}) == {"mode": "fast"}
    with pytest.raises(ToolError):
        tool.validate({"mode": "sideways"})


# --------------------------------------------------------------------------- #
# 执行
# --------------------------------------------------------------------------- #


def test_execute_never_raises_on_unknown_tool() -> None:
    reg = ToolRegistry()
    result = asyncio.run(reg.execute(ToolCall(name="nope", arguments={})))
    assert result.ok is False
    assert "unknown tool" in result.error
    # 这条观察仍然带着 call_id，所以历史保持合法。
    assert result.call_id


def test_execute_never_raises_on_tool_exception() -> None:
    reg = ToolRegistry()

    @reg.tool
    def boom() -> str:
        """必定失败。"""
        raise RuntimeError("kaboom")

    result = asyncio.run(reg.execute(ToolCall(name="boom", arguments={})))
    assert result.ok is False
    assert "kaboom" in result.error


def test_execute_never_raises_on_bad_arguments() -> None:
    reg = ToolRegistry()

    @reg.tool
    def needs_int(n: int) -> str:
        """把 n 翻倍。"""
        return str(n * 2)

    result = asyncio.run(reg.execute(ToolCall(name="needs_int", arguments={})))
    assert result.ok is False


def test_sync_tool_runs_without_blocking() -> None:
    reg = ToolRegistry()

    @reg.tool
    def slow() -> str:
        """会阻塞的活儿。"""
        import time

        time.sleep(0.05)
        return "done"

    async def main() -> tuple[str, float]:
        import time

        t0 = time.perf_counter()
        # 两个阻塞工具并行，应该是 ~50ms，不是 ~100ms：同步函数会被卸载到线程里，
        # 所以一次调用卡不住事件循环。
        results = await reg.execute_many(
            [ToolCall(name="slow", arguments={}), ToolCall(name="slow", arguments={})]
        )
        return results[0].content, time.perf_counter() - t0

    content, elapsed = asyncio.run(main())
    assert content == "done"
    assert elapsed < 0.09


def test_tool_timeout_becomes_an_observation() -> None:
    reg = ToolRegistry()

    @reg.tool(timeout=0.05)
    async def hangs() -> str:
        """永远不会按时返回。"""
        await asyncio.sleep(5)
        return "never"

    result = asyncio.run(reg.execute(ToolCall(name="hangs", arguments={})))
    assert result.ok is False
    assert "timeout" in result.error.lower() or "Timeout" in result.error


def test_output_is_truncated_with_a_marker() -> None:
    reg = ToolRegistry()

    @reg.tool(max_output=100)
    def chatty() -> str:
        """返回太多东西。"""
        return "x" * 5000

    result = asyncio.run(reg.execute(ToolCall(name="chatty", arguments={})))
    assert result.ok is True
    assert len(result.content) < 300
    # 必须告诉模型输出被截断了，否则它会把半截结果当成完整的来推理。
    assert "truncated" in result.content


def test_execute_many_preserves_order() -> None:
    reg = ToolRegistry()

    @reg.tool
    async def echo(value: str, delay: float = 0.0) -> str:
        """延迟 delay 之后回显 value。"""
        await asyncio.sleep(delay)
        return value

    calls = [
        ToolCall(name="echo", arguments={"value": "first", "delay": 0.03}),
        ToolCall(name="echo", arguments={"value": "second", "delay": 0.0}),
    ]
    results = asyncio.run(reg.execute_many(calls))
    # "second" 先跑完，但它必须还是排在第二个。
    assert [r.content for r in results] == ["first", "second"]


def test_execute_many_empty() -> None:
    assert asyncio.run(ToolRegistry().execute_many([])) == []


# --------------------------------------------------------------------------- #
# 注册表的账本
# --------------------------------------------------------------------------- #


def test_dangerous_flag_is_recorded() -> None:
    reg = ToolRegistry()

    @reg.tool(dangerous=True)
    def destroy() -> str:
        """有副作用。"""
        return "ok"

    assert reg.get("destroy").dangerous is True
    assert reg.get("destroy").risk == "write"


def test_risk_distinguishes_writing_from_merely_reading() -> None:
    """`dangerous` 触发审批门控；`reads_external` 只做标注。

    这是两个不同的问题——「这事能不能撤销」和「这事会不会离开本机」——把它们合成
    一个，审批模式在实践中就废了：**每次只读都弹一下，会把人训练成不看就点同意。**
    """
    reg = ToolRegistry()

    @reg.tool(dangerous=True)
    def overwrite() -> str:
        """会写。"""
        return ""

    @reg.tool(reads_external=True)
    def fetch() -> str:
        """会读，但是读远端。"""
        return ""

    @reg.tool
    def add() -> str:
        """纯函数。"""
        return ""

    assert reg.get("overwrite").risk == "write"
    assert reg.get("fetch").risk == "read"
    assert reg.get("add").risk == "pure"

    # 真正要紧的一条：只读工具绝不允许被门控。
    assert reg.get("fetch").dangerous is False
    assert reg.get("add").dangerous is False


def test_subset_narrows_the_toolset() -> None:
    reg = ToolRegistry()

    @reg.tool
    def a() -> str:
        """A。"""
        return "a"

    @reg.tool
    def b() -> str:
        """B。"""
        return "b"

    narrow = reg.subset(["a"])
    assert narrow.names() == ["a"]
    assert len(reg) == 2  # 原注册表不受影响
