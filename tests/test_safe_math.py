"""表达式求值器的测试。

安全用例比算术用例重要得多：一个 2+2 算得出 4、但顺带让模型读到 /etc/passwd 的
计算器，是负债，不是工具。下面每一条被拦下的用例都是针对
`eval(expr, {"__builtins__": {}})` 这类朴素沙箱的**真实**逃逸手法。
"""

from __future__ import annotations

import pytest

from agentloop.errors import ToolError
from agentloop.tools.safe_math import format_number, safe_eval


# --------------------------------------------------------------------------- #
# 算术
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "expr,want",
    [
        ("2 + 2", 4),
        ("2^10", 1024),  # ^ 归一化成 **
        ("2 ** 10", 1024),
        ("7 / 2", 3.5),
        ("7 // 2", 3),
        ("17 % 5", 2),
        ("-3 + 1", -2),
        ("sqrt(144)", 12.0),
        ("max(1, 2, 3)", 3),
        ("min(4, 2)", 2),
        ("abs(-9)", 9),
        ("round(3.14159, 2)", 3.14),
        ("floor(3.9)", 3),
        ("ceil(3.1)", 4),
        ("gcd(12, 18)", 6),
        ("factorial(5)", 120),
        ("2 × 3", 6),  # unicode 运算符也会被归一化
        ("6 ÷ 3", 2.0),
        ("1 < 2", True),
        ("1 < 2 <= 2", True),
        ("1 > 2", False),
    ],
)
def test_evaluates(expr: str, want: object) -> None:
    assert safe_eval(expr) == want


def test_transcendental_values() -> None:
    assert safe_eval("log(e)") == pytest.approx(1.0)
    assert safe_eval("sin(pi / 2)") == pytest.approx(1.0)
    assert safe_eval("log10(1000)") == pytest.approx(3.0)
    assert safe_eval("hypot(3, 4)") == pytest.approx(5.0)


def test_compound_expression() -> None:
    # 5% 复利滚 30 年——模型最容易在这种地方算歪一点点。
    assert safe_eval("(1 + 0.05) ** 30") == pytest.approx(4.321942375, rel=1e-9)


# --------------------------------------------------------------------------- #
# 沙箱逃逸
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "expr",
    [
        # 教科书式逃逸：顺着类型层级往上爬，一路够到 subprocess。
        "().__class__.__base__.__subclasses__()",
        "(1).__class__",
        "''.__class__.__mro__",
        # 直接访问 builtin。
        '__import__("os").system("ls")',
        'open("/etc/passwd").read()',
        "eval('1+1')",
        "exec('x=1')",
        "globals()",
        "vars()",
        "dir()",
        # 推导式和 lambda 是代码，不是算术。
        "[i for i in range(10)]",
        "lambda: 1",
        "(x := 5)",
        # 属性访问本身——上面所有手法的入口。
        "pi.real",
    ],
)
def test_blocks_escapes(expr: str) -> None:
    with pytest.raises(ToolError):
        safe_eval(expr)


def test_call_target_must_be_a_bare_name() -> None:
    """一条检查，堵死整个内省家族。"""
    with pytest.raises(ToolError, match="only direct calls"):
        safe_eval("().__class__.__base__.__subclasses__()")


def test_unknown_function_lists_alternatives() -> None:
    # 错误文本就是 prompt 输入：模型会读它，然后重试。
    with pytest.raises(ToolError, match="allowed:"):
        safe_eval("frobnicate(2)")


def test_bare_function_name_hints_at_call_syntax() -> None:
    with pytest.raises(ToolError, match="call it like"):
        safe_eval("sqrt")


# --------------------------------------------------------------------------- #
# 资源耗尽
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "expr",
    [
        "9**9**9",  # 真去算，CPython 能卡上好几分钟
        "2.0 ** 5000",
        "factorial(999999)",
        "1e308 * 10",  # 溢出成 inf
        "1e308 + 1e308",
        "1e200 * 1e200",
        "10 ** 400",
    ],
)
def test_blocks_resource_exhaustion(expr: str) -> None:
    with pytest.raises(ToolError):
        safe_eval(expr)


def test_overflow_is_reported_not_returned_as_inf() -> None:
    """`inf` 是一个打扮成正确答案的错误答案。"""
    with pytest.raises(ToolError, match="overflow"):
        safe_eval("1e308 * 10")


def test_expression_length_cap() -> None:
    with pytest.raises(ToolError, match="too long"):
        safe_eval("1+" * 400 + "1")


def test_nesting_depth_cap() -> None:
    # 注意：**光是括号在 AST 里不留任何节点**，所以 `((((1))))` 不管写多少层都是
    # 深度 1。真正的嵌套得有真正的节点。
    with pytest.raises(ToolError, match="nested"):
        safe_eval("sqrt(" * 30 + "1" + ")" * 30)


def test_redundant_parens_are_not_nesting() -> None:
    """给上面那条兜底：深度上限不能殃及无害的括号。"""
    assert safe_eval("(" * 40 + "1" + ")" * 40) == 1


def test_division_by_zero_is_a_tool_error() -> None:
    # 不是崩溃：模型应该看见它，然后自己调整。
    with pytest.raises(ToolError, match="division by zero"):
        safe_eval("1 / 0")


def test_empty_expression() -> None:
    with pytest.raises(ToolError, match="empty"):
        safe_eval("   ")


# --------------------------------------------------------------------------- #
# 格式化
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "value,want",
    [
        (4, "4"),
        (4.0, "4"),  # 整数值的 float 打印时不带 .0
        (1024.0, "1024"),
        (True, "True"),
        (3.5, "3.5"),
    ],
)
def test_format_number(value: object, want: str) -> None:
    assert format_number(value) == want
