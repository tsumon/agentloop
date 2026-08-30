"""Tests for the expression evaluator.

The security cases matter more than the arithmetic cases: a calculator that
returns 4 for 2+2 but also lets the model read /etc/passwd is a liability, not a
tool. Each blocked case below is a real escape technique against naive
`eval(expr, {"__builtins__": {}})` sandboxes.
"""

from __future__ import annotations

import pytest

from agentloop.errors import ToolError
from agentloop.tools.safe_math import format_number, safe_eval


# --------------------------------------------------------------------------- #
# arithmetic
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "expr,want",
    [
        ("2 + 2", 4),
        ("2^10", 1024),  # ^ normalised to **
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
        ("2 × 3", 6),  # unicode operators normalised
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
    # 30 years of 5% compounding — the kind of thing a model gets subtly wrong.
    assert safe_eval("(1 + 0.05) ** 30") == pytest.approx(4.321942375, rel=1e-9)


# --------------------------------------------------------------------------- #
# sandbox escapes
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "expr",
    [
        # The canonical escape: walk the type hierarchy to reach subprocess.
        "().__class__.__base__.__subclasses__()",
        "(1).__class__",
        "''.__class__.__mro__",
        # Direct builtin access.
        '__import__("os").system("ls")',
        'open("/etc/passwd").read()',
        "eval('1+1')",
        "exec('x=1')",
        "globals()",
        "vars()",
        "dir()",
        # Comprehensions and lambdas are code, not arithmetic.
        "[i for i in range(10)]",
        "lambda: 1",
        "(x := 5)",
        # Attribute access at all — the gateway to everything above.
        "pi.real",
    ],
)
def test_blocks_escapes(expr: str) -> None:
    with pytest.raises(ToolError):
        safe_eval(expr)


def test_call_target_must_be_a_bare_name() -> None:
    """The single check that closes the whole introspection family."""
    with pytest.raises(ToolError, match="only direct calls"):
        safe_eval("().__class__.__base__.__subclasses__()")


def test_unknown_function_lists_alternatives() -> None:
    # The error text is prompt input: the model reads it and retries.
    with pytest.raises(ToolError, match="allowed:"):
        safe_eval("frobnicate(2)")


def test_bare_function_name_hints_at_call_syntax() -> None:
    with pytest.raises(ToolError, match="call it like"):
        safe_eval("sqrt")


# --------------------------------------------------------------------------- #
# resource exhaustion
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "expr",
    [
        "9**9**9",  # hangs CPython for minutes if evaluated
        "2.0 ** 5000",
        "factorial(999999)",
        "1e308 * 10",  # overflows to inf
        "1e308 + 1e308",
        "1e200 * 1e200",
        "10 ** 400",
    ],
)
def test_blocks_resource_exhaustion(expr: str) -> None:
    with pytest.raises(ToolError):
        safe_eval(expr)


def test_overflow_is_reported_not_returned_as_inf() -> None:
    """`inf` is a wrong answer dressed as a right one."""
    with pytest.raises(ToolError, match="overflow"):
        safe_eval("1e308 * 10")


def test_expression_length_cap() -> None:
    with pytest.raises(ToolError, match="too long"):
        safe_eval("1+" * 400 + "1")


def test_nesting_depth_cap() -> None:
    # Note: plain parentheses leave no trace in the AST, so `((((1))))` is depth
    # 1 no matter how many you write. Real nesting needs real nodes.
    with pytest.raises(ToolError, match="nested"):
        safe_eval("sqrt(" * 30 + "1" + ")" * 30)


def test_redundant_parens_are_not_nesting() -> None:
    """Guards the above: the depth cap must not punish harmless parentheses."""
    assert safe_eval("(" * 40 + "1" + ")" * 40) == 1


def test_division_by_zero_is_a_tool_error() -> None:
    # Not a crash: the model should see it and adjust.
    with pytest.raises(ToolError, match="division by zero"):
        safe_eval("1 / 0")


def test_empty_expression() -> None:
    with pytest.raises(ToolError, match="empty"):
        safe_eval("   ")


# --------------------------------------------------------------------------- #
# formatting
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "value,want",
    [
        (4, "4"),
        (4.0, "4"),  # integral floats print without .0
        (1024.0, "1024"),
        (True, "True"),
        (3.5, "3.5"),
    ],
)
def test_format_number(value: object, want: str) -> None:
    assert format_number(value) == want
