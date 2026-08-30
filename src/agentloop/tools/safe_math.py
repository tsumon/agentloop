"""A calculator that is not `eval()`.

`eval()` on model-generated text is a remote code execution hole with extra
steps: `__import__('os').system('rm -rf ~')` is a valid Python expression. Even
the folklore mitigation of `eval(expr, {"__builtins__": {}})` is broken — you can
reach back to the builtins through object introspection
(`().__class__.__base__.__subclasses__()`).

So this walks Python's own AST and evaluates only the node types on an allowlist.
Anything else — attribute access, subscripts, calls to functions not in the
allowlist, comprehensions, lambdas — raises before evaluation. That is a
whitelist, not a blacklist, which is the only version of this that holds up.

Two extra guards beyond node types:

* `**` is capped, because `9**9**9` is a valid arithmetic expression that will
  hang the process while CPython allocates a number with billions of digits.
* Expression length and AST depth are capped, for the same class of reason.
"""

from __future__ import annotations

import ast
import math
import operator
from typing import Any, Callable

from ..errors import ToolError

MAX_EXPR_LEN = 500
MAX_DEPTH = 20
MAX_POW_EXPONENT = 1_000
MAX_ABS_RESULT = 1e308  # beyond this float arithmetic is meaningless anyway

#: Cap on the decimal digit count of a result. Applies to exact ints too, which
#: is why it is separate from MAX_ABS_RESULT: `10 ** 400` never overflows, it
#: just returns a 401-digit integer no model can do anything with. 400 digits is
#: comfortably past any real calculation and still cheap to compute.
MAX_RESULT_DIGITS = 400

# --------------------------------------------------------------------------- #
# allowlists
# --------------------------------------------------------------------------- #

_BIN_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_COMPARE_OPS: dict[type[ast.cmpop], Callable[[Any, Any], Any]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}

# Only pure, total functions. Nothing that touches I/O, imports, or state.
_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "pow": pow,
    "int": int,
    "float": float,
    "sqrt": math.sqrt,
    "exp": math.exp,
    "log": math.log,
    "log2": math.log2,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "degrees": math.degrees,
    "radians": math.radians,
    "floor": math.floor,
    "ceil": math.ceil,
    "trunc": math.trunc,
    "factorial": math.factorial,
    "gcd": math.gcd,
    "hypot": math.hypot,
    "fabs": math.fabs,
    "fmod": math.fmod,
    "copysign": math.copysign,
}

_CONSTANTS: dict[str, Any] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
    "inf": math.inf,
    "nan": math.nan,
    "True": True,
    "False": False,
}


# --------------------------------------------------------------------------- #
# evaluator
# --------------------------------------------------------------------------- #


def _depth(node: ast.AST, level: int = 0) -> int:
    if level > MAX_DEPTH:
        raise ToolError(f"expression nested deeper than {MAX_DEPTH} levels")
    return max((_depth(child, level + 1) for child in ast.iter_child_nodes(node)), default=level)


def _eval(node: ast.AST) -> Any:
    # Numbers and strings.
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, bool)):
            return node.value
        raise ToolError(f"constants of type {type(node.value).__name__} are not allowed")

    # Named constants: pi, e, tau...
    if isinstance(node, ast.Name):
        if node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        if node.id in _FUNCTIONS:
            raise ToolError(f"{node.id!r} is a function; call it like {node.id}(x)")
        raise ToolError(f"unknown name {node.id!r}")

    # a + b, a ** b, ...
    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _BIN_OPS:
            raise ToolError(f"operator {op_type.__name__} is not allowed")
        left, right = _eval(node.left), _eval(node.right)
        if op_type is ast.Pow:
            _guard_pow(left, right)
        try:
            result = _BIN_OPS[op_type](left, right)
        except ZeroDivisionError:
            raise ToolError("division by zero") from None
        except (OverflowError, ValueError) as exc:
            raise ToolError(f"arithmetic error: {exc}") from None
        _guard_magnitude(result)
        return result

    # -a, +a
    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in _UNARY_OPS:
            raise ToolError(f"unary {op_type.__name__} is not allowed")
        return _UNARY_OPS[op_type](_eval(node.operand))

    # 1 < 2 <= 3
    if isinstance(node, ast.Compare):
        left = _eval(node.left)
        for op, comparator in zip(node.ops, node.comparators):
            op_type = type(op)
            if op_type not in _COMPARE_OPS:
                raise ToolError(f"comparison {op_type.__name__} is not allowed")
            right = _eval(comparator)
            if not _COMPARE_OPS[op_type](left, right):
                return False
            left = right
        return True

    # sqrt(2), max(1, 2, 3)
    if isinstance(node, ast.Call):
        # Only bare names may be called. This is the line that blocks
        # `().__class__.__base__.__subclasses__()` and every variant of it.
        if not isinstance(node.func, ast.Name):
            raise ToolError("only direct calls to allowed functions are permitted")
        if node.keywords:
            raise ToolError("keyword arguments are not supported")
        fname = node.func.id
        if fname not in _FUNCTIONS:
            allowed = ", ".join(sorted(_FUNCTIONS))
            raise ToolError(f"unknown function {fname!r}; allowed: {allowed}")
        args = [_eval(a) for a in node.args]
        if fname == "factorial" and args and isinstance(args[0], (int, float)) and args[0] > 500:
            raise ToolError("factorial argument too large (max 500)")
        if fname == "pow" and len(args) >= 2:
            _guard_pow(args[0], args[1])
        try:
            result = _FUNCTIONS[fname](*args)
        except ZeroDivisionError:
            raise ToolError("division by zero") from None
        except (TypeError, ValueError, OverflowError) as exc:
            raise ToolError(f"{fname}: {exc}") from None
        _guard_magnitude(result)
        return result

    # (1, 2) — allowed only as arguments to min/max/sum
    if isinstance(node, (ast.Tuple, ast.List)):
        return [_eval(e) for e in node.elts]

    raise ToolError(f"syntax element {type(node).__name__} is not allowed here")


def _guard_pow(base: Any, exponent: Any) -> None:
    """`9**9**9` is arithmetically valid and will hang the process.

    The check is on the *predicted* digit count, before any computation happens.
    `10 ** 400` has to be rejected here rather than by `_guard_magnitude`: it
    produces an exact int, so there is no overflow to catch downstream, and int
    bit-length limits are far looser than what a model can actually use.
    """
    if isinstance(exponent, (int, float)) and abs(exponent) > MAX_POW_EXPONENT:
        raise ToolError(f"exponent too large (max {MAX_POW_EXPONENT})")
    if (
        isinstance(base, (int, float))
        and isinstance(exponent, (int, float))
        and abs(base) > 1
        and abs(exponent) * math.log10(abs(base)) >= MAX_RESULT_DIGITS
    ):
        raise ToolError(
            f"result would have more than {MAX_RESULT_DIGITS} digits; too large to be useful"
        )


def _guard_magnitude(value: Any) -> None:
    """Reject results the model cannot use.

    `inf` and `nan` are rejected rather than returned: a model that receives
    "inf" will usually restate it as a real answer. An explicit error makes it
    re-plan instead, which is the behaviour we want. Note that `1e308 * 10`
    overflows to `inf` without raising in CPython, so this is the only place
    that catches it.
    """
    if isinstance(value, float):
        if math.isnan(value):
            raise ToolError("result is not a number (undefined operation)")
        if math.isinf(value):
            raise ToolError("result overflowed to infinity; magnitudes above ~1e308 are out of range")
        if abs(value) > MAX_ABS_RESULT:
            raise ToolError("result out of range")
    # Same digit budget as _guard_pow, so `10**400` and `10**200 * 10**200`
    # are rejected consistently regardless of which path produced them.
    if isinstance(value, int) and value != 0:
        digits = len(str(abs(value))) if value.bit_length() < 14_000 else MAX_RESULT_DIGITS + 1
        if digits > MAX_RESULT_DIGITS:
            raise ToolError(
                f"integer result has {digits} digits; more than {MAX_RESULT_DIGITS} is too large to be useful"
            )


def safe_eval(expression: str) -> Any:
    """Evaluate an arithmetic expression without executing arbitrary code."""
    expr = (expression or "").strip()
    if not expr:
        raise ToolError("empty expression")
    if len(expr) > MAX_EXPR_LEN:
        raise ToolError(f"expression too long (max {MAX_EXPR_LEN} chars)")

    # Models write `^` for exponentiation and `×`/`÷` for the obvious reasons.
    # Normalising is friendlier than a validation error the model has to guess at.
    expr = (
        expr.replace("^", "**")
        .replace("×", "*")
        .replace("÷", "/")
        .replace("−", "-")
        .replace("，", ",")
    )

    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"could not parse expression: {exc.msg}") from None

    _depth(tree)
    return _eval(tree.body)


def format_number(value: Any) -> str:
    """Readable output. Integral floats print without a trailing `.0` so the
    model does not echo `4.0` when the answer is 4."""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        if value.is_integer() and abs(value) < 1e15:
            return str(int(value))
        return f"{value:.10g}"
    return str(value)
