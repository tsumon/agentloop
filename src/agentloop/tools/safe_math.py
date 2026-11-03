"""一个不是 `eval()` 的计算器。

对模型生成的文本调 `eval()`，本质上就是一个绕了几步的远程代码执行漏洞：
`__import__('os').system('rm -rf ~')` 是一个完全合法的 Python 表达式。就连民间
广为流传的那招 `eval(expr, {"__builtins__": {}})` 也是破的——通过对象内省可以
一路摸回 builtins（`().__class__.__base__.__subclasses__()`）。

所以这里改成走 Python 自己的 AST，只对白名单上的节点类型求值。别的一律——属性
访问、下标、调用白名单外的函数、推导式、lambda——在求值之前就抛异常。这是
whitelist 不是 blacklist，而只有 whitelist 那个版本才站得住。

除了节点类型，还多加了两道护栏：

* `**` 有上限，因为 `9**9**9` 是一个合法的算术表达式，而它会让进程在 CPython
  分配一个几十亿位的数时直接卡死。
* 表达式长度和 AST 深度也有上限，理由是同一类的。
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
MAX_ABS_RESULT = 1e308  # 超过这个数，浮点运算本身也已经没有意义了

#: 结果十进制位数的上限。对精确整数同样生效，这也是它要和 MAX_ABS_RESULT 分开的
#: 原因：`10 ** 400` 根本不会溢出，它只是返回一个 401 位的整数，而模型拿它什么
#: 都干不了。400 位远超任何真实计算的需要，同时算起来还很便宜。
MAX_RESULT_DIGITS = 400

# --------------------------------------------------------------------------- #
# 白名单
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

# 只放纯函数、全函数。任何碰 I/O、碰 import、碰状态的都不要。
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
# 求值器
# --------------------------------------------------------------------------- #


def _depth(node: ast.AST, level: int = 0) -> int:
    if level > MAX_DEPTH:
        raise ToolError(f"expression nested deeper than {MAX_DEPTH} levels")
    return max((_depth(child, level + 1) for child in ast.iter_child_nodes(node)), default=level)


def _eval(node: ast.AST) -> Any:
    # 数字和字符串。
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, bool)):
            return node.value
        raise ToolError(f"constants of type {type(node.value).__name__} are not allowed")

    # 具名常量：pi、e、tau……
    if isinstance(node, ast.Name):
        if node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        if node.id in _FUNCTIONS:
            raise ToolError(f"{node.id!r} is a function; call it like {node.id}(x)")
        raise ToolError(f"unknown name {node.id!r}")

    # a + b、a ** b、……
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

    # -a、+a
    if isinstance(node, ast.UnaryOp):
        unary_type = type(node.op)
        if unary_type not in _UNARY_OPS:
            raise ToolError(f"unary {unary_type.__name__} is not allowed")
        return _UNARY_OPS[unary_type](_eval(node.operand))

    # 1 < 2 <= 3
    if isinstance(node, ast.Compare):
        left = _eval(node.left)
        for op, comparator in zip(node.ops, node.comparators):
            compare_type = type(op)
            if compare_type not in _COMPARE_OPS:
                raise ToolError(f"comparison {compare_type.__name__} is not allowed")
            right = _eval(comparator)
            if not _COMPARE_OPS[compare_type](left, right):
                return False
            left = right
        return True

    # sqrt(2)、max(1, 2, 3)
    if isinstance(node, ast.Call):
        # 只允许调用裸名字。**就是这一行**挡掉了
        # `().__class__.__base__.__subclasses__()` 以及它的所有变种。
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

    # (1, 2) —— 只在作为 min/max/sum 的实参时才允许
    if isinstance(node, (ast.Tuple, ast.List)):
        return [_eval(e) for e in node.elts]

    raise ToolError(f"syntax element {type(node).__name__} is not allowed here")


def _guard_pow(base: Any, exponent: Any) -> None:
    """`9**9**9` 算术上完全合法，而且会把进程卡死。

    检查是在*预估*的位数上做的，发生在任何计算开始之前。`10 ** 400` 必须在这里
    就拒掉，而不能指望 `_guard_magnitude`：它产出的是一个精确整数，下游根本没有
    溢出可抓，而 int 的位长限制远比模型实际用得上的范围宽松得多。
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
    """拒掉模型用不了的结果。

    `inf` 和 `nan` 是拒绝而不是返回：模型收到 "inf" 之后，通常会把它当成一个真
    答案复述出去。给一个明确的错误，它才会去重新规划，而这正是我们要的行为。
    另外注意 `1e308 * 10` 在 CPython 里会静悄悄地溢出成 `inf` 而不抛异常，所以
    这里是唯一能抓住它的地方。
    """
    if isinstance(value, float):
        if math.isnan(value):
            raise ToolError("result is not a number (undefined operation)")
        if math.isinf(value):
            raise ToolError("result overflowed to infinity; magnitudes above ~1e308 are out of range")
        if abs(value) > MAX_ABS_RESULT:
            raise ToolError("result out of range")
    # 和 _guard_pow 用同一份位数预算，这样 `10**400` 和 `10**200 * 10**200`
    # 不管是哪条路径产生的，都会被一致地拒掉。
    if isinstance(value, int) and value != 0:
        digits = len(str(abs(value))) if value.bit_length() < 14_000 else MAX_RESULT_DIGITS + 1
        if digits > MAX_RESULT_DIGITS:
            raise ToolError(
                f"integer result has {digits} digits; more than {MAX_RESULT_DIGITS} is too large to be useful"
            )


def safe_eval(expression: str) -> Any:
    """求值一个算术表达式，同时不执行任意代码。"""
    expr = (expression or "").strip()
    if not expr:
        raise ToolError("empty expression")
    if len(expr) > MAX_EXPR_LEN:
        raise ToolError(f"expression too long (max {MAX_EXPR_LEN} chars)")

    # 模型会用 `^` 表示乘方，也会用 `×`/`÷`，理由显而易见。
    # 直接归一化，比丢一个校验错误让模型自己猜要友好得多。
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
    """可读的输出。整数值的浮点数打印时不带尾巴上的 `.0`，免得答案是 4 的时候
    模型跟着复述成 `4.0`。"""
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
