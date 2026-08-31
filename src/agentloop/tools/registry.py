"""工具注册表：Python 函数 -> JSON Schema -> 校验过的调用。

工具层必须做对三件事，以及这里是怎么做的：

1. **Schema 不能和代码漂移。** 它是从函数签名和类型标注推出来的，所以改了参数名
   之后不可能还悄悄留着旧 schema。手写的 schema 会烂掉，生成的不会。

2. **校验失败是观察，不是崩溃。** 模型给错参数是家常便饭。抛 `ToolValidationError`
   然后把这条消息作为 tool result 喂回去，模型下一步通常就自己改对了。
   直接抛 traceback 会毫无必要地终止整次运行。

3. **副作用是显式声明的，而且「副作用」的定义收得很窄。** 只有效果难以撤销的
   工具才声明 `dangerous=True`——写文件、花钱、执行任意代码。那些只是离开进程
   但只读的调用（HTTP GET、搜索）声明 `reads_external=True`：记录，但不拦截。
   把两者合成一个 flag 很诱人，但是错的：**每次搜索都弹确认，会训练出条件反射式
   的同意，然后真正重要的那次确认就跟着一起被放过了。**
"""

from __future__ import annotations

import asyncio
import inspect
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Union, get_args, get_origin, get_type_hints

from ..errors import ToolError, ToolNotFound, ToolTimeout, ToolValidationError
from ..types import ToolCall, ToolResult

# --------------------------------------------------------------------------- #
# 类型标注 -> JSON Schema
# --------------------------------------------------------------------------- #

_PRIMITIVES: dict[Any, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    dict: "object",
    list: "array",
}


def _is_optional(annotation: Any) -> tuple[bool, Any]:
    """拆掉 `Optional[T]` / `T | None`，返回 `(True, T)`。"""
    if get_origin(annotation) is Union:
        args = [a for a in get_args(annotation) if a is not type(None)]
        if len(args) < len(get_args(annotation)):
            return True, args[0] if len(args) == 1 else Union[tuple(args)]
    return False, annotation


def json_schema_for(annotation: Any) -> dict[str, Any]:
    """把一个类型标注映射成 JSON Schema 片段。

    覆盖模型实际会产出的东西：基本类型、用 `Literal` 表达的枚举、同构容器。
    遇到冷僻类型就退化成不加约束，而不是抛异常——**一个稍微宽松的 schema
    好过一个根本注册不上的工具。**
    """
    _, annotation = _is_optional(annotation)

    if annotation in _PRIMITIVES:
        return {"type": _PRIMITIVES[annotation]}

    origin = get_origin(annotation)

    if origin is Literal:
        values = list(get_args(annotation))
        kind = _PRIMITIVES.get(type(values[0]), "string") if values else "string"
        return {"type": kind, "enum": values}

    if origin in (list, tuple, set):
        args = get_args(annotation)
        item = json_schema_for(args[0]) if args else {}
        return {"type": "array", "items": item}

    if origin is dict:
        args = get_args(annotation)
        extra = json_schema_for(args[1]) if len(args) == 2 else {}
        return {"type": "object", "additionalProperties": extra or True}

    if annotation is Any or annotation is inspect.Parameter.empty:
        return {}

    return {"type": "string"}


# --------------------------------------------------------------------------- #
# Tool
# --------------------------------------------------------------------------- #


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[..., Any]
    parameters: dict[str, Any]

    #: 触发审批门控。只留给难以或不可能撤销的效果：写文件、花钱、执行任意代码。
    #: 只读调用**故意**不设这个——见 `reads_external`。
    dangerous: bool = False

    #: 会碰外部世界，但只是读。会记进追踪、会在界面上标出来，但从不拦截。
    #: 把它和 `dangerous` 分开正是重点所在：如果每次网页搜索都要点一下，人就会
    #: 条件反射地点同意，然后把真正有破坏性的那次也一起放过去。
    #: **一个审批提示只有在它足够稀有的时候才有价值。**
    reads_external: bool = False

    timeout: float = 30.0
    #: 返回给模型的最大字符数。过长的输出既浪费上下文又基本没用。
    #: 截断的时候会打标记，让模型知道发生过截断。
    max_output: int = 4_000
    tags: list[str] = field(default_factory=list)

    def schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }

    @property
    def risk(self) -> str:
        """给界面和追踪用的一个词：`write`、`read` 或 `pure`。"""
        if self.dangerous:
            return "write"
        if self.reads_external:
            return "read"
        return "pure"

    # -- 校验 --------------------------------------------------------------- #

    def validate(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """检查必填项，并对明显的类型不匹配做转换。

        **类型转换比看上去重要**：模型经常给整数字段传 `"5"`。拒绝它技术上正确，
        实际上毫无用处。所以意图无歧义的时候就转，只在真的有歧义时才报错。
        """
        if "__raw__" in arguments:
            raise ToolValidationError(
                "arguments were not valid JSON; resend them as a JSON object"
            )

        props: dict[str, Any] = self.parameters.get("properties", {}) or {}
        required: list[str] = self.parameters.get("required", []) or []

        missing = [k for k in required if k not in arguments or arguments[k] is None]
        if missing:
            raise ToolValidationError(
                f"missing required argument(s): {', '.join(missing)}. "
                f"Expected: {list(props)}"
            )

        unknown = [k for k in arguments if k not in props]
        if unknown and not self.parameters.get("additionalProperties", False):
            # 丢掉比报错友好，但要在追踪里留下痕迹。
            arguments = {k: v for k, v in arguments.items() if k in props}

        clean: dict[str, Any] = {}
        for key, value in arguments.items():
            want = (props.get(key) or {}).get("type")
            clean[key] = _coerce(key, value, want)

        if enum_errors := _check_enums(clean, props):
            raise ToolValidationError("; ".join(enum_errors))

        return clean

    # -- 执行 --------------------------------------------------------------- #

    async def run(self, arguments: dict[str, Any]) -> str:
        args = self.validate(arguments)
        if inspect.iscoroutinefunction(self.fn):
            coro = self.fn(**args)
        else:
            # 同步工具卸载到线程里，这样一次阻塞调用不会卡住事件循环
            # （连带卡住其他所有并发运行）。
            coro = asyncio.to_thread(self.fn, **args)
        try:
            result = await asyncio.wait_for(coro, timeout=self.timeout)
        except asyncio.TimeoutError as exc:
            raise ToolTimeout(f"{self.name} exceeded {self.timeout}s") from exc
        return self._render(result)

    def _render(self, result: Any) -> str:
        if result is None:
            return "(no output)"
        if isinstance(result, str):
            text = result
        else:
            import json

            try:
                text = json.dumps(result, ensure_ascii=False, indent=2, default=str)
            except (TypeError, ValueError):
                text = str(result)
        if len(text) > self.max_output:
            kept = text[: self.max_output]
            return f"{kept}\n... [truncated {len(text) - self.max_output} chars]"
        return text


def _coerce(key: str, value: Any, want: str | None) -> Any:
    if want is None or value is None:
        return value
    try:
        if want == "integer" and not isinstance(value, bool):
            if isinstance(value, str) and value.strip():
                return int(float(value))
            if isinstance(value, float):
                return int(value)
            return value if isinstance(value, int) else int(value)
        if want == "number":
            return float(value) if isinstance(value, (str, int)) else value
        if want == "boolean":
            if isinstance(value, str):
                low = value.strip().lower()
                if low in ("true", "1", "yes"):
                    return True
                if low in ("false", "0", "no"):
                    return False
            return bool(value) if isinstance(value, (int, float)) else value
        if want == "string" and not isinstance(value, str):
            return str(value)
        if want == "array" and isinstance(value, str):
            import json

            parsed = json.loads(value)
            if isinstance(parsed, list):
                return parsed
            return value
        if want == "object" and isinstance(value, str):
            import json

            parsed = json.loads(value)
            if isinstance(parsed, dict):
                return parsed
            return value
    except (TypeError, ValueError):
        raise ToolValidationError(
            f"argument {key!r} should be a {want}, got {value!r}"
        ) from None
    return value


def _check_enums(args: dict[str, Any], props: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for key, value in args.items():
        allowed = (props.get(key) or {}).get("enum")
        if allowed and value not in allowed:
            errors.append(f"argument {key!r} must be one of {allowed}, got {value!r}")
    return errors


# --------------------------------------------------------------------------- #
# 注册表
# --------------------------------------------------------------------------- #


class ToolRegistry:
    """持有工具并执行调用，把每一种失败模式都变成模型读得懂的 `ToolResult`。"""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    # -- 注册 --------------------------------------------------------------- #

    def add(self, tool: Tool) -> Tool:
        self._tools[tool.name] = tool
        return tool

    def tool(
        self,
        _fn: Callable[..., Any] | None = None,
        *,
        name: str | None = None,
        description: str | None = None,
        dangerous: bool = False,
        reads_external: bool = False,
        timeout: float = 30.0,
        max_output: int = 4_000,
        tags: list[str] | None = None,
    ) -> Any:
        """装饰器。**docstring 会变成模型看到的描述，也就是 prompt 的一部分**，
        值得认真写。"""

        def wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.add(
                build_tool(
                    fn,
                    name=name,
                    description=description,
                    dangerous=dangerous,
                    reads_external=reads_external,
                    timeout=timeout,
                    max_output=max_output,
                    tags=tags,
                )
            )
            return fn

        return wrap(_fn) if _fn is not None else wrap

    # -- 查找 --------------------------------------------------------------- #

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise ToolNotFound(
                f"unknown tool {name!r}; available: {', '.join(sorted(self._tools))}"
            )
        return self._tools[name]

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def all(self) -> list[Tool]:
        return [self._tools[n] for n in self.names()]

    def schemas(self, only: list[str] | None = None) -> list[dict[str, Any]]:
        tools = self.all() if only is None else [self.get(n) for n in only]
        return [t.schema() for t in tools]

    def subset(self, names: list[str]) -> "ToolRegistry":
        """只含 `names` 的注册表。评测用它来测「工具集大小如何影响选择准确率」。"""
        r = ToolRegistry()
        for n in names:
            r.add(self.get(n))
        return r

    # -- 执行 --------------------------------------------------------------- #

    async def execute(self, call: ToolCall) -> ToolResult:
        """**永不抛异常。** 每一种结局都变成一个 `ToolResult`。

        这是刻意的：Agent 循环必须永远有办法为它发出的每次工具调用追加一条观察，
        否则消息历史就非法了（一个没有对应 tool result 的 assistant tool_call
        会被所有 provider 拒绝）。
        """
        started = time.perf_counter()

        def elapsed() -> int:
            return int((time.perf_counter() - started) * 1000)

        try:
            tool = self.get(call.name)
        except ToolNotFound as exc:
            return ToolResult(
                call_id=call.id,
                name=call.name,
                ok=False,
                content="",
                error=str(exc),
                latency_ms=elapsed(),
                arguments=call.arguments,
            )

        try:
            output = await tool.run(call.arguments)
            return ToolResult(
                call_id=call.id,
                name=call.name,
                ok=True,
                content=output,
                latency_ms=elapsed(),
                arguments=call.arguments,
            )
        except ToolError as exc:
            return ToolResult(
                call_id=call.id,
                name=call.name,
                ok=False,
                content="",
                error=f"{type(exc).__name__}: {exc}",
                latency_ms=elapsed(),
                arguments=call.arguments,
            )
        except Exception as exc:  # noqa: BLE001 - 工具是第三方代码，什么都可能抛
            return ToolResult(
                call_id=call.id,
                name=call.name,
                ok=False,
                content="",
                error=f"unhandled {type(exc).__name__}: {exc}",
                latency_ms=elapsed(),
                arguments=call.arguments,
            )

    async def execute_many(self, calls: list[ToolCall]) -> list[ToolResult]:
        """并发执行互相独立的调用，并保持顺序。

        模型会在一轮里发出多个并行工具调用；串行执行会毫无理由地把一个 300ms 的
        步骤拖成 1.2s。保持顺序是因为下游是按位置把结果匹配回调用的。
        """
        if not calls:
            return []
        if len(calls) == 1:
            return [await self.execute(calls[0])]
        return list(await asyncio.gather(*(self.execute(c) for c in calls)))


# --------------------------------------------------------------------------- #
# 函数 -> Tool
# --------------------------------------------------------------------------- #


def build_tool(
    fn: Callable[..., Any],
    *,
    name: str | None = None,
    description: str | None = None,
    dangerous: bool = False,
    reads_external: bool = False,
    timeout: float = 30.0,
    max_output: int = 4_000,
    tags: list[str] | None = None,
) -> Tool:
    sig = inspect.signature(fn)
    try:
        hints = get_type_hints(fn)
    except Exception:  # noqa: BLE001 - 解析不了的前向引用
        hints = {}

    props: dict[str, Any] = {}
    required: list[str] = []
    doc = inspect.getdoc(fn) or ""
    param_docs = _parse_param_docs(doc)

    for pname, param in sig.parameters.items():
        if pname in ("self", "cls") or param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        annotation = hints.get(pname, param.annotation)
        schema = json_schema_for(annotation)
        if pdoc := param_docs.get(pname):
            schema["description"] = pdoc
        if param.default is not inspect.Parameter.empty:
            schema["default"] = param.default
        else:
            optional, _ = _is_optional(annotation)
            if not optional:
                required.append(pname)
        props[pname] = schema

    summary = description or _summary_of(doc) or f"Call {fn.__name__}."

    return Tool(
        name=name or fn.__name__,
        description=summary,
        fn=fn,
        parameters={"type": "object", "properties": props, "required": required},
        dangerous=dangerous,
        reads_external=reads_external,
        timeout=timeout,
        max_output=max_output,
        tags=tags or [],
    )


def _summary_of(doc: str) -> str:
    """取 `Args:` 之前的所有内容，压成一段。"""
    if not doc:
        return ""
    body: list[str] = []
    for line in doc.splitlines():
        if line.strip().lower().startswith(("args:", "arguments:", "params:")):
            break
        body.append(line.strip())
    return " ".join(x for x in body if x).strip()


def _parse_param_docs(doc: str) -> dict[str, str]:
    """从 Google 风格的 `Args:` 块里抠出 `名字: 描述` 对。

    **参数描述是整个工具 schema 里杠杆率最高的 prompt 文本**——它是阻止模型
    瞎猜单位和格式的东西。所以值得从 docstring 里读出来，而不是在装饰器参数里
    再写一遍（写两遍就一定会不同步）。
    """
    out: dict[str, str] = {}
    lines = doc.splitlines()
    inside = False
    current: str | None = None
    for line in lines:
        stripped = line.strip()
        low = stripped.lower()
        if low.startswith(("args:", "arguments:", "params:")):
            inside = True
            continue
        if inside:
            if not stripped:
                continue
            if low.startswith(("returns:", "raises:", "example", "note")):
                break
            if ":" in stripped and not stripped.startswith("-"):
                key, _, rest = stripped.partition(":")
                key = key.split("(")[0].strip()
                if key and " " not in key:
                    current = key
                    out[key] = rest.strip()
                    continue
            if current:
                out[current] = f"{out[current]} {stripped}".strip()
    return out
