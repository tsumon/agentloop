"""Tool registry: Python function -> JSON Schema -> validated call.

Three things a tool layer has to get right, and how this one does it:

1. **Schemas must not drift from code.** They are derived from the function
   signature and type hints, so a renamed parameter cannot silently keep the old
   schema. Hand-written schemas rot; generated ones cannot.

2. **Validation failures are observations, not crashes.** Models produce wrong
   arguments constantly. Raising `ToolValidationError` and feeding the message
   back as a tool result lets the model self-correct on the next step, which it
   usually does. A traceback ends the run for no good reason.

3. **Side effects are opt-in, and "side effect" is defined narrowly.** A tool
   declares `dangerous=True` only when its effect is hard to undo — writing a
   file, spending money, running arbitrary code. Read-only calls that leave the
   process (HTTP GET, search) declare `reads_external=True` instead: recorded,
   never gated. Collapsing both into one flag is tempting and wrong, because an
   approval prompt that fires on every search trains the human to approve on
   reflex, and the one prompt that mattered gets waved through with the rest.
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
# type hint -> JSON Schema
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
    """Unwrap `Optional[T]` / `T | None` -> `(True, T)`."""
    if get_origin(annotation) is Union:
        args = [a for a in get_args(annotation) if a is not type(None)]
        if len(args) < len(get_args(annotation)):
            return True, args[0] if len(args) == 1 else Union[tuple(args)]
    return False, annotation


def json_schema_for(annotation: Any) -> dict[str, Any]:
    """Map a type hint to a JSON Schema fragment.

    Covers what models actually emit: primitives, enums via `Literal`, and
    homogeneous containers. Anything exotic degrades to an unconstrained value
    rather than raising — a slightly loose schema beats a tool that cannot be
    registered.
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
# tool
# --------------------------------------------------------------------------- #


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[..., Any]
    parameters: dict[str, Any]

    #: Gates on approval. Reserved for effects that are hard or impossible to
    #: undo: writing files, spending money, executing arbitrary code. Deliberately
    #: *not* set for read-only calls — see `reads_external`.
    dangerous: bool = False

    #: Touches the outside world but only reads from it. Recorded in the trace and
    #: shown in the UI, never gated. Keeping this separate from `dangerous` is the
    #: whole point: if every web search needs a click, the human starts clicking
    #: through on reflex and waves the destructive call through with it. An
    #: approval prompt is only worth anything if it is rare.
    reads_external: bool = False

    timeout: float = 30.0
    #: max characters returned to the model; long outputs waste context and
    #: rarely help. Truncation is marked so the model knows it happened.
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
        """One word for the UI and the trace: `write`, `read` or `pure`."""
        if self.dangerous:
            return "write"
        if self.reads_external:
            return "read"
        return "pure"

    # -- validation ---------------------------------------------------------- #

    def validate(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Check required keys and coerce obvious type mismatches.

        Coercion matters more than it looks: models routinely send `"5"` for an
        integer field. Rejecting that is technically correct and practically
        useless, so we coerce when the intent is unambiguous and only fail when
        it is not.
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
            # Dropping is friendlier than failing, but say so in the trace.
            arguments = {k: v for k, v in arguments.items() if k in props}

        clean: dict[str, Any] = {}
        for key, value in arguments.items():
            want = (props.get(key) or {}).get("type")
            clean[key] = _coerce(key, value, want)

        if enum_errors := _check_enums(clean, props):
            raise ToolValidationError("; ".join(enum_errors))

        return clean

    # -- execution ----------------------------------------------------------- #

    async def run(self, arguments: dict[str, Any]) -> str:
        args = self.validate(arguments)
        if inspect.iscoroutinefunction(self.fn):
            coro = self.fn(**args)
        else:
            # Sync tools go to a thread so one blocking call cannot stall the
            # event loop (and with it every other concurrent run).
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
# registry
# --------------------------------------------------------------------------- #


class ToolRegistry:
    """Holds tools and executes calls, turning every failure mode into a
    `ToolResult` the model can read."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    # -- registration -------------------------------------------------------- #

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
        """Decorator. The docstring becomes the description the model sees, so
        it is part of the prompt — worth writing carefully."""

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

    # -- lookup -------------------------------------------------------------- #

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
        """A registry containing only `names`. Used by the eval harness to test
        how tool-set size affects selection accuracy."""
        r = ToolRegistry()
        for n in names:
            r.add(self.get(n))
        return r

    # -- execution ----------------------------------------------------------- #

    async def execute(self, call: ToolCall) -> ToolResult:
        """Never raises. Every outcome becomes a `ToolResult`.

        This is deliberate: the agent loop must always be able to append an
        observation for a tool call it emitted, otherwise the message history
        becomes invalid (an assistant tool_call with no matching tool result is
        rejected by every provider).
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
        except Exception as exc:  # noqa: BLE001 - tools are third-party code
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
        """Run independent calls concurrently, preserving order.

        Models emit parallel tool calls in one turn; running them serially turns
        a 300 ms step into a 1.2 s step for no reason. Order is preserved because
        results are matched back to calls by position downstream.
        """
        if not calls:
            return []
        if len(calls) == 1:
            return [await self.execute(calls[0])]
        return list(await asyncio.gather(*(self.execute(c) for c in calls)))


# --------------------------------------------------------------------------- #
# function -> Tool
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
    except Exception:  # noqa: BLE001 - unresolvable forward refs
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
    """Everything before the `Args:` block, collapsed to one paragraph."""
    if not doc:
        return ""
    body: list[str] = []
    for line in doc.splitlines():
        if line.strip().lower().startswith(("args:", "arguments:", "params:")):
            break
        body.append(line.strip())
    return " ".join(x for x in body if x).strip()


def _parse_param_docs(doc: str) -> dict[str, str]:
    """Pull `name: description` pairs out of a Google-style `Args:` block.

    Parameter descriptions are the highest-leverage prompt text in a tool schema
    — they are what stops a model from guessing units or formats — so it is worth
    reading them out of the docstring instead of duplicating them in a decorator.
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
