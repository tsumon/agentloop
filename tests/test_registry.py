"""Tests for schema generation, argument coercion, and execution.

Two invariants are load-bearing for the whole system:

1. Schemas are derived from signatures, so they cannot drift from the code.
2. `ToolRegistry.execute()` never raises — every failure becomes a `ToolResult`
   the loop can append as an observation. If it raised, the message history
   would end up with an assistant tool_call that has no matching tool result,
   which every provider rejects.
"""

from __future__ import annotations

import asyncio
from typing import Literal, Optional

import pytest

from agentloop.errors import ToolError
from agentloop.tools.registry import ToolRegistry, build_tool, json_schema_for
from agentloop.types import ToolCall


# --------------------------------------------------------------------------- #
# schema generation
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
    """An exotic annotation should degrade to a permissive schema.

    Raising here would mean one unusual tool signature takes down the whole
    registry at import time.
    """

    class Custom:
        pass

    json_schema_for(Custom)  # must not raise


def test_schema_derived_from_signature() -> None:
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
    # Only the parameter without a default is required.
    assert schema["parameters"]["required"] == ["query"]
    # Google-style Args: docs become parameter descriptions — the highest-leverage
    # prompt text in a schema.
    assert props["query"]["description"] == "What to look for."
    assert props["limit"]["description"] == "How many results."


# --------------------------------------------------------------------------- #
# argument coercion
# --------------------------------------------------------------------------- #


def _numeric_tool():
    def add(a: int, b: float) -> str:
        return str(a + b)

    return build_tool(add)


def test_coerces_stringified_numbers() -> None:
    """Models emit "5" for an integer constantly.

    Rejecting it is technically correct and practically useless: it burns a turn
    to teach the model something the schema already said.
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
    """Hallucinated extra parameters shouldn't fail an otherwise valid call."""
    tool = _numeric_tool()
    assert tool.validate({"a": 1, "b": 2, "nonsense": "x"}) == {"a": 1, "b": 2.0}


def test_missing_required_argument_is_rejected() -> None:
    tool = _numeric_tool()
    with pytest.raises(ToolError):
        tool.validate({"a": 1})


def test_rejects_unparseable_arguments() -> None:
    """`__raw__` is what the provider layer stores when tool-call JSON is
    malformed; the validator turns it into a message the model can act on."""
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
# execution
# --------------------------------------------------------------------------- #


def test_execute_never_raises_on_unknown_tool() -> None:
    reg = ToolRegistry()
    result = asyncio.run(reg.execute(ToolCall(name="nope", arguments={})))
    assert result.ok is False
    assert "unknown tool" in result.error
    # The observation still carries the call_id, so history stays valid.
    assert result.call_id


def test_execute_never_raises_on_tool_exception() -> None:
    reg = ToolRegistry()

    @reg.tool
    def boom() -> str:
        """Always fails."""
        raise RuntimeError("kaboom")

    result = asyncio.run(reg.execute(ToolCall(name="boom", arguments={})))
    assert result.ok is False
    assert "kaboom" in result.error


def test_execute_never_raises_on_bad_arguments() -> None:
    reg = ToolRegistry()

    @reg.tool
    def needs_int(n: int) -> str:
        """Doubles n."""
        return str(n * 2)

    result = asyncio.run(reg.execute(ToolCall(name="needs_int", arguments={})))
    assert result.ok is False


def test_sync_tool_runs_without_blocking() -> None:
    reg = ToolRegistry()

    @reg.tool
    def slow() -> str:
        """Blocking work."""
        import time

        time.sleep(0.05)
        return "done"

    async def main() -> tuple[str, float]:
        import time

        t0 = time.perf_counter()
        # Two blocking tools in parallel should take ~50ms, not ~100ms: sync
        # functions are offloaded to a thread so one call can't stall the loop.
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
        """Never returns in time."""
        await asyncio.sleep(5)
        return "never"

    result = asyncio.run(reg.execute(ToolCall(name="hangs", arguments={})))
    assert result.ok is False
    assert "timeout" in result.error.lower() or "Timeout" in result.error


def test_output_is_truncated_with_a_marker() -> None:
    reg = ToolRegistry()

    @reg.tool(max_output=100)
    def chatty() -> str:
        """Returns too much."""
        return "x" * 5000

    result = asyncio.run(reg.execute(ToolCall(name="chatty", arguments={})))
    assert result.ok is True
    assert len(result.content) < 300
    # The model must be told output was cut, or it will reason over a partial
    # result as if it were complete.
    assert "truncated" in result.content


def test_execute_many_preserves_order() -> None:
    reg = ToolRegistry()

    @reg.tool
    async def echo(value: str, delay: float = 0.0) -> str:
        """Echoes value after delay."""
        await asyncio.sleep(delay)
        return value

    calls = [
        ToolCall(name="echo", arguments={"value": "first", "delay": 0.03}),
        ToolCall(name="echo", arguments={"value": "second", "delay": 0.0}),
    ]
    results = asyncio.run(reg.execute_many(calls))
    # "second" finishes first but must still come second.
    assert [r.content for r in results] == ["first", "second"]


def test_execute_many_empty() -> None:
    assert asyncio.run(ToolRegistry().execute_many([])) == []


# --------------------------------------------------------------------------- #
# registry bookkeeping
# --------------------------------------------------------------------------- #


def test_dangerous_flag_is_recorded() -> None:
    reg = ToolRegistry()

    @reg.tool(dangerous=True)
    def destroy() -> str:
        """Has side effects."""
        return "ok"

    assert reg.get("destroy").dangerous is True
    assert reg.get("destroy").risk == "write"


def test_risk_distinguishes_writing_from_merely_reading() -> None:
    """`dangerous` gates approval; `reads_external` only annotates.

    These are different questions — "can this be undone" versus "does this leave
    the machine" — and collapsing them makes approval mode useless in practice,
    because a prompt on every read trains the human to approve without reading.
    """
    reg = ToolRegistry()

    @reg.tool(dangerous=True)
    def overwrite() -> str:
        """Writes."""
        return ""

    @reg.tool(reads_external=True)
    def fetch() -> str:
        """Reads, remotely."""
        return ""

    @reg.tool
    def add() -> str:
        """Pure."""
        return ""

    assert reg.get("overwrite").risk == "write"
    assert reg.get("fetch").risk == "read"
    assert reg.get("add").risk == "pure"

    # The one that actually matters: a read-only tool must never be gated.
    assert reg.get("fetch").dangerous is False
    assert reg.get("add").dangerous is False


def test_subset_narrows_the_toolset() -> None:
    reg = ToolRegistry()

    @reg.tool
    def a() -> str:
        """A."""
        return "a"

    @reg.tool
    def b() -> str:
        """B."""
        return "b"

    narrow = reg.subset(["a"])
    assert narrow.names() == ["a"]
    assert len(reg) == 2  # original untouched
