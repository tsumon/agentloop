"""Agent loop tests.

The loop is the part of this project with the most ways to be subtly wrong, so
the tests here are mostly about *invariants* rather than happy paths:

* every run ends with exactly one named `StopReason` — never by falling out
* every assistant tool_call gets exactly one tool result, on every path,
  including the abort paths (otherwise the history is provider-invalid)
* a failing tool is an observation, not an exception
* guards emit events, because a guard that fires invisibly is unusable

All of it runs against `MockProvider` in script mode: deterministic, offline,
no credentials.
"""

from __future__ import annotations

import asyncio

import pytest

from agentloop.errors import ProviderUnavailable, RateLimited
from agentloop.loop import Agent, AgentConfig, run_stream
from agentloop.providers.mock import MockProvider
from agentloop.retry import RetryPolicy
from agentloop.tools.registry import ToolRegistry
from agentloop.types import Event, Message, ToolCall


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def collect(events: list[Event]):
    """Event types in order — what most assertions here care about."""
    return [e.type for e in events]


def guards_in(events: list[Event]) -> list[str]:
    return [e.data.get("guard") for e in events if e.type == "guard"]


def assert_history_valid(messages: list[Message]) -> None:
    """Every assistant tool_call has exactly one matching tool result.

    This is the invariant that, when broken, produces a 400 from the provider on
    the *next* turn — far away from the bug that caused it. Worth asserting
    explicitly in every loop test.
    """
    expected: list[str] = []
    for m in messages:
        if m.role == "assistant":
            expected.extend(tc.id for tc in m.tool_calls)

    got = [m.tool_call_id for m in messages if m.role == "tool"]
    assert sorted(expected) == sorted(got), (
        f"tool_call/tool_result mismatch: calls={expected} results={got}"
    )


# --------------------------------------------------------------------------- #
# happy path
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_single_tool_call_then_answer(echo_registry: ToolRegistry) -> None:
    provider = MockProvider(script=[[("echo", {"text": "hi"})], "done: hi"])
    agent = Agent(provider, echo_registry)

    result = await agent.run("say hi")

    assert result.stop_reason == "final_answer"
    assert result.output == "done: hi"
    assert result.steps == 2
    assert len(result.tool_results) == 1
    assert result.tool_results[0].ok
    assert result.tool_results[0].content == "echo: hi"
    assert_history_valid(result.messages)


@pytest.mark.asyncio
async def test_answer_without_any_tool_call(echo_registry: ToolRegistry) -> None:
    provider = MockProvider(script=["4"])
    agent = Agent(provider, echo_registry)

    result = await agent.run("what is 2+2")

    assert result.stop_reason == "final_answer"
    assert result.output == "4"
    assert result.steps == 1
    assert result.tool_results == []


@pytest.mark.asyncio
async def test_parallel_tool_calls_in_one_turn(echo_registry: ToolRegistry) -> None:
    """Models emit several calls per turn; results must come back in call order."""
    provider = MockProvider(
        script=[
            [("echo", {"text": "a"}), ("echo", {"text": "b"}), ("echo", {"text": "c"})],
            "all three",
        ]
    )
    result = await Agent(provider, echo_registry).run("echo abc")

    assert [r.content for r in result.tool_results] == ["echo: a", "echo: b", "echo: c"]
    assert_history_valid(result.messages)


@pytest.mark.asyncio
async def test_parallel_calls_run_concurrently(echo_registry: ToolRegistry) -> None:
    """Four 100ms sleeps must take ~100ms, not ~400ms."""
    reg = ToolRegistry()

    @reg.tool
    async def slow(n: int) -> str:
        """Sleep 100ms.

        Args:
            n: Ignored, varies the signature so loop detection stays quiet.
        """
        await asyncio.sleep(0.1)
        return str(n)

    provider = MockProvider(script=[[("slow", {"n": i}) for i in range(4)], "done"])
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    result = await Agent(provider, reg).run("go")
    elapsed = loop.time() - t0

    assert len(result.tool_results) == 4
    assert elapsed < 0.35, f"parallel calls took {elapsed:.2f}s; ran serially?"


# --------------------------------------------------------------------------- #
# failing tools are observations, not crashes
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_tool_exception_becomes_an_observation(echo_registry: ToolRegistry) -> None:
    provider = MockProvider(script=[[("explode", {})], "recovered"])
    result = await Agent(provider, echo_registry).run("break it")

    assert result.stop_reason == "final_answer"
    assert result.tool_results[0].ok is False
    assert "boom" in result.tool_results[0].error
    # The model saw the error text and got a chance to recover.
    assert result.output == "recovered"
    assert_history_valid(result.messages)


@pytest.mark.asyncio
async def test_unknown_tool_becomes_an_observation(echo_registry: ToolRegistry) -> None:
    provider = MockProvider(script=[[("no_such_tool", {})], "fell back"])
    result = await Agent(provider, echo_registry).run("call a ghost")

    assert result.tool_results[0].ok is False
    assert "unknown tool" in result.tool_results[0].error
    # The error message lists what *is* available, so the model can self-correct.
    assert "echo" in result.tool_results[0].error
    assert_history_valid(result.messages)


@pytest.mark.asyncio
async def test_bad_arguments_become_an_observation(echo_registry: ToolRegistry) -> None:
    provider = MockProvider(script=[[("echo", {"wrong_key": "x"})], "retried"])
    result = await Agent(provider, echo_registry).run("call it wrong")

    assert result.tool_results[0].ok is False
    assert_history_valid(result.messages)


# --------------------------------------------------------------------------- #
# stop reasons
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_max_steps_stops_the_run(echo_registry: ToolRegistry) -> None:
    """A model that never stops calling tools must be stopped by the budget."""
    provider = MockProvider(
        # Distinct arguments each turn, so loop detection does *not* fire and we
        # are genuinely testing the step budget.
        script=[[("echo", {"text": str(i)})] for i in range(20)]
    )
    agent = Agent(provider, echo_registry, AgentConfig(max_steps=4, stream=False))

    result = await agent.run("loop forever")

    assert result.stop_reason == "max_steps"
    assert result.steps == 4
    assert result.output, "a run stopped by a guard still owes the user an answer"
    assert_history_valid(result.messages)


@pytest.mark.asyncio
async def test_loop_detection_aborts_repeated_identical_calls(
    echo_registry: ToolRegistry,
) -> None:
    provider = MockProvider(script=[[("echo", {"text": "same"})] for _ in range(10)])
    events: list[Event] = []
    agent = Agent(
        provider,
        echo_registry,
        AgentConfig(max_steps=10, loop_threshold=3, stream=False),
        on_event=events.append,
    )

    result = await agent.run("repeat yourself")

    assert result.stop_reason == "loop_detected"
    assert "loop_detected" in guards_in(events)
    # The nudge fires before the abort, giving the model a chance to change course.
    assert "repeat_nudge" in guards_in(events)
    # Critical: even on the abort path the history stays provider-valid.
    assert_history_valid(result.messages)


@pytest.mark.asyncio
async def test_token_budget_stops_the_run(echo_registry: ToolRegistry) -> None:
    provider = MockProvider(script=[[("echo", {"text": str(i)})] for i in range(20)])
    agent = Agent(
        provider,
        echo_registry,
        AgentConfig(max_steps=20, max_tokens_total=50, stream=False),
    )

    result = await agent.run("burn tokens")

    assert result.stop_reason == "token_budget"
    assert_history_valid(result.messages)


@pytest.mark.asyncio
async def test_wall_clock_timeout_stops_the_run(echo_registry: ToolRegistry) -> None:
    reg = ToolRegistry()

    @reg.tool(timeout=5.0)
    async def slow(n: int) -> str:
        """Sleep 120ms.

        Args:
            n: Varies so loop detection stays quiet.
        """
        await asyncio.sleep(0.12)
        return str(n)

    provider = MockProvider(script=[[("slow", {"n": i})] for i in range(20)])
    agent = Agent(
        provider,
        reg,
        AgentConfig(max_steps=20, max_wall_clock_s=0.25, stream=False),
    )

    result = await agent.run("take too long")

    assert result.stop_reason == "timeout"
    assert_history_valid(result.messages)


@pytest.mark.asyncio
async def test_provider_error_ends_the_run_as_error(echo_registry: ToolRegistry) -> None:
    """Non-retryable failures surface as stop_reason=error, not an exception."""
    provider = MockProvider(
        fail_times=99,
        fail_with=ProviderUnavailable,
    )
    agent = Agent(
        provider,
        echo_registry,
        AgentConfig(stream=False, retry=RetryPolicy(max_attempts=2, base_delay=0.001)),
    )

    result = await agent.run("will fail")

    assert result.stop_reason == "error"
    assert result.error
    assert "ProviderUnavailable" in result.error


@pytest.mark.asyncio
async def test_every_run_has_a_named_stop_reason(echo_registry: ToolRegistry) -> None:
    """No run may end without one of the six declared reasons."""
    valid = {
        "final_answer",
        "max_steps",
        "token_budget",
        "timeout",
        "loop_detected",
        "error",
    }
    scenarios = [
        MockProvider(script=["straight answer"]),
        MockProvider(script=[[("echo", {"text": "x"})] for _ in range(9)]),
        MockProvider(fail_times=99, fail_with=ProviderUnavailable),
    ]
    for provider in scenarios:
        agent = Agent(
            provider,
            echo_registry,
            AgentConfig(max_steps=5, stream=False, retry=RetryPolicy(max_attempts=1)),
        )
        result = await agent.run("go")
        assert result.stop_reason in valid


# --------------------------------------------------------------------------- #
# retry
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_transient_failures_are_retried_and_recorded(
    echo_registry: ToolRegistry,
) -> None:
    """Two 429s then success: the run completes and the backoff is visible."""
    provider = MockProvider(
        script=["recovered after retries"],
        fail_times=2,
        fail_with=RateLimited,
    )
    events: list[Event] = []
    agent = Agent(
        provider,
        echo_registry,
        AgentConfig(stream=False, retry=RetryPolicy(max_attempts=4, base_delay=0.001)),
        on_event=events.append,
    )

    result = await agent.run("flaky")

    assert result.stop_reason == "final_answer"
    assert result.output == "recovered after retries"
    # Retries must appear in the trace: silent retries are undebuggable.
    assert guards_in(events).count("retry") == 2


@pytest.mark.asyncio
async def test_non_retryable_error_is_not_retried(echo_registry: ToolRegistry) -> None:
    from agentloop.errors import AuthError

    provider = MockProvider(fail_times=99, fail_with=AuthError)
    events: list[Event] = []
    agent = Agent(
        provider,
        echo_registry,
        AgentConfig(stream=False, retry=RetryPolicy(max_attempts=4, base_delay=0.001)),
        on_event=events.append,
    )

    result = await agent.run("bad key")

    assert result.stop_reason == "error"
    # A wrong API key does not get better by asking again.
    assert guards_in(events).count("retry") == 0


# --------------------------------------------------------------------------- #
# approval gating
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_dangerous_tool_denied_without_approval(echo_registry: ToolRegistry) -> None:
    provider = MockProvider(script=[[("wipe", {"target": "prod"})], "did not wipe"])
    events: list[Event] = []
    agent = Agent(
        provider,
        echo_registry,
        AgentConfig(approval_mode="dangerous", stream=False),
        on_event=events.append,
    )

    result = await agent.run("wipe prod")

    assert result.tool_results[0].ok is False
    assert "denied" in result.tool_results[0].error
    assert "denied" in guards_in(events)
    # The denial is an observation, so the model can propose something else.
    assert result.output == "did not wipe"
    assert_history_valid(result.messages)


@pytest.mark.asyncio
async def test_dangerous_tool_runs_when_approved(echo_registry: ToolRegistry) -> None:
    provider = MockProvider(script=[[("wipe", {"target": "tmp"})], "wiped it"])

    async def approve(call: ToolCall) -> bool:
        return True

    agent = Agent(
        provider,
        echo_registry,
        AgentConfig(approval_mode="dangerous", stream=False),
        approval=approve,
    )
    result = await agent.run("wipe tmp")

    assert result.tool_results[0].ok is True
    assert result.tool_results[0].content == "wiped tmp"


@pytest.mark.asyncio
async def test_safe_tool_not_gated_in_dangerous_mode(echo_registry: ToolRegistry) -> None:
    """`approval_mode="dangerous"` must not prompt for read-only tools."""
    provider = MockProvider(script=[[("echo", {"text": "safe"})], "fine"])
    calls: list[str] = []

    async def approve(call: ToolCall) -> bool:
        calls.append(call.name)
        return True

    agent = Agent(
        provider,
        echo_registry,
        AgentConfig(approval_mode="dangerous", stream=False),
        approval=approve,
    )
    result = await agent.run("echo")

    assert calls == []
    assert result.tool_results[0].ok


@pytest.mark.asyncio
async def test_always_mode_gates_everything(echo_registry: ToolRegistry) -> None:
    provider = MockProvider(script=[[("echo", {"text": "x"})], "done"])
    seen: list[str] = []

    async def approve(call: ToolCall) -> bool:
        seen.append(call.name)
        return True

    agent = Agent(
        provider,
        echo_registry,
        AgentConfig(approval_mode="always", stream=False),
        approval=approve,
    )
    await agent.run("echo")

    assert seen == ["echo"]


@pytest.mark.asyncio
async def test_approval_mode_never_ignores_dangerous_flag(
    echo_registry: ToolRegistry,
) -> None:
    provider = MockProvider(script=[[("wipe", {"target": "x"})], "done"])
    agent = Agent(provider, echo_registry, AgentConfig(approval_mode="never", stream=False))
    result = await agent.run("wipe")

    assert result.tool_results[0].ok is True


# --------------------------------------------------------------------------- #
# events
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_event_sequence_is_well_formed(echo_registry: ToolRegistry) -> None:
    provider = MockProvider(script=[[("echo", {"text": "x"})], "done"])
    events: list[Event] = []
    agent = Agent(provider, echo_registry, AgentConfig(stream=False), on_event=events.append)

    await agent.run("go")
    types = collect(events)

    assert types[0] == "run_start"
    assert types[-1] == "run_end"
    assert types.count("step_start") == types.count("step_end")
    assert types.count("tool_start") == types.count("tool_end")
    # Every event carries the run id, so a shared log can be de-interleaved.
    assert len({e.run_id for e in events}) == 1


@pytest.mark.asyncio
async def test_streaming_emits_deltas(echo_registry: ToolRegistry) -> None:
    provider = MockProvider(script=["a streamed answer with several words"])
    events: list[Event] = []
    agent = Agent(provider, echo_registry, AgentConfig(stream=True), on_event=events.append)

    await agent.run("stream please")
    deltas = [e for e in events if e.type == "llm_delta"]

    assert len(deltas) > 1, "streaming produced a single chunk"
    assert "".join(e.data["text"] for e in deltas).strip() == (
        "a streamed answer with several words"
    )


@pytest.mark.asyncio
async def test_broken_event_sink_does_not_kill_the_run(echo_registry: ToolRegistry) -> None:
    """Observability is not allowed to take down the thing being observed."""

    def bad_sink(event: Event) -> None:
        raise RuntimeError("sink is broken")

    provider = MockProvider(script=["still fine"])
    agent = Agent(provider, echo_registry, AgentConfig(stream=False), on_event=bad_sink)

    result = await agent.run("go")

    assert result.stop_reason == "final_answer"
    assert result.output == "still fine"


@pytest.mark.asyncio
async def test_multiple_sinks_all_receive_events(echo_registry: ToolRegistry) -> None:
    a: list[Event] = []
    b: list[Event] = []
    agent = Agent(
        MockProvider(script=["ok"]),
        echo_registry,
        AgentConfig(stream=False),
        on_event=a.append,
    )
    agent.subscribe(b.append)

    await agent.run("go")

    assert len(a) == len(b) > 0


# --------------------------------------------------------------------------- #
# streaming façade
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_run_stream_yields_events_then_finishes(echo_registry: ToolRegistry) -> None:
    provider = MockProvider(script=[[("echo", {"text": "x"})], "done"])
    agent = Agent(provider, echo_registry, AgentConfig(stream=False))

    seen = [ev.type async for ev in run_stream(agent, "go")]

    assert seen[0] == "run_start"
    assert seen[-1] == "run_end"


@pytest.mark.asyncio
async def test_run_stream_reports_crashes_as_events(echo_registry: ToolRegistry) -> None:
    """An unexpected crash surfaces as a fatal error event, not as a raise.

    `Agent.run` deliberately never propagates: a web server should not return 500
    because a provider misbehaved. The contract the UI depends on is that the
    stream still terminates with `run_end`, and that the failure is visible as a
    fatal `error` event carrying the exception text. This test pins that down —
    an unterminated stream would hang a client forever, which is the real bug
    worth guarding against here.
    """

    class Exploding(MockProvider):
        async def complete(self, *a, **k):  # type: ignore[no-untyped-def]
            raise ValueError("unexpected internal failure")

        async def complete_streaming(self, *a, **k):  # type: ignore[no-untyped-def]
            raise ValueError("unexpected internal failure")

    agent = Agent(Exploding(), echo_registry, AgentConfig(stream=False))

    events = [ev async for ev in run_stream(agent, "go")]

    assert events[-1].type == "run_end"
    assert events[-1].data["stop_reason"] == "error"

    fatal = [ev for ev in events if ev.type == "error" and ev.data.get("fatal")]
    assert len(fatal) == 1
    assert "unexpected internal failure" in fatal[0].data["error"]
    assert "ValueError" in fatal[0].data["error"]


@pytest.mark.asyncio
async def test_run_stream_propagates_sink_bridge_failures(echo_registry: ToolRegistry) -> None:
    """If the bridge itself breaks, the iterator must raise rather than hang.

    Distinct from the case above: a crash *inside* the run is data, but a crash in
    the plumbing that carries events out is a bug in agentloop, and silently
    returning a short stream would hide it.
    """
    agent = Agent(MockProvider(script=["ok"]), echo_registry, AgentConfig(stream=False))

    async def consume() -> None:
        async for ev in run_stream(agent, "go"):
            if ev.type == "step_start":
                raise RuntimeError("consumer blew up")

    with pytest.raises(RuntimeError, match="consumer blew up"):
        await consume()


# --------------------------------------------------------------------------- #
# history & continuation
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_system_prompt_is_injected_once(echo_registry: ToolRegistry) -> None:
    agent = Agent(MockProvider(script=["ok"]), echo_registry, AgentConfig(stream=False))
    result = await agent.run("go")

    assert sum(1 for m in result.messages if m.role == "system") == 1
    assert result.messages[0].role == "system"


@pytest.mark.asyncio
async def test_supplied_history_is_preserved(echo_registry: ToolRegistry) -> None:
    history = [
        Message.system("custom system prompt"),
        Message.user("earlier question"),
        Message.assistant("earlier answer"),
    ]
    agent = Agent(MockProvider(script=["follow-up answer"]), echo_registry, AgentConfig(stream=False))

    result = await agent.run("follow-up", history=history)

    # Our own system prompt must not be added on top of the caller's.
    assert sum(1 for m in result.messages if m.role == "system") == 1
    assert result.messages[0].content == "custom system prompt"
    assert any(m.content == "earlier question" for m in result.messages)


@pytest.mark.asyncio
async def test_run_id_is_stable_and_propagated(echo_registry: ToolRegistry) -> None:
    events: list[Event] = []
    agent = Agent(
        MockProvider(script=["ok"]), echo_registry, AgentConfig(stream=False), on_event=events.append
    )
    result = await agent.run("go", run_id="run_fixed")

    assert result.run_id == "run_fixed"
    assert all(e.run_id == "run_fixed" for e in events)


# --------------------------------------------------------------------------- #
# usage accounting
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_usage_accumulates_across_steps(echo_registry: ToolRegistry) -> None:
    provider = MockProvider(script=[[("echo", {"text": "a"})], [("echo", {"text": "b"})], "done"])
    result = await Agent(provider, echo_registry, AgentConfig(stream=False)).run("go")

    assert result.steps == 3
    assert result.usage.prompt_tokens > 0
    assert result.usage.completion_tokens > 0
    assert result.usage.total_tokens == (
        result.usage.prompt_tokens + result.usage.completion_tokens
    )


@pytest.mark.asyncio
async def test_elapsed_is_measured(echo_registry: ToolRegistry) -> None:
    provider = MockProvider(script=["ok"], latency_ms=30)
    result = await Agent(provider, echo_registry, AgentConfig(stream=False)).run("go")

    assert result.elapsed_ms >= 30
