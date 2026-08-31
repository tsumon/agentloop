"""Agent 循环测试。

循环是这个项目里「能悄悄出错的方式」最多的一块，所以这里的测试基本都在测*不变量*，
而不是 happy path：

* 每次运行都恰好以一个具名的 `StopReason` 收尾——绝不允许「掉出去」就算完
* 每个 assistant tool_call 都恰好拿到一条 tool result，**每一条路径都是**，包括
  中止路径（否则这段历史对 provider 就是非法的）
* 工具失败是一条观察，不是异常
* 护栏会发事件，因为一条默默生效的护栏根本没法用

全部跑在 script 模式的 `MockProvider` 上：确定性、离线、不需要凭据。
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
# 辅助函数
# --------------------------------------------------------------------------- #


def collect(events: list[Event]):
    """按顺序取出事件类型——这里大部分断言关心的就是这个。"""
    return [e.type for e in events]


def guards_in(events: list[Event]) -> list[str]:
    return [e.data.get("guard") for e in events if e.type == "guard"]


def assert_history_valid(messages: list[Message]) -> None:
    """每个 assistant tool_call 都恰好对应一条 tool result。

    这条不变量一旦破了，provider 会在*下一轮*才返回 400——离真正的原因已经隔了一步，
    排查起来非常难受。所以值得在每个循环测试里都显式断言一遍。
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
    """模型一轮会发出好几个调用；结果必须按调用顺序回来。"""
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
    """四个 100ms 的 sleep 必须 ~100ms 跑完，不是 ~400ms。"""
    reg = ToolRegistry()

    @reg.tool
    async def slow(n: int) -> str:
        """睡 100ms。

        Args:
            n: 用不上，只是让每次调用签名不同，免得触发重复检测。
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
# 工具失败是观察，不是崩溃
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_tool_exception_becomes_an_observation(echo_registry: ToolRegistry) -> None:
    provider = MockProvider(script=[[("explode", {})], "recovered"])
    result = await Agent(provider, echo_registry).run("break it")

    assert result.stop_reason == "final_answer"
    assert result.tool_results[0].ok is False
    assert "boom" in result.tool_results[0].error
    # 模型看到了错误文本，于是有机会自己恢复。
    assert result.output == "recovered"
    assert_history_valid(result.messages)


@pytest.mark.asyncio
async def test_unknown_tool_becomes_an_observation(echo_registry: ToolRegistry) -> None:
    provider = MockProvider(script=[[("no_such_tool", {})], "fell back"])
    result = await Agent(provider, echo_registry).run("call a ghost")

    assert result.tool_results[0].ok is False
    assert "unknown tool" in result.tool_results[0].error
    # 错误消息里列出了*确实存在*的工具，模型可以据此自我纠正。
    assert "echo" in result.tool_results[0].error
    assert_history_valid(result.messages)


@pytest.mark.asyncio
async def test_bad_arguments_become_an_observation(echo_registry: ToolRegistry) -> None:
    provider = MockProvider(script=[[("echo", {"wrong_key": "x"})], "retried"])
    result = await Agent(provider, echo_registry).run("call it wrong")

    assert result.tool_results[0].ok is False
    assert_history_valid(result.messages)


# --------------------------------------------------------------------------- #
# 停止原因
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_max_steps_stops_the_run(echo_registry: ToolRegistry) -> None:
    """一个永远不停调工具的模型，必须由预算叫停。"""
    provider = MockProvider(
        # 每一轮参数都不同，这样重复检测*不会*触发，测的才真的是步数预算。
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
    # 提示在中止之前就发出去，给模型一次换路子的机会。
    assert "repeat_nudge" in guards_in(events)
    # 关键：哪怕走的是中止路径，历史对 provider 依然合法。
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
        """睡 120ms。

        Args:
            n: 变着值传，免得触发重复检测。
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
    """不可重试的失败以 stop_reason=error 呈现，而不是抛异常出来。"""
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
    """任何一次运行，都必须以声明过的那六种原因之一收尾。"""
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
# 重试
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_transient_failures_are_retried_and_recorded(
    echo_registry: ToolRegistry,
) -> None:
    """两次 429 之后成功：运行照样跑完，而且退避过程在追踪里看得见。"""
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
    # 重试必须出现在追踪里：悄悄重试等于没法调试。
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
    # API key 写错了，再问一遍也不会变对。
    assert guards_in(events).count("retry") == 0


# --------------------------------------------------------------------------- #
# 审批门控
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
    # 拒绝也是一条观察，所以模型可以另提一个方案。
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
    """`approval_mode="dangerous"` 不该为只读工具弹审批。"""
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
# 事件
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
    # 每个事件都带 run id，这样混在一起的日志能重新拆开。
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
    """可观测性不许把被观测的东西搞挂。"""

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
# 流式外观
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
    """意外崩溃要以一条 fatal error 事件呈现，而不是往外抛。

    `Agent.run` **故意**永不向外传播异常：Web 服务不该因为 provider 抽风就返回 500。
    界面依赖的契约是——流照样以 `run_end` 收尾，并且这次失败以一条带着异常文本的
    fatal `error` 事件暴露出来。这个测试把这一点钉死：**一条不收尾的流会让客户端
    永远挂在那儿**，那才是这里真正值得防的 bug。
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
    """如果坏的是桥本身，迭代器必须抛出来，而不是挂住。

    这跟上面那种情况要分清楚：运行*内部*的崩溃是数据；但把事件送出去的这套管道
    自己崩了，那是 agentloop 的 bug，这时候静悄悄返回一条短流只会把它藏起来。
    """
    agent = Agent(MockProvider(script=["ok"]), echo_registry, AgentConfig(stream=False))

    async def consume() -> None:
        async for ev in run_stream(agent, "go"):
            if ev.type == "step_start":
                raise RuntimeError("consumer blew up")

    with pytest.raises(RuntimeError, match="consumer blew up"):
        await consume()


# --------------------------------------------------------------------------- #
# 历史与续跑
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

    # 不能在调用方自己的 system prompt 之上再叠一条我们的。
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
# 用量记账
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
