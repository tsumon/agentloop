"""Server tests.

The two things worth pinning down here are the ones that are easy to get wrong
and impossible to notice by clicking around:

* **The stream always terminates.** A client that never sees `done` hangs
  forever with a spinner. Every exit path — success, crash, disconnect — has to
  close the stream.
* **Approval actually parks the run.** The approval bridge spans two HTTP
  requests, so a bug here looks like "dangerous tools run without asking",
  which is precisely the failure the feature exists to prevent.

All of it runs against `MockProvider`, so the suite needs no key and no network.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from agentloop import Message, MockProvider, SandboxConfig, ToolCall
from agentloop.server import ApprovalBroker, create_app, sse


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def parse_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    """Decode an SSE body into `(event, data)` pairs.

    Deliberately strict about the blank-line framing: a frame that is missing its
    terminator is the classic SSE bug, and a lenient parser here would hide it.
    """
    out: list[tuple[str, dict[str, Any]]] = []
    for block in text.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        name = ""
        payload = ""
        for line in block.split("\n"):
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                payload = line[6:]
        out.append((name, json.loads(payload) if payload else {}))
    return out


@pytest.fixture
def app(tmp_path: Path):
    """An app whose tools are locked to a temp dir, with a short approval timeout.

    The short timeout matters: the default is two minutes, and a test that waits
    that long to prove the deny-on-timeout path is a test nobody runs.
    """
    return create_app(
        sandbox=SandboxConfig(
            root=tmp_path,
            allow_network=False,
            allow_python=False,
        ),
        approval_timeout=0.4,
    )


@pytest.fixture
def client(app):
    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(transport=transport, base_url="http://test")


# --------------------------------------------------------------------------- #
# introspection
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_health(client: httpx.AsyncClient) -> None:
    async with client:
        r = await client.get("/api/health")

    assert r.status_code == 200
    assert r.json()["ok"] is True
    assert r.json()["pending_approvals"] == 0


@pytest.mark.asyncio
async def test_providers_reports_mock_when_no_key(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no credentials the badge must say mock, not an unreachable vendor.

    This is the `clone && run` promise expressed as a test.
    """
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "DEEPSEEK_API_KEY",
                "MOONSHOT_API_KEY", "ZHIPU_API_KEY", "GROQ_API_KEY",
                "OPENROUTER_API_KEY", "TOGETHER_API_KEY", "AGENTLOOP_PROVIDER"):
        monkeypatch.delenv(key, raising=False)

    async with client:
        r = await client.get("/api/providers")

    body = r.json()
    assert body["active"]["is_mock"] is True
    assert any(p["id"] == "mock" for p in body["available"])


@pytest.mark.asyncio
async def test_tools_endpoint_exposes_schemas(client: httpx.AsyncClient) -> None:
    async with client:
        r = await client.get("/api/tools")

    body = r.json()
    names = {t["name"] for t in body["tools"]}
    assert "calculator" in names
    # Network and python were disabled in the fixture; the endpoint must reflect
    # the live sandbox rather than the full built-in list.
    assert body["sandbox"]["allow_network"] is False
    # `Tool.schema()` is the neutral shape — {name, description, parameters}.
    # Wrapping it into a provider's wire format is the provider's job, so the
    # JSON Schema lives one level down under `parameters`.
    for t in body["tools"]:
        assert t["schema"]["name"] == t["name"]
        assert t["schema"]["parameters"]["type"] == "object"
        assert "properties" in t["schema"]["parameters"]


# --------------------------------------------------------------------------- #
# the run stream
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_run_streams_meta_then_events_then_done(client: httpx.AsyncClient) -> None:
    async with client:
        r = await client.post(
            "/api/run",
            json={"task": "what is 2+2", "provider": "mock", "stream": False},
        )
        body = r.text

    frames = parse_sse(body)
    names = [n for n, _ in frames]

    assert names[0] == "meta"
    assert names[-1] == "done"
    assert "run_start" in names
    assert "run_end" in names

    meta = frames[0][1]
    assert meta["provider"]["is_mock"] is True
    assert meta["run_id"].startswith("run_")

    # The run id in `meta` must match the one in the events, otherwise the
    # client cannot address an approval back to the right run.
    run_end = next(d for n, d in frames if n == "run_end")
    assert run_end["run_id"] == meta["run_id"]


@pytest.mark.asyncio
async def test_unknown_tool_is_rejected(client: httpx.AsyncClient) -> None:
    async with client:
        r = await client.post(
            "/api/run",
            json={"task": "go", "provider": "mock", "tools": ["calculator", "nope"]},
        )

    assert r.status_code == 400
    assert "nope" in r.json()["detail"]


@pytest.mark.asyncio
async def test_budgets_are_clamped_server_side(client: httpx.AsyncClient) -> None:
    """A client asking for 10_000 steps gets the ceiling, not the ask."""
    async with client:
        r = await client.post(
            "/api/run",
            json={"task": "go", "provider": "mock", "max_steps": 10_000, "stream": False},
        )

    meta = parse_sse(r.text)[0][1]
    assert meta["config"]["max_steps"] < 10_000


@pytest.mark.asyncio
async def test_stream_terminates_even_when_the_run_fails(
    client: httpx.AsyncClient, app
) -> None:
    """A crashing provider still yields a closed stream.

    Without this, the UI shows a spinner forever — a worse failure than an error
    message, because it looks like the agent is thinking.
    """
    import agentloop.server as server_mod

    class Exploding(MockProvider):
        async def complete(self, *a, **k):  # type: ignore[no-untyped-def]
            raise ValueError("provider exploded")

        async def complete_streaming(self, *a, **k):  # type: ignore[no-untyped-def]
            raise ValueError("provider exploded")

    original = server_mod.build_provider
    server_mod.build_provider = lambda *a, **k: Exploding()  # type: ignore[assignment]
    try:
        async with client:
            r = await client.post(
                "/api/run", json={"task": "go", "provider": "mock", "stream": False}
            )
        frames = parse_sse(r.text)
    finally:
        server_mod.build_provider = original  # type: ignore[assignment]

    names = [n for n, _ in frames]
    assert names[-1] == "done"

    fatal = [d for n, d in frames if n == "error"]
    assert fatal, "a crashed run must surface an error frame"
    assert "provider exploded" in json.dumps(fatal)


# --------------------------------------------------------------------------- #
# approval
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_approval_broker_denies_on_timeout() -> None:
    """Nobody answers, so the call is denied.

    Approving on timeout would let an unattended browser tab authorise a
    destructive call, which defeats the entire point of approval mode.
    """
    broker = ApprovalBroker(timeout=0.05)
    ask = broker.waiter("run_x")

    approved = await ask(ToolCall(id="c1", name="write_file", arguments={}))

    assert approved is False
    assert broker.pending_count() == 0


@pytest.mark.asyncio
async def test_approval_broker_round_trip() -> None:
    broker = ApprovalBroker(timeout=5.0)
    ask = broker.waiter("run_y")
    call = ToolCall(id="c9", name="write_file", arguments={"path": "x"})

    waiting = asyncio.create_task(ask(call))
    # Let the waiter register before answering; resolving an unregistered call
    # returns False and the test would pass for the wrong reason.
    await asyncio.sleep(0.01)
    assert broker.pending_count() == 1

    assert broker.resolve("run_y", "c9", True) is True
    assert await waiting is True
    assert broker.pending_count() == 0


@pytest.mark.asyncio
async def test_approval_of_unknown_call_is_404(client: httpx.AsyncClient) -> None:
    async with client:
        r = await client.post(
            "/api/approve/run_nope", json={"call_id": "c1", "approved": True}
        )

    assert r.status_code == 404


@pytest.mark.asyncio
async def test_forget_releases_parked_waiters() -> None:
    """A cancelled run must not leave a coroutine parked on an event forever."""
    broker = ApprovalBroker(timeout=30.0)
    ask = broker.waiter("run_z")

    waiting = asyncio.create_task(ask(ToolCall(id="c1", name="write_file", arguments={})))
    await asyncio.sleep(0.01)

    broker.forget("run_z")

    assert await asyncio.wait_for(waiting, timeout=1.0) is False


@pytest.mark.asyncio
async def test_dangerous_tool_is_denied_without_approval(
    client: httpx.AsyncClient, app
) -> None:
    """End-to-end: `approval_mode=dangerous` blocks a write when nobody answers.

    The observation handed back to the model must say it was denied, so it can
    re-plan instead of assuming the write succeeded.
    """
    import agentloop.server as server_mod

    provider = MockProvider(
        script=[
            [("write_file", {"path": "secret.txt", "content": "hi"})],
            "I could not write the file.",
        ]
    )
    original = server_mod.build_provider
    server_mod.build_provider = lambda *a, **k: provider  # type: ignore[assignment]
    try:
        async with client:
            r = await client.post(
                "/api/run",
                json={
                    "task": "write a file",
                    "provider": "mock",
                    "approval_mode": "dangerous",
                    "stream": False,
                },
            )
        frames = parse_sse(r.text)
    finally:
        server_mod.build_provider = original  # type: ignore[assignment]

    guards = [d for n, d in frames if n == "guard"]
    assert any(g["data"].get("guard") == "denied" for g in guards), guards

    tool_ends = [d for n, d in frames if n == "tool_end"]
    assert tool_ends and tool_ends[0]["data"]["ok"] is False

    # And the write must genuinely not have happened.
    assert not (app.state.sandbox.root / "secret.txt").exists()


# --------------------------------------------------------------------------- #
# encoding
# --------------------------------------------------------------------------- #


def test_sse_framing_survives_newlines_and_unicode() -> None:
    """Raw newlines in a payload would break SSE framing; JSON escaping saves us."""
    frame = sse("llm_delta", {"text": "line one\nline two 中文"})

    assert frame.endswith("\n\n")
    # Three newlines total: one ending the `event:` line, then the two that
    # terminate the frame after `data:`. Any more means the payload leaked a raw
    # newline and the client would see a truncated frame followed by garbage.
    assert frame.count("\n") == 3
    assert "中文" in frame  # ensure_ascii=False keeps it readable in devtools

    (name, data), = parse_sse(frame)
    assert name == "llm_delta"
    assert data["text"] == "line one\nline two 中文"
