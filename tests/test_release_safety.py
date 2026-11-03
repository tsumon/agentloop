"""Offline release regressions for fail-closed boundaries and recovery."""
import asyncio
import json
from datetime import datetime, timezone

import httpx
import pytest

from agentloop import Agent, AgentConfig, MockProvider, SandboxConfig, ToolCall
from agentloop.domains.retail import RetailStore, build_retail_registry
from agentloop.server import ApprovalBroker, create_app
from agentloop.storage import RunStore
from agentloop.tools.builtins import build_default_registry


def test_invalid_approval_mode_fails_closed():
    with pytest.raises(ValueError, match="approval_mode"):
        AgentConfig(approval_mode="alway")


@pytest.mark.parametrize("budget", [0, -1, float("inf"), float("nan")])
def test_invalid_deadline(budget):
    with pytest.raises(ValueError):
        AgentConfig(max_wall_clock_s=budget)


async def test_deadline_cancels_hung_provider():
    provider = MockProvider()
    cancelled = asyncio.Event()

    async def hang(*args, **kwargs):
        try:
            await asyncio.sleep(20)
        finally:
            cancelled.set()

    provider.complete = hang
    result = await Agent(provider, config=AgentConfig(stream=False, max_wall_clock_s=0.02)).run("hello")
    assert result.stop_reason == "timeout"
    assert cancelled.is_set()
    assert result.elapsed_ms < 1000


async def test_approval_first_decision_wins():
    store = RunStore()
    broker = ApprovalBroker(store=store)
    task = asyncio.create_task(broker.waiter("run")(ToolCall(id="one", name="write_file", arguments={})))
    await asyncio.sleep(0)
    assert broker.resolve("run", "one", False)
    assert not broker.resolve("run", "one", True)
    assert await task is False
    assert store.db.execute("SELECT status FROM approvals").fetchone()[0] == "denied"
    store.close()


def test_restart_marks_pending_expired_without_replay(tmp_path):
    path = tmp_path / "runs.db"
    store = RunStore(path)
    store.start("run", "test")
    store.approval("run", "call", "pending")
    store.append("run", {"type": "guard", "data": {"guard": "approval_required"}})
    store.close()
    recovered = RunStore(path)
    saved = recovered.get("run")
    assert saved["status"] == "interrupted"
    assert saved["approvals"] == [{"call_id": "call", "status": "expired"}]
    assert len(saved["events"]) == 1
    recovered.close()


def test_database_has_one_owner(tmp_path):
    path = tmp_path / "runs.db"
    store = RunStore(path)
    with pytest.raises(RuntimeError, match="already owned"):
        RunStore(path)
    store.close()
    reopened = RunStore(path)
    reopened.close()


async def test_auth_empty_tools_replay_and_saved_history(tmp_path):
    app = create_app(sandbox=SandboxConfig(root=tmp_path, allow_network=False, allow_python=False),
                     database=tmp_path / "runs.db", api_token="test-only-token")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.get("/api/runs")).status_code == 401
        client.headers["Authorization"] = "Bearer test-only-token"
        assert (await client.post("/api/run", json={"task": "test", "provider": "replay:/etc/passwd"})).status_code == 400
        response = await client.post("/api/run", json={"task": "hello", "provider": "mock", "tools": []})
        assert response.status_code == 200
        meta = json.loads(response.text.split("data: ", 1)[1].split("\n", 1)[0])
        assert meta["tools"] == []
        record = (await client.get("/api/runs/" + meta["run_id"])).json()
        assert record["status"] != "running"
        assert record["events"][-1]["event"]["type"] == "run_end"
    app.state.store.close()


async def test_timeout_approval_is_durably_expired():
    store = RunStore()
    broker = ApprovalBroker(timeout=0.01, store=store)
    assert not await broker.waiter("run")(ToolCall(id="call", name="write_file", arguments={}))
    assert store.db.execute("SELECT status FROM approvals").fetchone()[0] == "expired"
    assert not broker.resolve("run", "call", True)
    store.close()


async def test_http_redirect_never_followed(monkeypatch):
    import agentloop.tools.builtins as builtins
    monkeypatch.setattr(builtins, "assert_url_allowed", lambda *_: None)
    original = httpx.AsyncClient
    seen = []

    def handler(request):
        seen.append(str(request.url))
        return httpx.Response(302, headers={"Location": "http://127.0.0.1/private"})

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(handler), **kw))
    registry = build_default_registry(SandboxConfig(allow_network=True, allow_python=False))
    result = await registry.execute(ToolCall(id="http", name="http_get", arguments={"url": "https://public.example"}))
    assert not result.ok
    assert len(seen) == 1
    assert "redirect" in result.error


async def test_refund_conflicting_key_and_concurrency():
    store = RetailStore(now=datetime(2026, 8, 31, 12, tzinfo=timezone.utc))
    registry, _ = build_retail_registry(store)
    args = {"order_id": "SO-1002", "skus": "EL-KBD-07", "reason": "changed_mind",
            "amount": "337.50", "idempotency_key": "same"}
    results = await asyncio.gather(*[registry.execute(ToolCall(id=str(i), name="issue_refund", arguments=args)) for i in range(12)])
    assert all(r.ok for r in results), [r.error for r in results]
    assert len(store.orders["SO-1002"]["refunds"]) == 1
    conflict = await registry.execute(ToolCall(id="conflict", name="issue_refund", arguments={**args, "amount": "1.00"}))
    assert not conflict.ok
    assert "conflicts" in conflict.error


async def test_compressed_http_body_is_decoded_once(monkeypatch):
    import gzip
    import agentloop.tools.builtins as builtins
    monkeypatch.setattr(builtins, "assert_url_allowed", lambda *_: None)
    original = httpx.AsyncClient
    def handler(request):
        return httpx.Response(200, content=gzip.compress(b"hello compressed world"),
                              headers={"Content-Encoding": "gzip", "Content-Type": "text/plain"})
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(handler), **kw))
    registry = build_default_registry(SandboxConfig(allow_network=True, allow_python=False))
    result = await registry.execute(ToolCall(id="http", name="http_get", arguments={"url": "https://public.example"}))
    assert result.ok, result.error
    assert "hello compressed world" in result.content


async def test_approval_wait_obeys_run_deadline(tmp_path):
    from agentloop import Message
    registry = build_default_registry(SandboxConfig(root=tmp_path, allow_network=False, allow_python=False))
    provider = MockProvider()
    provider._next_message = lambda *_: Message.assistant(tool_calls=[ToolCall(id="write", name="write_file", arguments={"path": "never.txt", "content": "no"})])
    store = RunStore()
    broker = ApprovalBroker(timeout=20, store=store)
    result = await Agent(provider, registry, AgentConfig(stream=False, approval_mode="always", max_wall_clock_s=0.02), approval=broker.waiter("deadline")).run("write", run_id="deadline")
    assert broker.pending_count() == 0
    assert store.db.execute("SELECT status FROM approvals").fetchone()[0] == "expired"
    store.close()
    assert result.stop_reason == "timeout"
    assert not (tmp_path / "never.txt").exists()
    assert result.messages[-1].role == "tool"


async def test_duplicate_call_ids_do_not_execute(tmp_path):
    from agentloop import Message
    registry = build_default_registry(SandboxConfig(root=tmp_path, allow_network=False, allow_python=False))
    call = ToolCall(id="same", name="write_file", arguments={"path": "never.txt", "content": "no"})
    provider = MockProvider()
    provider._next_message = lambda *_: Message.assistant(tool_calls=[call, call])
    result = await Agent(provider, registry, AgentConfig(stream=False)).run("write")
    assert result.stop_reason == "error"
    assert "duplicate" in result.error
    assert not (tmp_path / "never.txt").exists()


def test_database_permissions_are_private(tmp_path):
    import stat
    path = tmp_path / "history.db"
    store = RunStore(path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    store.close()


async def test_server_closes_provider(monkeypatch):
    import agentloop.server as server
    provider = MockProvider()
    closed = asyncio.Event()
    async def close():
        closed.set()
    provider.aclose = close
    monkeypatch.setattr(server, "build_provider", lambda _: provider)
    app = create_app(sandbox=SandboxConfig(allow_python=False, allow_network=False), with_retail=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.post("/api/run", json={"task": "hi"})).status_code == 200
    assert closed.is_set()
    app.state.store.close()


async def test_different_keys_cannot_refund_same_unit_twice():
    store = RetailStore(now=datetime(2026, 8, 31, 12, tzinfo=timezone.utc))
    registry, _ = build_retail_registry(store)
    args = {"order_id": "SO-1002", "skus": "EL-MOUSE-02", "reason": "defective",
            "amount": "125.00", "idempotency_key": "first"}
    first = await registry.execute(ToolCall(id="one", name="issue_refund", arguments=args))
    second = await registry.execute(ToolCall(id="two", name="issue_refund", arguments={**args, "idempotency_key": "second"}))
    assert first.ok, first.error
    assert not second.ok
    assert "unreturned" in second.error
    assert len(store.orders["SO-1002"]["refunds"]) == 1
