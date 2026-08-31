"""服务端测试。

这里值得钉死的就两件事，它们都很容易写错，而且靠手点界面**根本发现不了**：

* **流一定会收尾。** 一个永远等不到 `done` 的客户端，会顶着转圈一直挂在那儿。
  所有出口——成功、崩溃、断连——都必须把流关掉。
* **审批是真的把这次运行 park 住了。** 审批这座桥横跨两个 HTTP 请求，所以这里
  出 bug，长相就是「危险工具不问一声就执行了」——而这恰恰是这个功能存在的理由。

全部跑在 `MockProvider` 上，所以整套测试不需要 key，也不需要网络。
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
# 辅助函数
# --------------------------------------------------------------------------- #


def parse_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    """把一段 SSE body 解成 `(event, data)` 对。

    对空行分帧**故意**卡得很死：少了终止符的帧是 SSE 最经典的 bug，这里要是写个
    宽容的 parser，正好把它盖住。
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
    """一个工具被锁在临时目录里的 app，审批超时也调得很短。

    短超时是有讲究的：默认是两分钟，而一个要等两分钟才能证明「超时即拒绝」这条
    路径的测试，没人会跑。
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
# 自省接口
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
    """没有凭据的时候，界面上那个标签必须显示 mock，而不是某个根本连不上的厂商。

    这就是把 `clone && run` 那句承诺写成了一个测试。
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
    # fixture 里把网络和 python 关掉了；这个端点必须反映当前生效的沙箱，而不是
    # 内置工具的完整清单。
    assert body["sandbox"]["allow_network"] is False
    # `Tool.schema()` 是中立形状——{name, description, parameters}。把它包成某个
    # provider 的线上格式是 provider 自己的活儿，所以 JSON Schema 在下一层的
    # `parameters` 里。
    for t in body["tools"]:
        assert t["schema"]["name"] == t["name"]
        assert t["schema"]["parameters"]["type"] == "object"
        assert "properties" in t["schema"]["parameters"]


# --------------------------------------------------------------------------- #
# 运行流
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

    # `meta` 里的 run id 必须和事件里的一致，否则客户端没法把一次审批送回正确的
    # 那次运行。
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
    """客户端要 10_000 步，拿到的是上限，不是它要的那个数。"""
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
    """provider 崩了，流照样是收好口的。

    没有这一条，界面就一直转圈——**这比报个错还糟，因为它看起来像 agent 正在思考。**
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
# 审批
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_approval_broker_denies_on_timeout() -> None:
    """没人回应，那这次调用就是拒绝。

    超时按同意处理的话，一个没人看着的浏览器标签页就能批准一次破坏性调用，
    审批模式存在的意义就整个没了。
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
    # 先让 waiter 注册上再去回答；resolve 一个还没注册的调用会返回 False，
    # 那这个测试就会因为错误的原因通过。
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
    """一次被取消的运行，不许把某个协程永远 park 在一个 event 上。"""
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
    """端到端：没人应答时，`approval_mode=dangerous` 会把一次写入拦下来。

    交回给模型的那条观察必须写明「被拒绝了」，这样它才能重新规划，而不是默认
    写入已经成功。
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

    # 而且这次写入必须是真的没发生。
    assert not (app.state.sandbox.root / "secret.txt").exists()


# --------------------------------------------------------------------------- #
# 编码
# --------------------------------------------------------------------------- #


def test_sse_framing_survives_newlines_and_unicode() -> None:
    """payload 里的裸换行会把 SSE 分帧搞坏；靠 JSON 转义救回来。"""
    frame = sse("llm_delta", {"text": "line one\nline two 中文"})

    assert frame.endswith("\n\n")
    # 一共三个换行：一个收尾 `event:` 那行，另外两个在 `data:` 之后把整帧终止掉。
    # 多出来一个就说明 payload 漏了个裸换行，客户端会看到一个被截断的帧，后面
    # 跟着一堆垃圾。
    assert frame.count("\n") == 3
    assert "中文" in frame  # ensure_ascii=False，在 devtools 里还能读

    (name, data), = parse_sse(frame)
    assert name == "llm_delta"
    assert data["text"] == "line one\nline two 中文"


# --------------------------------------------------------------------------- #
# 入口一致性
# --------------------------------------------------------------------------- #


def test_cli_and_server_expose_the_same_tools(tmp_path: Path) -> None:
    """两个入口必须给出同一套工具。

    这条一度不成立：零售包只接进了 HTTP 服务，`agentloop run "订单 SO-1002 ..."`
    却拿不到任何零售工具。**同一个仓库、两个入口、两种答案**，是最难自查的那类
    不一致——两边分别测都是过的。
    """
    import argparse

    from agentloop.cli import _registry_from_args

    args = argparse.Namespace(
        workspace=str(tmp_path), no_files=False, no_write=False,
        no_network=False, no_python=False, no_retail=False,
    )
    cli_tools = set(_registry_from_args(args).names())

    app = create_app(
        sandbox=SandboxConfig(root=tmp_path, allow_network=True, allow_python=True)
    )
    server_tools = set(app.state.registry.names())

    assert cli_tools == server_tools
    # 而且退款工具确实在里面——空集合两边也相等，那样这个断言就白写了。
    assert "issue_refund" in cli_tools


def test_no_retail_leaves_only_the_generic_tools(tmp_path: Path) -> None:
    import argparse

    from agentloop.cli import _registry_from_args

    args = argparse.Namespace(
        workspace=str(tmp_path), no_files=False, no_write=False,
        no_network=False, no_python=False, no_retail=True,
    )
    names = set(_registry_from_args(args).names())

    assert "issue_refund" not in names
    assert "calculator" in names
