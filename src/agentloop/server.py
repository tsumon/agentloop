"""HTTP 层：一个把运行过程流式推出去的 SSE 端点，外加刚好够界面自我说明的内省
接口。

这里值得辩护的设计决定是：服务端**不持有**任何 Agent 逻辑。它只是建一个 `Agent`、
把 `Event` 转发到线上、再把 HTTP 断连翻译成 task 取消。所有护栏、预算和重试都住在
`loop.py` 里——这正是 CLI、测试套件和这个服务端行为完全一致的原因。

三件容易做错、这里刻意处理过的事：

* **断连必须取消运行。** 否则用户一关标签页，就留下一次模型调用在那儿烧 token，
  而答案已经没人看了。真正执行取消的是 `run_stream` 里「消费者放弃」的那条分支；
  我们要做的只是真的停止迭代，而 `await request.is_disconnected()` 让我们能察觉
  到这件事。

* **在单向流上做审批。** SSE 只能服务端推给客户端，所以一次 `dangerous` 工具调用
  没办法在同一条连接上被批准。运行会 park 在一个 `asyncio.Event` 上，客户端通过
  另一个按 run id 索引的 POST 来回答。这也是待审批项存在进程本地的注册表里、
  而不是塞进流里的原因。

* **请求体里的东西一概不信。** 预算在服务端夹紧。一个公开部署的 demo，不该让调用
  方设 `max_steps=10000`。
"""

from __future__ import annotations

import asyncio
import json
import os
import hmac
from contextlib import asynccontextmanager, aclosing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .errors import ProviderNotConfigured
from .loop import Agent, AgentConfig, run_stream
from .prompts import PROMPT_VERSION
from .providers.factory import available_providers, build_provider, describe_active
from .tools.builtins import SandboxConfig, build_default_registry
from .types import Event, ToolCall
from .storage import RunStore

# --------------------------------------------------------------------------- #
# 上限
# --------------------------------------------------------------------------- #

#: 客户端要什么都先过这几道硬上限。一个公开的 demo 等于明着邀请别人花你的钱，
#: 所以这些值不接受按请求协商——只能往下调。
MAX_STEPS_CEILING = 24
MAX_TOKENS_CEILING = 200_000
MAX_WALL_CLOCK_CEILING = 600.0
MAX_TASK_CHARS = 4_000


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


# --------------------------------------------------------------------------- #
# 请求/响应模型
# --------------------------------------------------------------------------- #


class RunRequest(BaseModel):
    task: str = Field(..., min_length=1, max_length=MAX_TASK_CHARS)
    provider: Optional[str] = Field(
        None,
        description="Provider spec like 'deepseek:deepseek-chat'. Omit to auto-detect.",
    )
    tools: Optional[list[str]] = Field(
        None, description="Restrict to these tool names. Omit for all."
    )
    max_steps: int = 12
    max_tokens_total: int = 120_000
    max_wall_clock_s: float = 300.0
    temperature: float = 0.0
    approval_mode: str = Field("never", pattern="^(never|dangerous|always)$")
    stream: bool = True

    def to_config(self) -> AgentConfig:
        return AgentConfig(
            max_steps=int(_clamp(self.max_steps, 1, MAX_STEPS_CEILING)),
            max_tokens_total=int(_clamp(self.max_tokens_total, 1_000, MAX_TOKENS_CEILING)),
            max_wall_clock_s=_clamp(self.max_wall_clock_s, 5.0, MAX_WALL_CLOCK_CEILING),
            temperature=_clamp(self.temperature, 0.0, 2.0),
            approval_mode=self.approval_mode,
            stream=self.stream,
        )


class ApprovalDecision(BaseModel):
    call_id: str
    approved: bool


# --------------------------------------------------------------------------- #
# 审批桥接
# --------------------------------------------------------------------------- #


@dataclass
class _PendingApproval:
    call: ToolCall
    event: asyncio.Event = field(default_factory=asyncio.Event)
    approved: bool = False


class ApprovalBroker:
    """把一次运行 park 住，直到有人回答，或者超时替他拒绝。

    等待协程只属于当前进程；可选存储记录审批决定以供审计。重启后未完成的
    审批会过期，不恢复执行，也不会把历史上的批准用于新的调用。
    """

    def __init__(self, timeout: float = 120.0, store: RunStore | None = None) -> None:
        self.timeout = timeout
        self.store = store
        self._pending: dict[str, dict[str, _PendingApproval]] = {}

    def waiter(self, run_id: str) -> Any:
        """造出 Agent 将要 await 的那个 `ApprovalFn`。"""

        async def ask(call: ToolCall) -> bool:
            slot = _PendingApproval(call)
            self._pending.setdefault(run_id, {})[call.id] = slot
            if self.store:
                self.store.approval(run_id, call.id, "pending")
            try:
                await asyncio.wait_for(slot.event.wait(), timeout=self.timeout)
            except asyncio.TimeoutError:
                # 超时按拒绝处理。反过来（超时算批准）意味着一个没人看着的
                # 浏览器标签页就能授权一次破坏性调用，而这恰恰是审批模式存在
                # 的目的。
                return False
            finally:
                self._pending.get(run_id, {}).pop(call.id, None)
                if self.store and not slot.event.is_set():
                    self.store.approval(run_id, call.id, "expired")
            return slot.approved

        return ask

    def resolve(self, run_id: str, call_id: str, approved: bool) -> bool:
        slot = self._pending.get(run_id, {}).get(call_id)
        if slot is None or slot.event.is_set():
            return False
        if self.store:
            self.store.approval(run_id, call_id, "approved" if approved else "denied")
        slot.approved = approved
        slot.event.set()
        return True

    def forget(self, run_id: str) -> None:
        """运行结束时把所有等待者放掉，免得一次被取消的运行漏出一个协程，
        永远 park 在一个再也不会有人 set 的 event 上。"""
        for slot in self._pending.pop(run_id, {}).values():
            slot.approved = False
            slot.event.set()

    def pending_count(self) -> int:
        return sum(len(v) for v in self._pending.values())


# --------------------------------------------------------------------------- #
# SSE 编码
# --------------------------------------------------------------------------- #


def sse(event: str, data: dict[str, Any]) -> str:
    """编码一个 SSE 帧。

    `json.dumps` 带 `ensure_ascii=False`，非 ASCII 字符在 devtools 里能直接看懂；
    SSE 规范本来就是 UTF-8，所以这样是安全的。payload 里的换行会破坏分帧，但 JSON
    会把它转义掉——这也是即使再琐碎的事件、body 也一律用 JSON 的另一个理由。
    """
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


# --------------------------------------------------------------------------- #
# app
# --------------------------------------------------------------------------- #


def build_sandbox() -> SandboxConfig:
    """从环境变量里读出给工具用的沙箱配置。

    默认是进程旁边那个 `workspace/` 目录，用到的时候才创建。把
    `AGENTLOOP_WORKSPACE=` 设成空值会彻底关掉文件类工具——如果这东西暴露在公网
    上，你要的就是这个。
    """
    raw = os.getenv("AGENTLOOP_WORKSPACE", "workspace")
    root: Optional[Path]
    if raw.strip() == "":
        root = None
    else:
        root = Path(raw).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)

    return SandboxConfig(
        root=root,
        allow_write=os.getenv("AGENTLOOP_ALLOW_WRITE", "1") != "0",
        allow_network=os.getenv("AGENTLOOP_ALLOW_NETWORK", "0") != "0",
        allow_python=os.getenv("AGENTLOOP_ALLOW_PYTHON", "0") != "0",
    )


def create_app(
    *,
    sandbox: SandboxConfig | None = None,
    approval_timeout: float = 120.0,
    with_retail: bool | None = None,
    database: str | Path | None = None,
    api_token: str | None = None,
) -> FastAPI:
    store = RunStore(database if database is not None else os.getenv("AGENTLOOP_DATABASE", ":memory:"))
    token = api_token if api_token is not None else os.getenv("AGENTLOOP_API_TOKEN", "")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        store.close()

    app = FastAPI(
        lifespan=lifespan,
        title="agentloop",
        version=__version__,
        description="A hand-written agent loop with an observable event stream.",
    )

    cfg = sandbox or build_sandbox()
    registry = build_default_registry(cfg)
    broker = ApprovalBroker(timeout=approval_timeout, store=store)

    # 售后工具包和通用工具挂在一起，因为这个场景才是控制台真正的用途——没有它，
    # 示例 prompt 里提到的那些订单，服务端根本没听说过。
    #
    # 整个进程共用一个 store，而不是每次运行一个：这次对话里退掉的款，下次对话
    # 里必须还在，否则「防重复退款」那道护栏就没东西可防了。这也意味着这个 demo
    # 是有状态的，会随着大家玩而慢慢漂移；重启服务端就重置了。
    retail_store = None
    if with_retail is None:
        with_retail = os.getenv("AGENTLOOP_RETAIL", "1") != "0"
    if with_retail:
        from .domains.retail import RetailStore, build_retail_registry

        retail_store = RetailStore(now=datetime(2026, 8, 31, 12, tzinfo=timezone.utc))
        registry, retail_store = build_retail_registry(retail_store, registry=registry)

    app.state.store = store

    @app.middleware("http")
    async def authenticate(request: Request, call_next):
        if token and request.url.path.startswith("/api/"):
            supplied = request.headers.get("authorization", "")
            if not hmac.compare_digest(supplied.encode(), ("Bearer " + token).encode()):
                return JSONResponse({"detail": "authentication required"}, status_code=401)
        return await call_next(request)

    @app.get("/api/runs")
    async def recent_runs() -> dict[str, Any]:
        return {"runs": store.recent()}

    @app.get("/api/runs/{run_id}")
    async def saved_run(run_id: str) -> dict[str, Any]:
        saved = store.get(run_id)
        if saved is None:
            raise HTTPException(status_code=404, detail="run not found")
        return saved

    app.state.sandbox = cfg
    app.state.registry = registry
    app.state.broker = broker
    app.state.retail = retail_store

    # -- 内省 --------------------------------------------------------------- #

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "ok": True,
            "version": __version__,
            "prompt_version": PROMPT_VERSION,
            "pending_approvals": broker.pending_count(),
        }

    @app.get("/api/providers")
    async def providers() -> dict[str, Any]:
        """界面上那个 provider 徽标显示的内容。

        `active` 是真的把 provider 建出来之后报的，所以徽标反映的就是运行时会走
        的同一套解析结果，而不是另外再猜一遍。
        """
        active = describe_active(build_provider())
        return {"active": active, "available": available_providers()}

    @app.get("/api/tools")
    async def tools() -> dict[str, Any]:
        return {
            "sandbox": {
                "root": str(cfg.root) if cfg.root else None,
                "allow_write": cfg.allow_write,
                "allow_network": cfg.allow_network,
                "allow_python": cfg.allow_python,
            },
            "tools": [
                {
                    "name": t.name,
                    "description": t.description,
                    "dangerous": t.dangerous,
                    "reads_external": t.reads_external,
                    "risk": t.risk,
                    "timeout": t.timeout,
                    "schema": t.schema(),
                }
                for t in registry.all()
            ],
        }

    # -- 运行流 ------------------------------------------------------------- #

    @app.post("/api/run")
    async def run(req: RunRequest, request: Request) -> StreamingResponse:
        if req.provider and req.provider.strip().lower().startswith("replay"):
            raise HTTPException(status_code=400, detail="replay providers are CLI-only")
        try:
            provider = build_provider(req.provider)
        except ProviderNotConfigured as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        tool_registry = registry
        if req.tools is not None:
            unknown = [n for n in req.tools if n not in registry]
            if unknown:
                await provider.aclose()
                raise HTTPException(
                    status_code=400, detail=f"unknown tools: {', '.join(unknown)}"
                )
            tool_registry = registry.subset(req.tools)

        config = req.to_config()
        run_id = f"run_{os.urandom(6).hex()}"
        agent = Agent(
            provider,
            tool_registry,
            config,
            approval=broker.waiter(run_id),
        )

        async def body() -> AsyncIterator[str]:
            store.start(run_id, req.task)
            # 在循环开始之前就发出去，这样客户端不用等第一次模型调用就能把头部
            # （provider、模型、run id）渲染出来。
            yield sse(
                "meta",
                {
                    "run_id": run_id,
                    "provider": describe_active(provider),
                    "tools": tool_registry.names(),
                    "config": config.to_dict(),
                    "prompt_version": PROMPT_VERSION,
                },
            )
            try:
                async with aclosing(run_stream(agent, req.task, run_id=run_id)) as events:
                    async for ev in events:
                        if await request.is_disconnected():
                            # 在这里 return 会退出 `async for`，从而触发 run_stream
                            # 里「消费者放弃」的那条分支，把底下这次运行取消掉。
                            # 不这么做，就会留一次模型调用继续为一个早就走人的客户端
                            # 烧 token。
                            return
                        store.append(run_id, ev.to_dict())
                        yield sse(ev.type, ev.to_dict())
            except Exception as exc:  # noqa: BLE001
                # `Agent.run` 不会抛异常，所以走到这里说明是桥接层或者编码器坏
                # 了。要告诉客户端，而不是默默把流关掉：一条被截断的 SSE 流看上
                # 去跟挂死一模一样。
                yield sse(
                    "error",
                    {"type": "error", "data": {"error": f"{type(exc).__name__}: {exc}", "fatal": True}},
                )
            finally:
                broker.forget(run_id)
                store.interrupt(run_id)
                await provider.aclose()
            yield sse("done", {"run_id": run_id})

        return StreamingResponse(
            body(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                # nginx 默认会缓冲 SSE，那会让一个流式 demo 看起来像个慢吞吞的
                # 非流式 demo。
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            },
        )

    @app.post("/api/approve/{run_id}")
    async def approve(run_id: str, decision: ApprovalDecision) -> JSONResponse:
        ok = broker.resolve(run_id, decision.call_id, decision.approved)
        if not ok:
            raise HTTPException(
                status_code=404,
                detail="no pending approval for that run and call id (it may have timed out)",
            )
        return JSONResponse({"ok": True})

    # -- 静态界面 ----------------------------------------------------------- #

    web_dir = Path(__file__).parent / "web"
    if web_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

        @app.get("/")
        async def index() -> FileResponse:
            return FileResponse(str(web_dir / "index.html"))

    return app


# Use `uvicorn agentloop.server:create_app --factory` to avoid import-time state.
