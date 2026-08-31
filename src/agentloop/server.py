"""HTTP surface: one SSE endpoint that streams a run, plus enough introspection
for the UI to explain itself.

The design decision worth defending here is that the server owns *no* agent
logic. It builds an `Agent`, forwards `Event`s to the wire, and translates HTTP
disconnects into task cancellation. Every guard, budget and retry lives in
`loop.py`, which is why the CLI, the test suite and this server all observe
identical behaviour.

Three things that are easy to get wrong and are handled deliberately:

* **Disconnect must cancel the run.** Without it, a user closing the tab leaves a
  model call burning tokens with nobody to read the answer. `run_stream`'s
  consumer-abandoned path does the cancelling; we just have to actually stop
  iterating, which `await request.is_disconnected()` lets us detect.

* **Approval over a one-way stream.** SSE is server-to-client only, so a
  `dangerous` tool call cannot be approved on the same connection. The run parks
  on an `asyncio.Event` and the client answers via a separate POST keyed by
  run id. That is also why pending approvals are held in a process-local
  registry rather than passed through the stream.

* **Nothing is trusted from the request body.** Budgets are clamped server-side.
  A demo deployed publicly should not let a caller set `max_steps=10000`.
"""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass, field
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

# --------------------------------------------------------------------------- #
# limits
# --------------------------------------------------------------------------- #

#: Hard ceilings applied to anything a client asks for. A public demo is an open
#: invitation to spend someone else's money, so these are not negotiable per
#: request — only lowerable.
MAX_STEPS_CEILING = 24
MAX_TOKENS_CEILING = 200_000
MAX_WALL_CLOCK_CEILING = 600.0
MAX_TASK_CHARS = 4_000


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


# --------------------------------------------------------------------------- #
# request/response models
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
# approval bridge
# --------------------------------------------------------------------------- #


@dataclass
class _PendingApproval:
    call: ToolCall
    event: asyncio.Event = field(default_factory=asyncio.Event)
    approved: bool = False


class ApprovalBroker:
    """Parks a run until a human answers, or until the timeout denies for them.

    In-process and non-persistent on purpose. Surviving a restart would mean a
    durable store, and an approval that outlives the connection it belongs to is
    meaningless anyway — the run it was gating is already gone.
    """

    def __init__(self, timeout: float = 120.0) -> None:
        self.timeout = timeout
        self._pending: dict[str, dict[str, _PendingApproval]] = {}

    def waiter(self, run_id: str) -> Any:
        """Build the `ApprovalFn` the agent will await on."""

        async def ask(call: ToolCall) -> bool:
            slot = _PendingApproval(call)
            self._pending.setdefault(run_id, {})[call.id] = slot
            try:
                await asyncio.wait_for(slot.event.wait(), timeout=self.timeout)
            except asyncio.TimeoutError:
                # Deny on timeout. The alternative — approve — means an
                # unattended tab can authorise a destructive call, which is the
                # exact thing approval mode exists to prevent.
                return False
            finally:
                self._pending.get(run_id, {}).pop(call.id, None)
            return slot.approved

        return ask

    def resolve(self, run_id: str, call_id: str, approved: bool) -> bool:
        slot = self._pending.get(run_id, {}).get(call_id)
        if slot is None:
            return False
        slot.approved = approved
        slot.event.set()
        return True

    def forget(self, run_id: str) -> None:
        """Release any waiters when a run ends, so a cancelled run cannot leak
        a coroutine parked forever on an event nobody will set."""
        for slot in self._pending.pop(run_id, {}).values():
            slot.approved = False
            slot.event.set()

    def pending_count(self) -> int:
        return sum(len(v) for v in self._pending.values())


# --------------------------------------------------------------------------- #
# SSE encoding
# --------------------------------------------------------------------------- #


def sse(event: str, data: dict[str, Any]) -> str:
    """Encode one SSE frame.

    `json.dumps` with `ensure_ascii=False` keeps non-ASCII readable in devtools;
    the SSE spec is UTF-8 so this is safe. Newlines inside the payload would
    break framing, but JSON escapes them, which is the other reason the body is
    always JSON even for trivial events.
    """
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


# --------------------------------------------------------------------------- #
# app
# --------------------------------------------------------------------------- #


def build_sandbox() -> SandboxConfig:
    """Sandbox for tools, from the environment.

    Defaults to a `workspace/` directory next to the process, created on demand.
    Setting `AGENTLOOP_WORKSPACE=` (empty) disables file tools entirely, which is
    what you want if this is exposed to the internet.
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
        allow_network=os.getenv("AGENTLOOP_ALLOW_NETWORK", "1") != "0",
        allow_python=os.getenv("AGENTLOOP_ALLOW_PYTHON", "1") != "0",
    )


def create_app(
    *,
    sandbox: SandboxConfig | None = None,
    approval_timeout: float = 120.0,
    with_retail: bool | None = None,
) -> FastAPI:
    app = FastAPI(
        title="agentloop",
        version=__version__,
        description="A hand-written agent loop with an observable event stream.",
    )

    cfg = sandbox or build_sandbox()
    registry = build_default_registry(cfg)
    broker = ApprovalBroker(timeout=approval_timeout)

    # The after-sales pack is mounted alongside the generic tools, because the
    # scenario is what the console is actually for — without it the example
    # prompts reference orders the server has never heard of.
    #
    # One store for the whole process, not one per run: a refund issued in one
    # conversation has to still be there in the next, or the double-refund guard
    # has nothing to guard. That also means the demo is stateful and drifts as
    # people play with it; restarting the server resets it.
    retail_store = None
    if with_retail is None:
        with_retail = os.getenv("AGENTLOOP_RETAIL", "1") != "0"
    if with_retail:
        from .domains.retail import RetailStore, build_retail_registry

        retail_store = RetailStore()
        registry, retail_store = build_retail_registry(retail_store, registry=registry)

    app.state.sandbox = cfg
    app.state.registry = registry
    app.state.broker = broker
    app.state.retail = retail_store

    # -- introspection ------------------------------------------------------- #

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
        """What the UI shows in its provider badge.

        Reports `active` by actually building the provider, so the badge reflects
        the same resolution the run will do rather than a second guess at it.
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

    # -- the run stream ------------------------------------------------------ #

    @app.post("/api/run")
    async def run(req: RunRequest, request: Request) -> StreamingResponse:
        try:
            provider = build_provider(req.provider)
        except ProviderNotConfigured as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        tool_registry = registry
        if req.tools:
            unknown = [n for n in req.tools if n not in registry]
            if unknown:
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
            # Sent before the loop starts so the client can render the header
            # (provider, model, run id) without waiting on the first model call.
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
                async for ev in run_stream(agent, req.task, run_id=run_id):
                    if await request.is_disconnected():
                        # Returning here exits the `async for`, which triggers
                        # run_stream's consumer-abandoned branch and cancels the
                        # underlying run. Not doing this leaves a model call
                        # spending tokens for a client that has gone away.
                        return
                    yield sse(ev.type, ev.to_dict())
            except Exception as exc:  # noqa: BLE001
                # `Agent.run` does not raise, so reaching here means the bridge
                # or the encoder broke. Tell the client rather than closing the
                # stream silently: a truncated SSE stream looks like a hang.
                yield sse(
                    "error",
                    {"type": "error", "data": {"error": f"{type(exc).__name__}: {exc}", "fatal": True}},
                )
            finally:
                broker.forget(run_id)
                yield sse("done", {"run_id": run_id})

        return StreamingResponse(
            body(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                # nginx buffers SSE by default, which makes a streaming demo look
                # like a slow non-streaming one.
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

    # -- static UI ----------------------------------------------------------- #

    web_dir = Path(__file__).parent / "web"
    if web_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

        @app.get("/")
        async def index() -> FileResponse:
            return FileResponse(str(web_dir / "index.html"))

    return app


app = create_app()
