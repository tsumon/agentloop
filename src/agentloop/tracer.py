"""Event-sourced tracing.

The agent loop emits events; everything else is a sink. That single decision is
what makes this file small. The tracer is not woven through the loop, it just
subscribes — which means tracing can be turned off, doubled up, or replaced by
the web UI's queue without touching a line of `loop.py`.

Traces are newline-delimited JSON, one event per line, append-only. The format
was chosen for three reasons:

* it survives a crash mid-run (you keep every line written before the crash,
  unlike a JSON array that needs its closing bracket),
* `ReplayProvider` can read the `llm_message` events straight back out and
  re-run a scenario offline with no API calls,
* `jq` works on it, which matters more in practice than it sounds.

Cost and latency are computed here rather than in the loop, because they are
reporting concerns. The loop's job is to be correct; the tracer's job is to make
it explicable.
"""

from __future__ import annotations

import json
import os
import threading
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

from .types import Event

__all__ = ["Tracer", "RunSummary", "read_trace", "summarize_trace", "list_traces"]


# --------------------------------------------------------------------------- #
# summary
# --------------------------------------------------------------------------- #


@dataclass
class RunSummary:
    """What you actually want to know after a run finished."""

    run_id: str = ""
    task: str = ""
    model: str = ""
    provider: str = ""
    stop_reason: str = ""
    steps: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    wall_ms: int = 0
    llm_ms: int = 0
    tool_ms: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    tools_used: dict[str, int] = field(default_factory=dict)
    guards: list[str] = field(default_factory=list)
    retries: int = 0
    output: str = ""
    events: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def overhead_ms(self) -> int:
        """Time spent neither in the model nor in a tool.

        Should be near zero. If it isn't, the loop itself is doing something
        expensive and that is a bug worth finding.
        """
        return max(0, self.wall_ms - self.llm_ms - self.tool_ms)

    def to_dict(self) -> dict[str, Any]:
        d = {
            "run_id": self.run_id,
            "task": self.task,
            "model": self.model,
            "provider": self.provider,
            "stop_reason": self.stop_reason,
            "steps": self.steps,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "wall_ms": self.wall_ms,
            "llm_ms": self.llm_ms,
            "tool_ms": self.tool_ms,
            "overhead_ms": self.overhead_ms,
            "tool_calls": self.tool_calls,
            "tool_errors": self.tool_errors,
            "tools_used": self.tools_used,
            "guards": self.guards,
            "retries": self.retries,
            "events": self.events,
        }
        return d

    def one_line(self) -> str:
        parts = [
            f"stop={self.stop_reason}",
            f"steps={self.steps}",
            f"tokens={self.total_tokens}",
            f"cost=${self.cost_usd:.4f}",
            f"wall={self.wall_ms}ms",
            f"tools={self.tool_calls}",
        ]
        if self.tool_errors:
            parts.append(f"tool_errors={self.tool_errors}")
        if self.guards:
            parts.append(f"guards={','.join(self.guards)}")
        if self.retries:
            parts.append(f"retries={self.retries}")
        return "  ".join(parts)


# --------------------------------------------------------------------------- #
# tracer
# --------------------------------------------------------------------------- #


class Tracer:
    """An event sink that writes a `.jsonl` trace and accumulates a summary.

    Usable as a context manager or standalone. Writes are lock-guarded because
    the loop may emit from several tasks when tools run concurrently, and
    interleaved partial lines would corrupt the file.
    """

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        dir: str | Path | None = None,
        keep_deltas: bool = False,
        echo: bool = False,
    ) -> None:
        """
        Args:
            path: explicit trace file. Overrides `dir`.
            dir: directory to auto-name a trace file in.
            keep_deltas: persist token-level `llm_delta` events. Off by default:
                they are 90% of the event volume and add nothing to a replay,
                since `llm_message` carries the assembled text.
            echo: also print a compact line per event to stderr, for CLI runs.
        """
        self.keep_deltas = keep_deltas
        self.echo = echo
        self.summary = RunSummary()
        self.events: list[Event] = []
        self._lock = threading.Lock()
        self._fh = None
        self._counter: Counter[str] = Counter()

        if path is not None:
            self.path: Optional[Path] = Path(path)
        elif dir is not None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
            self.path = Path(dir) / f"trace-{stamp}-{os.getpid()}.jsonl"
        else:
            self.path = None

        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = self.path.open("a", encoding="utf-8")

    # -- sink ---------------------------------------------------------------- #

    def __call__(self, event: Event) -> None:
        """The `EventSink` signature. Pass this straight to `Agent(on_event=...)`."""
        self._accumulate(event)

        if event.type == "llm_delta" and not self.keep_deltas:
            return

        self.events.append(event)
        line = json.dumps(event.to_dict(), ensure_ascii=False)
        with self._lock:
            if self._fh is not None:
                self._fh.write(line + "\n")
                self._fh.flush()  # a trace you lose on crash is worthless
        if self.echo:
            self._echo(event)

    # -- accumulation -------------------------------------------------------- #

    def _accumulate(self, ev: Event) -> None:
        s = self.summary
        s.events += 1
        d = ev.data
        self._counter[ev.type] += 1

        if ev.type == "run_start":
            s.run_id = ev.run_id
            s.task = str(d.get("task", ""))
            s.model = str(d.get("model", ""))
            s.provider = str(d.get("provider", ""))

        elif ev.type == "llm_message":
            # Cost is emitted at the top level of the event, not inside `usage`:
            # `Usage` is provider-neutral and pricing belongs to the provider.
            usage = d.get("usage") or {}
            s.prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
            s.completion_tokens += int(usage.get("completion_tokens", 0) or 0)
            s.cost_usd += float(d.get("cost_usd", 0.0) or 0.0)
            s.llm_ms += int(d.get("latency_ms", 0) or 0)

        elif ev.type == "tool_end":
            s.tool_calls += 1
            name = str(d.get("name", "?"))
            s.tools_used[name] = s.tools_used.get(name, 0) + 1
            s.tool_ms += int(d.get("latency_ms", 0) or 0)
            if not d.get("ok", True):
                s.tool_errors += 1

        elif ev.type == "guard":
            g = str(d.get("guard", "?"))
            s.guards.append(g)
            if g == "retry":
                s.retries += 1

        elif ev.type == "step_end":
            s.steps = max(s.steps, int(d.get("step", ev.step) or 0))

        elif ev.type == "run_end":
            s.stop_reason = str(d.get("stop_reason", ""))
            s.wall_ms = int(d.get("elapsed_ms", d.get("wall_ms", 0)) or 0)
            s.output = str(d.get("output", ""))
            s.steps = max(s.steps, int(d.get("steps", 0) or 0))
            # run_end carries authoritative totals; prefer them over the
            # per-message accumulation, which double-counts nothing but can
            # miss a turn if a sink was attached late.
            usage = d.get("usage") or {}
            if usage:
                s.prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
                s.completion_tokens = int(usage.get("completion_tokens", 0) or 0)
            if d.get("cost_usd"):
                s.cost_usd = float(d["cost_usd"])

    # -- console ------------------------------------------------------------- #

    def _echo(self, ev: Event) -> None:
        import sys

        d = ev.data
        if ev.type == "run_start":
            msg = f"task: {d.get('task', '')[:100]}"
        elif ev.type == "step_start":
            msg = f"--- step {ev.step} ---"
        elif ev.type == "llm_message":
            # `tool_calls` and `content` live inside the serialised message, not
            # at the top of the event. Reading them from the wrong level yields
            # "answer (0 chars)" for every turn, which looks like a model bug.
            message = d.get("message") or {}
            calls = message.get("tool_calls") or []
            if calls:
                msg = "think -> " + ", ".join(str(c.get("name")) for c in calls)
            else:
                msg = f"answer ({len(str(message.get('content', '')))} chars)"
        elif ev.type == "tool_start":
            msg = f"  call {d.get('name')}({json.dumps(d.get('arguments', {}), ensure_ascii=False)[:120]})"
        elif ev.type == "tool_end":
            mark = "ok " if d.get("ok") else "ERR"
            body = d.get("content") if d.get("ok") else d.get("error")
            msg = f"  {mark} {d.get('name')} {d.get('latency_ms')}ms  {str(body)[:120]}"
        elif ev.type == "guard":
            msg = f"  [guard] {d.get('guard')}: {d.get('detail', '')}"
        elif ev.type == "error":
            msg = f"  [error] {d.get('error', '')}"
        elif ev.type == "run_end":
            msg = self.summary.one_line()
        else:
            return
        print(f"{ev.type:<12} {msg}", file=sys.stderr)

    # -- lifecycle ----------------------------------------------------------- #

    def close(self) -> None:
        with self._lock:
            if self._fh is not None:
                self._fh.close()
                self._fh = None

    def __enter__(self) -> "Tracer":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def counts(self) -> dict[str, int]:
        return dict(self._counter)


# --------------------------------------------------------------------------- #
# reading traces back
# --------------------------------------------------------------------------- #


def read_trace(path: str | Path) -> Iterator[Event]:
    """Stream events out of a trace file.

    Malformed lines are skipped rather than fatal: a trace truncated by a crash
    is still the most useful artefact you have when debugging that crash.
    """
    p = Path(path)
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield Event.from_dict(json.loads(line))
            except Exception:  # noqa: BLE001
                continue


def summarize_trace(path: str | Path) -> RunSummary:
    """Rebuild a `RunSummary` from a trace on disk."""
    t = Tracer()
    for ev in read_trace(path):
        t._accumulate(ev)
    return t.summary


def list_traces(dir: str | Path) -> list[dict[str, Any]]:
    """Newest-first index of traces in a directory, for the UI's history list."""
    d = Path(dir)
    if not d.exists():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(d.glob("*.jsonl"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            s = summarize_trace(p)
        except Exception:  # noqa: BLE001
            continue
        out.append(
            {
                "file": p.name,
                "path": str(p),
                "modified": datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat(),
                **s.to_dict(),
            }
        )
    return out
