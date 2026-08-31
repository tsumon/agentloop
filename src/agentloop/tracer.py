"""事件溯源式的追踪。

Agent 循环只管发事件，其余一切都是 sink。就这一个决定，让这个文件能这么小。
tracer 没有织进循环里，它只是订阅——所以追踪可以关掉、可以叠两份、也可以换成
Web 界面的那个队列，全程不用碰 `loop.py` 一行代码。

追踪写成按行分隔的 JSON，一行一个事件，只追加。选这个格式有三个理由：

* 它扛得住运行中途崩溃（崩之前写下的每一行都还在，而一个 JSON 数组少了收尾的
  方括号就整个作废了），
* `ReplayProvider` 能把 `llm_message` 事件直接读回去，离线重跑一遍场景，不发
  任何 API 请求，
* `jq` 能直接用，这一点的实际价值比听起来大得多。

成本和延迟是在这里算的，不在循环里算，因为它们属于「出报表」这件事。循环的职责
是正确，tracer 的职责是让它可解释。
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
# 摘要
# --------------------------------------------------------------------------- #


@dataclass
class RunSummary:
    """一次运行结束之后，你真正想知道的那些东西。"""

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
        """既没花在模型上、也没花在工具上的时间。

        应该接近零。如果不是，说明循环本身在干什么昂贵的事，那是个值得挖出来的
        bug。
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
    """一个事件 sink：写出 `.jsonl` 追踪文件，同时累积出一份摘要。

    可以当上下文管理器用，也可以单独用。写入是加锁的，因为工具并发执行时循环
    可能从好几个 task 里发事件，半行半行交错写进去会把文件写坏。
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
            path: 直接指定追踪文件。会盖过 `dir`。
            dir: 在这个目录里自动命名一个追踪文件。
            keep_deltas: 是否把 token 级的 `llm_delta` 事件也落盘。默认关：
                它们占了九成的事件量，而且对重放毫无帮助——组装好的完整文本
                在 `llm_message` 里已经有了。
            echo: 顺带把每个事件压成一行打到 stderr，给 CLI 运行用。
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

    # -- sink --------------------------------------------------------------- #

    def __call__(self, event: Event) -> None:
        """`EventSink` 的签名。直接丢给 `Agent(on_event=...)` 就行。"""
        self._accumulate(event)

        if event.type == "llm_delta" and not self.keep_deltas:
            return

        self.events.append(event)
        line = json.dumps(event.to_dict(), ensure_ascii=False)
        with self._lock:
            if self._fh is not None:
                self._fh.write(line + "\n")
                self._fh.flush()  # 崩溃时丢掉的追踪毫无价值
        if self.echo:
            self._echo(event)

    # -- 累积 --------------------------------------------------------------- #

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
            # 成本发在事件顶层，不在 `usage` 里面：`Usage` 是与 provider 无关的，
            # 而定价是 provider 自己的事。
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
            # run_end 带的是权威总量，优先用它，别用逐条消息累加的结果——
            # 后者不会重复计数，但如果 sink 是中途才挂上去的，就会漏掉一轮。
            usage = d.get("usage") or {}
            if usage:
                s.prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
                s.completion_tokens = int(usage.get("completion_tokens", 0) or 0)
            if d.get("cost_usd"):
                s.cost_usd = float(d["cost_usd"])

    # -- 控制台 ------------------------------------------------------------- #

    def _echo(self, ev: Event) -> None:
        import sys

        d = ev.data
        if ev.type == "run_start":
            msg = f"task: {d.get('task', '')[:100]}"
        elif ev.type == "step_start":
            msg = f"--- step {ev.step} ---"
        elif ev.type == "llm_message":
            # `tool_calls` 和 `content` 在序列化后的 message 里面，不在事件顶层。
            # 读错层级的话每一轮都会打成 "answer (0 chars)"，看上去像是模型出了
            # 问题。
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

    # -- 生命周期 ----------------------------------------------------------- #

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
# 把追踪读回来
# --------------------------------------------------------------------------- #


def read_trace(path: str | Path) -> Iterator[Event]:
    """把事件从一份追踪文件里流式读出来。

    坏掉的行跳过，不当致命错误：一份被崩溃截断的追踪，恰恰是你排查那次崩溃时
    最有用的东西。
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
    """从磁盘上的一份追踪重建出 `RunSummary`。"""
    t = Tracer()
    for ev in read_trace(path):
        t._accumulate(ev)
    return t.summary


def list_traces(dir: str | Path) -> list[dict[str, Any]]:
    """按最新在前，列出一个目录里的追踪，给界面的历史列表用。"""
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
