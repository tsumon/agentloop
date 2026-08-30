"""Core data types shared by providers, tools, the agent loop and the tracer.

Everything here is a plain dataclass so it can be serialised to JSON without a
schema library.  The wire-format conversion (OpenAI / Anthropic shapes) lives in
the provider layer on purpose: the core loop never sees a vendor-specific dict.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Iterable, Literal, Optional

Role = Literal["system", "user", "assistant", "tool"]

# --------------------------------------------------------------------------- #
# ids & time
# --------------------------------------------------------------------------- #


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def now_ms() -> int:
    return int(time.time() * 1000)


# --------------------------------------------------------------------------- #
# messages
# --------------------------------------------------------------------------- #


@dataclass
class ToolCall:
    """A single tool invocation requested by the model."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: new_id("call"))

    def signature(self) -> str:
        """Stable string used by the loop-detection guard."""
        return f"{self.name}({json.dumps(self.arguments, sort_keys=True, ensure_ascii=False)})"

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "arguments": self.arguments}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ToolCall":
        return cls(
            name=d["name"],
            arguments=d.get("arguments") or {},
            id=d.get("id") or new_id("call"),
        )


@dataclass
class Message:
    """Provider-neutral chat message."""

    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: Optional[str] = None  # set when role == "tool"
    name: Optional[str] = None  # tool name when role == "tool"

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            d["tool_calls"] = [tc.to_dict() for tc in self.tool_calls]
        if self.tool_call_id:
            d["tool_call_id"] = self.tool_call_id
        if self.name:
            d["name"] = self.name
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Message":
        return cls(
            role=d.get("role", "user"),
            content=d.get("content") or "",
            tool_calls=[ToolCall.from_dict(t) for t in d.get("tool_calls") or []],
            tool_call_id=d.get("tool_call_id"),
            name=d.get("name"),
        )

    # convenience constructors -------------------------------------------------
    @staticmethod
    def system(text: str) -> "Message":
        return Message(role="system", content=text)

    @staticmethod
    def user(text: str) -> "Message":
        return Message(role="user", content=text)

    @staticmethod
    def assistant(text: str = "", tool_calls: Optional[Iterable[ToolCall]] = None) -> "Message":
        return Message(role="assistant", content=text, tool_calls=list(tool_calls or []))


# --------------------------------------------------------------------------- #
# usage / cost
# --------------------------------------------------------------------------- #


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


# --------------------------------------------------------------------------- #
# provider response
# --------------------------------------------------------------------------- #


@dataclass
class LLMResponse:
    message: Message
    usage: Usage = field(default_factory=Usage)
    finish_reason: str = "stop"
    model: str = ""
    latency_ms: int = 0
    raw: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "message": self.message.to_dict(),
            "usage": self.usage.to_dict(),
            "finish_reason": self.finish_reason,
            "model": self.model,
            "latency_ms": self.latency_ms,
        }


@dataclass
class Delta:
    """One chunk of a streamed response."""

    text: str = ""
    tool_call_partial: bool = False
    done: bool = False


# --------------------------------------------------------------------------- #
# tool result
# --------------------------------------------------------------------------- #


@dataclass
class ToolResult:
    call_id: str
    name: str
    ok: bool
    content: str
    error: Optional[str] = None
    latency_ms: int = 0
    arguments: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "name": self.name,
            "ok": self.ok,
            "content": self.content,
            "error": self.error,
            "latency_ms": self.latency_ms,
            "arguments": self.arguments,
        }

    def as_message(self) -> Message:
        """What gets fed back to the model."""
        body = self.content if self.ok else f"ERROR: {self.error}"
        return Message(role="tool", content=body, tool_call_id=self.call_id, name=self.name)


# --------------------------------------------------------------------------- #
# events (streamed to the UI, recorded by the tracer)
# --------------------------------------------------------------------------- #

EventType = Literal[
    "run_start",
    "step_start",
    "llm_start",
    "llm_delta",
    "llm_message",
    "tool_start",
    "tool_end",
    "guard",
    "step_end",
    "run_end",
    "error",
]


@dataclass
class Event:
    type: EventType
    data: dict[str, Any] = field(default_factory=dict)
    step: int = 0
    run_id: str = ""
    ts: int = field(default_factory=now_ms)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "data": self.data,
            "step": self.step,
            "run_id": self.run_id,
            "ts": self.ts,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Event":
        """Rebuild an event read back from a trace file.

        Tolerant on purpose: a trace written by an older version of the code
        should still replay, so unknown keys are ignored and missing ones fall
        back to defaults rather than raising.
        """
        return cls(
            type=d.get("type", "error"),  # type: ignore[arg-type]
            data=d.get("data") or {},
            step=int(d.get("step", 0) or 0),
            run_id=str(d.get("run_id", "")),
            ts=int(d.get("ts", 0) or 0),
        )


# --------------------------------------------------------------------------- #
# run result
# --------------------------------------------------------------------------- #

StopReason = Literal[
    "final_answer",
    "max_steps",
    "token_budget",
    "timeout",
    "loop_detected",
    "error",
]


@dataclass
class RunResult:
    run_id: str
    output: str
    messages: list[Message] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)
    steps: int = 0
    usage: Usage = field(default_factory=Usage)
    stop_reason: StopReason = "final_answer"
    elapsed_ms: int = 0
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "output": self.output,
            "messages": [m.to_dict() for m in self.messages],
            "tool_results": [t.to_dict() for t in self.tool_results],
            "steps": self.steps,
            "usage": self.usage.to_dict(),
            "stop_reason": self.stop_reason,
            "elapsed_ms": self.elapsed_ms,
            "error": self.error,
        }
