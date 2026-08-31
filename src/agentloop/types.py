"""provider、工具、Agent 循环和 tracer 共用的核心数据类型。

这里全是朴素的 dataclass，不用 schema 库就能序列化成 JSON。线格式的转换
（OpenAI / Anthropic 各自的形状）**故意**放在 provider 层：核心循环永远不会
看见任何一家厂商特有的 dict。
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Iterable, Literal, Optional

Role = Literal["system", "user", "assistant", "tool"]

# --------------------------------------------------------------------------- #
# id 与时间
# --------------------------------------------------------------------------- #


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def now_ms() -> int:
    return int(time.time() * 1000)


# --------------------------------------------------------------------------- #
# 消息
# --------------------------------------------------------------------------- #


@dataclass
class ToolCall:
    """模型请求的一次工具调用。"""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: new_id("call"))

    def signature(self) -> str:
        """重复检测护栏用的稳定字符串。"""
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
    """provider 无关的聊天消息。"""

    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: Optional[str] = None  # role == "tool" 时才有
    name: Optional[str] = None  # role == "tool" 时，这里是工具名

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

    # 便捷构造器 -------------------------------------------------------------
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
# 用量 / 成本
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
# provider 响应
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
    """流式响应里的一个分片。"""

    text: str = ""
    tool_call_partial: bool = False
    done: bool = False


# --------------------------------------------------------------------------- #
# 工具结果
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
        """真正喂回给模型的东西。"""
        body = self.content if self.ok else f"ERROR: {self.error}"
        return Message(role="tool", content=body, tool_call_id=self.call_id, name=self.name)


# --------------------------------------------------------------------------- #
# 事件（流式推给界面，由 tracer 记录）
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
        """从追踪文件里读回来的事件重建成对象。

        **故意写得宽容**：旧版本代码写出来的追踪也应该能回放，所以不认识的
        key 直接忽略，缺的 key 退回默认值，而不是抛异常。
        """
        return cls(
            type=d.get("type", "error"),  # type: ignore[arg-type]
            data=d.get("data") or {},
            step=int(d.get("step", 0) or 0),
            run_id=str(d.get("run_id", "")),
            ts=int(d.get("ts", 0) or 0),
        )


# --------------------------------------------------------------------------- #
# 运行结果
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
