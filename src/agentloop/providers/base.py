"""Provider interface.

A provider does exactly one thing: turn `(messages, tool_schemas)` into an
`LLMResponse`.  It owns wire-format translation and error mapping; it owns no
control flow.  That split is what lets the same agent loop run against a
scripted mock in CI and against a real API in production.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Any, AsyncIterator

from ..types import Delta, LLMResponse, Message


@dataclass
class ModelInfo:
    name: str
    context_window: int = 128_000
    supports_tools: bool = True
    supports_streaming: bool = True
    # USD per 1M tokens; used by the cost estimator. 0 == unknown/free.
    input_price: float = 0.0
    output_price: float = 0.0


class Provider(abc.ABC):
    """Abstract chat-completions provider with tool calling."""

    #: short id used in configs and traces, e.g. "openai", "anthropic", "mock"
    id: str = "base"

    def __init__(self, model: str, **kwargs: Any) -> None:
        self.model = model
        self.options = kwargs

    # -- required ------------------------------------------------------------ #

    @abc.abstractmethod
    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        """One non-streaming turn."""

    # -- optional ------------------------------------------------------------ #

    async def stream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> AsyncIterator[Delta]:
        """Token stream. Default implementation degrades to one big chunk so
        every provider is streamable from the caller's point of view."""
        resp = await self.complete(
            messages, tools, temperature=temperature, max_tokens=max_tokens
        )
        if resp.message.content:
            yield Delta(text=resp.message.content)
        yield Delta(done=True)

    def info(self) -> ModelInfo:
        return ModelInfo(name=self.model)

    def estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        """USD. Reported in traces so the eval harness can compare
        cost-per-solved-task across models, which is the number that actually
        matters when picking one."""
        i = self.info()
        return (prompt_tokens * i.input_price + completion_tokens * i.output_price) / 1_000_000

    async def aclose(self) -> None:
        """Release sockets. Safe to call twice."""

    def __repr__(self) -> str:  # pragma: no cover
        return f"<{type(self).__name__} model={self.model!r}>"


# --------------------------------------------------------------------------- #
# token counting
# --------------------------------------------------------------------------- #


def approx_tokens(text: str) -> int:
    """Rough token count without pulling in tiktoken.

    ~4 chars/token for latin script, ~1.5 chars/token for CJK. Good enough for
    budget guards and compaction thresholds; providers report real usage when
    they can and we prefer that.
    """
    if not text:
        return 0
    cjk = sum(1 for ch in text if "一" <= ch <= "鿿" or "぀" <= ch <= "ヿ")
    other = len(text) - cjk
    return int(cjk / 1.5 + other / 4) + 1


def count_message_tokens(messages: list[Message]) -> int:
    total = 0
    for m in messages:
        total += approx_tokens(m.content) + 4  # role/format overhead
        for tc in m.tool_calls:
            total += approx_tokens(tc.signature()) + 8
    return total
