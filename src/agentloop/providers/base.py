"""Provider 接口。

一个 provider 只做一件事：把 `(messages, tool_schemas)` 变成 `LLMResponse`。
它负责报文格式的转换和错误映射，不碰任何控制流。正是这个切分，让同一个 agent
循环既能在 CI 里对着脚本化的 mock 跑，也能在生产里对着真实 API 跑。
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
    # 每 100 万 token 多少美元；成本估算用。0 表示未知或免费。
    input_price: float = 0.0
    output_price: float = 0.0


class Provider(abc.ABC):
    """抽象的 chat-completions provider，带 tool calling。"""

    #: 配置和追踪里用的短 id，比如 "openai"、"anthropic"、"mock"
    id: str = "base"

    def __init__(self, model: str, **kwargs: Any) -> None:
        self.model = model
        self.options = kwargs

    # -- 必须实现 ----------------------------------------------------------- #

    @abc.abstractmethod
    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        """一次非 streaming 的模型回合。"""

    # -- 可选实现 ----------------------------------------------------------- #

    async def stream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> AsyncIterator[Delta]:
        """Token 流。默认实现退化成一整块吐出来，这样从调用方的角度看，每个
        provider 都是可流式的。"""
        resp = await self.complete(
            messages, tools, temperature=temperature, max_tokens=max_tokens
        )
        if resp.message.content:
            yield Delta(text=resp.message.content)
        yield Delta(done=True)

    def info(self) -> ModelInfo:
        return ModelInfo(name=self.model)

    def estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        """算美元。会记进追踪，好让 eval harness 能跨模型比较「每解决一个任务
        花多少钱」——挑模型的时候真正该看的就是这个数。"""
        i = self.info()
        return (prompt_tokens * i.input_price + completion_tokens * i.output_price) / 1_000_000

    async def aclose(self) -> None:
        """释放 socket。重复调用是安全的。"""

    def __repr__(self) -> str:  # pragma: no cover
        return f"<{type(self).__name__} model={self.model!r}>"


# --------------------------------------------------------------------------- #
# token 计数
# --------------------------------------------------------------------------- #


def approx_tokens(text: str) -> int:
    """不引入 tiktoken 的粗略 token 计数。

    拉丁字母大约 4 字符/token，CJK 大约 1.5 字符/token。对预算护栏和压缩阈值
    来说够用了；provider 能报真实用量的时候，我们优先用它报的。
    """
    if not text:
        return 0
    cjk = sum(1 for ch in text if "一" <= ch <= "鿿" or "぀" <= ch <= "ヿ")
    other = len(text) - cjk
    return int(cjk / 1.5 + other / 4) + 1


def count_message_tokens(messages: list[Message]) -> int:
    total = 0
    for m in messages:
        total += approx_tokens(m.content) + 4  # role 和格式的开销
        for tc in m.tool_calls:
            total += approx_tokens(tc.signature()) + 8
    return total
