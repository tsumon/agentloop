"""OpenAI 兼容的 chat-completions provider。

一个类覆盖 OpenAI、DeepSeek、Moonshot/Kimi、Zhipu/GLM、Groq、Together、
OpenRouter、Ollama 和 vLLM，因为它们说的都是同一套 `/chat/completions` 形状。
不一样的只有 `base_url`、`model` 和 key，所以这个类也只把这三样参数化。加一个
厂商是在 `factory.py` 里加一条 dict，而不是加一个新文件。

不属于样板代码的部分：

* **错误映射。** HTTP 状态码 → `errors.py` 里那套异常分类，这样重试策略就能和
  具体 provider 无关。
* **streaming 下的 tool_call 组装。** 工具调用的参数是一段 JSON，被切在任意的
  chunk 边界上，按位置下标索引。必须按下标各自累积，到最后才能解析。
"""

from __future__ import annotations

import json
import os
from typing import Any, AsyncIterator

from ..errors import AuthError, BadRequest, ProviderError, ProviderUnavailable
from ..retry import rate_limited_from
from ..types import Delta, LLMResponse, Message, ToolCall, Usage, now_ms
from .base import ModelInfo, Provider

# 每 100 万 token 多少美元。只用来填追踪/评测里的成本那一列；这里价格填错也比
# 没有价格强，而且改起来很容易。
PRICES: dict[str, tuple[float, float]] = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "o4-mini": (1.10, 4.40),
    "deepseek-chat": (0.27, 1.10),
    "deepseek-reasoner": (0.55, 2.19),
    "moonshot-v1-8k": (1.68, 1.68),
    "glm-4-plus": (0.70, 0.70),
    "llama-3.3-70b-versatile": (0.59, 0.79),
}


def _price_for(model: str) -> tuple[float, float]:
    if model in PRICES:
        return PRICES[model]
    for key, val in PRICES.items():  # 前缀匹配，兼容带日期的快照版本
        if model.startswith(key):
            return val
    return (0.0, 0.0)


class OpenAICompatProvider(Provider):
    id = "openai"

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        *,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 90.0,
        context_window: int = 128_000,
        extra_headers: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(model, **kwargs)
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.context_window = context_window
        self.extra_headers = extra_headers or {}
        self._client: Any = None

    # -- 管线 --------------------------------------------------------------- #

    def info(self) -> ModelInfo:
        i, o = _price_for(self.model)
        return ModelInfo(
            name=self.model,
            context_window=self.context_window,
            input_price=i,
            output_price=o,
        )

    def _http(self) -> Any:
        # 惰性 import 并缓存：mock 那条路必须在一个第三方依赖都没装的机器上
        # 也能跑。
        if self._client is None:
            import httpx

            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                **self.extra_headers,
            }
            self._client = httpx.AsyncClient(
                base_url=self.base_url, headers=headers, timeout=self.timeout
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    # -- 报文格式 ----------------------------------------------------------- #

    @staticmethod
    def encode_messages(messages: list[Message]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "tool":
                out.append(
                    {"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content}
                )
                continue
            d: dict[str, Any] = {"role": m.role, "content": m.content or ""}
            if m.tool_calls:
                # 带 tool_calls 的 assistant 轮次必须把 content 发成 null 而不是
                # ""，否则有些网关会直接拒掉这个请求。
                d["content"] = m.content or None
                d["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                        },
                    }
                    for tc in m.tool_calls
                ]
            out.append(d)
        return out

    @staticmethod
    def encode_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
        if not tools:
            return None
        return [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("parameters") or {"type": "object", "properties": {}},
                },
            }
            for t in tools
        ]

    @staticmethod
    def _decode_tool_calls(raw: list[dict[str, Any]] | None) -> list[ToolCall]:
        calls: list[ToolCall] = []
        for tc in raw or []:
            fn = tc.get("function") or {}
            args_raw = fn.get("arguments") or "{}"
            try:
                args = json.loads(args_raw) if isinstance(args_raw, str) else dict(args_raw)
            except json.JSONDecodeError:
                # 模型确实会吐出格式坏掉的 JSON。把它塞成一个校验器必定会拒绝
                # 的参数，等于给模型一次自我纠正的机会，严格优于在这里抛异常。
                args = {"__raw__": args_raw}
            calls.append(ToolCall(name=fn.get("name", ""), arguments=args, id=tc.get("id") or ""))
        return calls

    def _raise_for_status(self, status: int, headers: dict[str, str], body: str) -> None:
        if status == 429:
            raise rate_limited_from(status, headers, body)
        if status in (401, 403):
            raise AuthError(f"auth failed ({status}): {body[:200]}", status=status)
        if status == 400:
            raise BadRequest(f"bad request: {body[:400]}", status=status)
        if status >= 500:
            raise ProviderUnavailable(f"upstream {status}: {body[:200]}", status=status)
        if status >= 300:
            raise ProviderError(f"unexpected {status}: {body[:200]}", status=status)

    # -- 调用 --------------------------------------------------------------- #

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self.encode_messages(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if encoded := self.encode_tools(tools):
            payload["tools"] = encoded
            payload["tool_choice"] = "auto"

        started = now_ms()
        try:
            resp = await self._http().post("/chat/completions", json=payload)
        except Exception as exc:  # httpx 的传输层错误
            raise ProviderUnavailable(f"transport error: {exc}") from exc

        self._raise_for_status(resp.status_code, dict(resp.headers), resp.text)
        body = resp.json()

        choice = (body.get("choices") or [{}])[0]
        raw_msg = choice.get("message") or {}
        usage = body.get("usage") or {}

        return LLMResponse(
            message=Message(
                role="assistant",
                content=raw_msg.get("content") or "",
                tool_calls=self._decode_tool_calls(raw_msg.get("tool_calls")),
            ),
            usage=Usage(
                prompt_tokens=usage.get("prompt_tokens", 0),
                completion_tokens=usage.get("completion_tokens", 0),
            ),
            finish_reason=choice.get("finish_reason") or "stop",
            model=body.get("model") or self.model,
            latency_ms=now_ms() - started,
        )

    async def stream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> AsyncIterator[Delta]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self.encode_messages(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if encoded := self.encode_tools(tools):
            payload["tools"] = encoded
            payload["tool_choice"] = "auto"

        async with self._http().stream("POST", "/chat/completions", json=payload) as resp:
            if resp.status_code >= 300:
                body = (await resp.aread()).decode("utf-8", "replace")
                self._raise_for_status(resp.status_code, dict(resp.headers), body)

            saw_tool_call = False
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data in ("", "[DONE]"):
                    continue
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                delta = ((chunk.get("choices") or [{}])[0]).get("delta") or {}
                if text := delta.get("content"):
                    yield Delta(text=text)
                if delta.get("tool_calls") and not saw_tool_call:
                    saw_tool_call = True
                    yield Delta(tool_call_partial=True)
        yield Delta(done=True)

    async def complete_streaming(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        on_text: Any = None,
    ) -> LLMResponse:
        """一边流式吐 token，*同时*返回一个组装完整的响应。

        Agent 循环两样都要：界面希望 token 一到就显示，而循环需要完整的
        tool_call 才能去执行。想一趟把这两件事做完，就是下面那个碎片缓冲区
        存在的原因——参数是按下标分块传来的 JSON，只有流结束了才能做最终解析。
        """
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self.encode_messages(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if encoded := self.encode_tools(tools):
            payload["tools"] = encoded
            payload["tool_choice"] = "auto"

        started = now_ms()
        text_parts: list[str] = []
        # 下标 -> {"id", "name", "args"}
        frags: dict[int, dict[str, str]] = {}
        finish_reason = "stop"
        usage = Usage()
        model = self.model

        try:
            async with self._http().stream("POST", "/chat/completions", json=payload) as resp:
                if resp.status_code >= 300:
                    body = (await resp.aread()).decode("utf-8", "replace")
                    self._raise_for_status(resp.status_code, dict(resp.headers), body)

                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data in ("", "[DONE]"):
                        continue
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue

                    model = chunk.get("model") or model
                    if u := chunk.get("usage"):
                        usage = Usage(
                            prompt_tokens=u.get("prompt_tokens", 0),
                            completion_tokens=u.get("completion_tokens", 0),
                        )

                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    if fr := choice.get("finish_reason"):
                        finish_reason = fr
                    delta = choice.get("delta") or {}

                    if text := delta.get("content"):
                        text_parts.append(text)
                        if on_text:
                            await on_text(text)

                    for tc in delta.get("tool_calls") or []:
                        idx = tc.get("index", 0)
                        slot = frags.setdefault(idx, {"id": "", "name": "", "args": ""})
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["name"] += fn["name"]
                        if fn.get("arguments"):
                            slot["args"] += fn["arguments"]
        except Exception as exc:
            if isinstance(exc, ProviderError):
                raise
            raise ProviderUnavailable(f"stream failed: {exc}") from exc

        tool_calls: list[ToolCall] = []
        for idx in sorted(frags):
            slot = frags[idx]
            if not slot["name"]:
                continue
            try:
                args = json.loads(slot["args"] or "{}")
            except json.JSONDecodeError:
                args = {"__raw__": slot["args"]}
            tool_calls.append(
                ToolCall(name=slot["name"], arguments=args, id=slot["id"] or "")
            )

        content = "".join(text_parts)
        if usage.total_tokens == 0:
            # 有些网关会忽略 stream_options；退回到估算，好让预算护栏至少还有
            # 个数可用。
            from .base import approx_tokens, count_message_tokens

            usage = Usage(
                prompt_tokens=count_message_tokens(messages),
                completion_tokens=approx_tokens(content),
            )

        return LLMResponse(
            message=Message(role="assistant", content=content, tool_calls=tool_calls),
            usage=usage,
            finish_reason="tool_calls" if tool_calls else finish_reason,
            model=model,
            latency_ms=now_ms() - started,
        )
