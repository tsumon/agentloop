"""Anthropic Messages API provider.

Kept separate from `openai_compat` because the wire format genuinely differs in
ways that a shared adapter would only obscure:

* `system` is a **top-level parameter**, not a message. Leaving it in the list
  is a 400.
* Content is a **list of typed blocks**, not a string. Tool calls are
  `tool_use` blocks on the assistant turn; results are `tool_result` blocks on a
  **user** turn (not a `tool` role).
* Multiple tool results for one assistant turn must be **coalesced into a single
  user message**. Sending them as separate messages is the most common way to
  get a confusing 400 out of this API.
* Streaming is a typed event protocol (`content_block_delta` with
  `input_json_delta` for tool arguments) rather than OpenAI's indexed diffs.

Writing this by hand rather than importing the vendor SDK is the point: the loop
depends on our `Provider` interface, so swapping vendors never touches the loop.
"""

from __future__ import annotations

import json
import os
from typing import Any, AsyncIterator

from ..errors import AuthError, BadRequest, ProviderError, ProviderUnavailable
from ..retry import rate_limited_from
from ..types import Delta, LLMResponse, Message, ToolCall, Usage, now_ms
from .base import ModelInfo, Provider

PRICES: dict[str, tuple[float, float]] = {
    "claude-sonnet-4": (3.00, 15.00),
    "claude-opus-4": (15.00, 75.00),
    "claude-3-5-haiku": (0.80, 4.00),
    "claude-3-5-sonnet": (3.00, 15.00),
    "claude-3-haiku": (0.25, 1.25),
}


def _price_for(model: str) -> tuple[float, float]:
    for key, val in PRICES.items():
        if model.startswith(key):
            return val
    return (0.0, 0.0)


class AnthropicProvider(Provider):
    id = "anthropic"

    def __init__(
        self,
        model: str = "claude-3-5-haiku-latest",
        *,
        api_key: str | None = None,
        base_url: str = "https://api.anthropic.com/v1",
        timeout: float = 90.0,
        version: str = "2023-06-01",
        **kwargs: Any,
    ) -> None:
        super().__init__(model, **kwargs)
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.version = version
        self._client: Any = None

    def info(self) -> ModelInfo:
        i, o = _price_for(self.model)
        return ModelInfo(
            name=self.model, context_window=200_000, input_price=i, output_price=o
        )

    def _http(self) -> Any:
        if self._client is None:
            import httpx

            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                headers={
                    "Content-Type": "application/json",
                    "x-api-key": self.api_key,
                    "anthropic-version": self.version,
                },
                timeout=self.timeout,
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    # -- wire format --------------------------------------------------------- #

    @staticmethod
    def encode(messages: list[Message]) -> tuple[str, list[dict[str, Any]]]:
        """Split out the system prompt and build typed content blocks."""
        system_parts: list[str] = []
        out: list[dict[str, Any]] = []

        for m in messages:
            if m.role == "system":
                system_parts.append(m.content)
                continue

            if m.role == "tool":
                block = {
                    "type": "tool_result",
                    "tool_use_id": m.tool_call_id,
                    "content": m.content,
                }
                # Coalesce consecutive tool results into the trailing user turn.
                if (
                    out
                    and out[-1]["role"] == "user"
                    and isinstance(out[-1]["content"], list)
                    and out[-1]["content"]
                    and out[-1]["content"][0].get("type") == "tool_result"
                ):
                    out[-1]["content"].append(block)
                else:
                    out.append({"role": "user", "content": [block]})
                continue

            if m.role == "assistant":
                blocks: list[dict[str, Any]] = []
                if m.content:
                    blocks.append({"type": "text", "text": m.content})
                for tc in m.tool_calls:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": tc.arguments,
                        }
                    )
                out.append({"role": "assistant", "content": blocks or [{"type": "text", "text": ""}]})
                continue

            out.append({"role": "user", "content": [{"type": "text", "text": m.content}]})

        return "\n\n".join(p for p in system_parts if p), out

    @staticmethod
    def encode_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
        if not tools:
            return None
        return [
            {
                "name": t["name"],
                "description": t.get("description", ""),
                "input_schema": t.get("parameters") or {"type": "object", "properties": {}},
            }
            for t in tools
        ]

    def _raise_for_status(self, status: int, headers: dict[str, str], body: str) -> None:
        if status == 429:
            raise rate_limited_from(status, headers, body)
        if status in (401, 403):
            raise AuthError(f"auth failed ({status}): {body[:200]}", status=status)
        if status == 400:
            raise BadRequest(f"bad request: {body[:400]}", status=status)
        if status in (500, 502, 503, 529):
            raise ProviderUnavailable(f"upstream {status}: {body[:200]}", status=status)
        if status >= 300:
            raise ProviderError(f"unexpected {status}: {body[:200]}", status=status)

    def _payload(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None,
        temperature: float,
        max_tokens: int,
    ) -> dict[str, Any]:
        system, encoded_messages = self.encode(messages)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": encoded_messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if system:
            payload["system"] = system
        if encoded := self.encode_tools(tools):
            payload["tools"] = encoded
        return payload

    # -- calls --------------------------------------------------------------- #

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        payload = self._payload(messages, tools, temperature, max_tokens)
        started = now_ms()
        try:
            resp = await self._http().post("/messages", json=payload)
        except Exception as exc:
            raise ProviderUnavailable(f"transport error: {exc}") from exc

        self._raise_for_status(resp.status_code, dict(resp.headers), resp.text)
        body = resp.json()

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in body.get("content") or []:
            if block.get("type") == "text":
                text_parts.append(block.get("text", ""))
            elif block.get("type") == "tool_use":
                tool_calls.append(
                    ToolCall(
                        name=block.get("name", ""),
                        arguments=block.get("input") or {},
                        id=block.get("id") or "",
                    )
                )

        usage = body.get("usage") or {}
        return LLMResponse(
            message=Message(
                role="assistant", content="".join(text_parts), tool_calls=tool_calls
            ),
            usage=Usage(
                prompt_tokens=usage.get("input_tokens", 0),
                completion_tokens=usage.get("output_tokens", 0),
            ),
            finish_reason="tool_calls" if tool_calls else (body.get("stop_reason") or "stop"),
            model=body.get("model") or self.model,
            latency_ms=now_ms() - started,
        )

    async def complete_streaming(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        on_text: Any = None,
    ) -> LLMResponse:
        payload = self._payload(messages, tools, temperature, max_tokens)
        payload["stream"] = True

        started = now_ms()
        text_parts: list[str] = []
        # content-block index -> partial tool_use
        blocks: dict[int, dict[str, Any]] = {}
        usage = Usage()
        stop_reason = "stop"
        model = self.model

        try:
            async with self._http().stream("POST", "/messages", json=payload) as resp:
                if resp.status_code >= 300:
                    raw = (await resp.aread()).decode("utf-8", "replace")
                    self._raise_for_status(resp.status_code, dict(resp.headers), raw)

                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if not data:
                        continue
                    try:
                        ev = json.loads(data)
                    except json.JSONDecodeError:
                        continue

                    etype = ev.get("type")

                    if etype == "message_start":
                        msg = ev.get("message") or {}
                        model = msg.get("model") or model
                        u = msg.get("usage") or {}
                        usage = Usage(
                            prompt_tokens=u.get("input_tokens", 0),
                            completion_tokens=u.get("output_tokens", 0),
                        )

                    elif etype == "content_block_start":
                        blk = ev.get("content_block") or {}
                        if blk.get("type") == "tool_use":
                            blocks[ev.get("index", 0)] = {
                                "id": blk.get("id", ""),
                                "name": blk.get("name", ""),
                                "json": "",
                            }

                    elif etype == "content_block_delta":
                        delta = ev.get("delta") or {}
                        if delta.get("type") == "text_delta":
                            chunk = delta.get("text", "")
                            text_parts.append(chunk)
                            if on_text:
                                await on_text(chunk)
                        elif delta.get("type") == "input_json_delta":
                            slot = blocks.get(ev.get("index", 0))
                            if slot is not None:
                                slot["json"] += delta.get("partial_json", "")

                    elif etype == "message_delta":
                        stop_reason = (ev.get("delta") or {}).get("stop_reason") or stop_reason
                        if u := ev.get("usage"):
                            usage = Usage(
                                prompt_tokens=usage.prompt_tokens or u.get("input_tokens", 0),
                                completion_tokens=u.get("output_tokens", usage.completion_tokens),
                            )

                    elif etype == "error":
                        raise ProviderError(str(ev.get("error"))[:300])
        except Exception as exc:
            if isinstance(exc, ProviderError):
                raise
            raise ProviderUnavailable(f"stream failed: {exc}") from exc

        tool_calls: list[ToolCall] = []
        for idx in sorted(blocks):
            slot = blocks[idx]
            try:
                args = json.loads(slot["json"] or "{}")
            except json.JSONDecodeError:
                args = {"__raw__": slot["json"]}
            tool_calls.append(ToolCall(name=slot["name"], arguments=args, id=slot["id"]))

        return LLMResponse(
            message=Message(
                role="assistant", content="".join(text_parts), tool_calls=tool_calls
            ),
            usage=usage,
            finish_reason="tool_calls" if tool_calls else stop_reason,
            model=model,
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
        queue: list[str] = []

        async def collect(chunk: str) -> None:
            queue.append(chunk)

        resp = await self.complete_streaming(
            messages, tools, temperature=temperature, max_tokens=max_tokens, on_text=collect
        )
        for chunk in queue:
            yield Delta(text=chunk)
        if resp.message.tool_calls:
            yield Delta(tool_call_partial=True)
        yield Delta(done=True)
