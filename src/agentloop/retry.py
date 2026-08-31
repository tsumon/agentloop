"""指数退避 + full jitter 的重试。

刻意做得很小，零依赖。有两个设计选择值得在 code review 上辩护：

* **只重试 `retryable` 的异常。** 这个判断落在异常类上（见 `errors.py`），
  而不是对错误消息做正则匹配，所以新加一个 provider 不需要动这个文件。
* **用 full jitter，不用 equal jitter。** `sleep = random(0, min(cap, base*2^n))`。
  一批请求同时撞上 429 的时候，equal jitter 仍然让它们保持部分同步；full jitter
  才是真正把它们摊开。而且不花任何代价。

provider 返回的 `Retry-After` 永远压过我们自己算的退避——服务端比我们清楚。
"""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass
from typing import Awaitable, Callable, TypeVar

from .errors import ProviderError, RateLimited

T = TypeVar("T")


@dataclass
class RetryPolicy:
    max_attempts: int = 4
    base_delay: float = 0.5
    max_delay: float = 20.0
    multiplier: float = 2.0
    jitter: bool = True

    def delay_for(self, attempt: int) -> float:
        """`attempt` 从 1 开始：指的是第 N 次失败*之后*等多久。"""
        raw = min(self.max_delay, self.base_delay * (self.multiplier ** (attempt - 1)))
        return random.uniform(0, raw) if self.jitter else raw


async def with_retry(
    fn: Callable[[], Awaitable[T]],
    policy: RetryPolicy | None = None,
    *,
    on_retry: Callable[[int, float, BaseException], None] | None = None,
) -> T:
    """跑 `fn`，对瞬时性的 provider 故障做重试。

    `on_retry(attempt, delay, exc)` 是个钩子，让 tracer 能把退避记成一个可见的
    事件——悄悄发生的重试，是你事后没法从追踪里排查的重试。
    """
    p = policy or RetryPolicy()
    last: BaseException | None = None

    for attempt in range(1, p.max_attempts + 1):
        try:
            return await fn()
        except ProviderError as exc:
            last = exc
            if not exc.retryable or attempt == p.max_attempts:
                raise
            delay = getattr(exc, "retry_after", None)
            if delay is None:
                delay = p.delay_for(attempt)
            delay = min(float(delay), p.max_delay)
            if on_retry:
                on_retry(attempt, delay, exc)
            await asyncio.sleep(delay)
        except (asyncio.TimeoutError, ConnectionError, OSError) as exc:
            # 网络层的故障永远不会以 ProviderError 的形式到我们这里，因为它们
            # 发生在 HTTP 客户端自己那套错误映射的下面一层。
            last = exc
            if attempt == p.max_attempts:
                raise
            delay = p.delay_for(attempt)
            if on_retry:
                on_retry(attempt, delay, exc)
            await asyncio.sleep(delay)

    assert last is not None
    raise last


def retry_after_seconds(headers: dict[str, str]) -> float | None:
    """解析 `Retry-After`（只认秒数形式；HTTP-date 在这里很罕见）。"""
    for key in ("retry-after", "Retry-After", "x-ratelimit-reset-after"):
        if key in headers:
            try:
                return float(headers[key])
            except (TypeError, ValueError):
                continue
    return None


def rate_limited_from(status: int, headers: dict[str, str], body: str) -> RateLimited:
    return RateLimited(
        f"rate limited ({status}): {body[:200]}",
        retry_after=retry_after_seconds(headers),
        status=status,
    )
