"""Retry with exponential backoff + full jitter.

Deliberately small and dependency-free. Two design notes worth defending in a
review:

* **Only `retryable` exceptions are retried.** The decision lives in the
  exception class (see `errors.py`), not in a regex over the message, so adding
  a provider does not mean touching this file.
* **Full jitter, not equal jitter.** `sleep = random(0, min(cap, base*2^n))`.
  When a burst of requests hits a 429 together, equal jitter still leaves them
  partially synchronised; full jitter spreads them out properly. Costs nothing.

`Retry-After` from the provider always wins over our computed backoff — the
server knows better than we do.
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
        """`attempt` is 1-based: the delay *after* the Nth failure."""
        raw = min(self.max_delay, self.base_delay * (self.multiplier ** (attempt - 1)))
        return random.uniform(0, raw) if self.jitter else raw


async def with_retry(
    fn: Callable[[], Awaitable[T]],
    policy: RetryPolicy | None = None,
    *,
    on_retry: Callable[[int, float, BaseException], None] | None = None,
) -> T:
    """Run `fn`, retrying transient provider failures.

    `on_retry(attempt, delay, exc)` is a hook so the tracer can record backoff
    as a visible event — retries that happen silently are retries you cannot
    debug from a trace.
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
            # Network-layer failures never reach us as ProviderError because they
            # happen below the HTTP client's own error mapping.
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
    """Parse `Retry-After` (delta-seconds form only; HTTP-date is rare here)."""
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
