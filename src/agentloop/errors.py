"""Error taxonomy.

The loop treats errors differently depending on whether they are worth a retry,
worth telling the model about, or fatal.  Keeping that decision in the exception
type (instead of string-matching messages at the call site) is what makes the
retry policy in `retry.py` provider-agnostic.
"""

from __future__ import annotations


class AgentLoopError(Exception):
    """Base class for everything this package raises."""


# --------------------------------------------------------------------------- #
# provider errors
# --------------------------------------------------------------------------- #


class ProviderError(AgentLoopError):
    """Something went wrong talking to the model."""

    retryable: bool = False

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class RateLimited(ProviderError):
    """429 / quota exhausted. Always worth backing off."""

    retryable = True

    def __init__(self, message: str, *, retry_after: float | None = None, status: int | None = 429) -> None:
        super().__init__(message, status=status)
        self.retry_after = retry_after


class ProviderUnavailable(ProviderError):
    """5xx, connection reset, DNS failure — transient by assumption."""

    retryable = True


class AuthError(ProviderError):
    """Bad or missing credentials. Retrying will not help."""

    retryable = False


class BadRequest(ProviderError):
    """We sent something the provider rejected (context too long, bad schema)."""

    retryable = False


class ProviderNotConfigured(AgentLoopError):
    """No usable credentials for the requested provider.

    Raised by the factory rather than the provider so the caller can fall back
    to the mock provider and still show a working demo.
    """


# --------------------------------------------------------------------------- #
# tool errors
# --------------------------------------------------------------------------- #


class ToolError(AgentLoopError):
    """Raised inside a tool. Surfaced *to the model* as an observation, not to
    the user as a crash — the model is usually able to correct itself."""


class ToolNotFound(ToolError):
    pass


class ToolValidationError(ToolError):
    """Arguments failed schema validation before the tool body ran."""


class ToolTimeout(ToolError):
    pass


class ToolDenied(ToolError):
    """Blocked by policy (unapproved side effect, path escape, blocked host)."""


# --------------------------------------------------------------------------- #
# loop control
# --------------------------------------------------------------------------- #


class BudgetExceeded(AgentLoopError):
    """Step / token / wall-clock budget ran out."""

    def __init__(self, message: str, *, kind: str) -> None:
        super().__init__(message)
        self.kind = kind  # "max_steps" | "token_budget" | "timeout"
