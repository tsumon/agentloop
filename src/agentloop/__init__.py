"""agentloop — a small, honest agent runtime.

A hand-written ReAct-style loop over a pluggable provider layer. No LangChain,
no hidden control flow: every decision the loop makes is a line of code in
`loop.py` that you can read in one sitting.

The three ideas the rest of the package is built around:

1. **The core is provider-neutral.** `types.Message` / `types.ToolCall` are ours,
   not OpenAI's. Wire formats live and die inside `providers/`.
2. **A run always ends for a named reason.** Six of them, in `StopReason`.
   "It just stopped" is not one.
3. **Everything is an event.** The web UI, the JSONL tracer and the test suite
   are all just event sinks. Observability is not bolted on.

Quick start with no API key at all::

    import asyncio
    from agentloop import Agent, MockProvider, build_default_registry

    agent = Agent(MockProvider(), build_default_registry())
    result = asyncio.run(agent.run("What is 12.5% of 3,200?"))
    print(result.output, result.stop_reason)

With a key, the same code picks up whatever is in the environment::

    from agentloop import build_provider
    agent = Agent(build_provider(), build_default_registry())
"""

from __future__ import annotations

from .errors import (
    AgentLoopError,
    AuthError,
    BadRequest,
    BudgetExceeded,
    ProviderError,
    ProviderNotConfigured,
    ProviderUnavailable,
    RateLimited,
    ToolDenied,
    ToolError,
    ToolNotFound,
    ToolTimeout,
    ToolValidationError,
)
from .loop import Agent, AgentConfig, run_stream
from .providers.base import ModelInfo, Provider, approx_tokens, count_message_tokens
from .providers.factory import (
    available_providers,
    build_provider,
    describe_active,
    detect_vendor,
)
from .providers.mock import MockProvider, ReplayProvider
from .retry import RetryPolicy, with_retry
from .tools.builtins import SandboxConfig, build_default_registry
from .tools.registry import Tool, ToolRegistry, build_tool, json_schema_for
from .tools.safe_math import format_number, safe_eval
from .types import (
    Delta,
    Event,
    LLMResponse,
    Message,
    RunResult,
    ToolCall,
    ToolResult,
    Usage,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # loop
    "Agent",
    "AgentConfig",
    "run_stream",
    # types
    "Delta",
    "Event",
    "LLMResponse",
    "Message",
    "RunResult",
    "ToolCall",
    "ToolResult",
    "Usage",
    # providers
    "ModelInfo",
    "Provider",
    "MockProvider",
    "ReplayProvider",
    "approx_tokens",
    "available_providers",
    "build_provider",
    "count_message_tokens",
    "describe_active",
    "detect_vendor",
    # tools
    "SandboxConfig",
    "Tool",
    "ToolRegistry",
    "build_default_registry",
    "build_tool",
    "format_number",
    "json_schema_for",
    "safe_eval",
    # retry
    "RetryPolicy",
    "with_retry",
    # errors
    "AgentLoopError",
    "AuthError",
    "BadRequest",
    "BudgetExceeded",
    "ProviderError",
    "ProviderNotConfigured",
    "ProviderUnavailable",
    "RateLimited",
    "ToolDenied",
    "ToolError",
    "ToolNotFound",
    "ToolTimeout",
    "ToolValidationError",
]
