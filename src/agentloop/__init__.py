"""agentloop —— 一个小而诚实的 Agent 运行时。

一个手写的 ReAct 风格循环，跑在一层可插拔的 provider 之上。没有 LangChain，没有
藏起来的控制流：循环做的每一个决定，都是 `loop.py` 里你能一口气读完的一行代码。

这个包其余部分都围着这三个想法搭起来：

1. **核心与 provider 无关。** `types.Message` / `types.ToolCall` 是我们自己的，
   不是 OpenAI 的。线协议格式的生与死都关在 `providers/` 里面。
2. **一次运行永远因为一个具名的理由而结束。** 一共六种，都在 `StopReason` 里。
   「它就是停了」不在其中。
3. **所有东西都是事件。** Web 界面、JSONL tracer、测试套件，全都只是事件的 sink。
   可观测性不是事后拧上去的。

完全不需要 API key 的快速上手::

    import asyncio
    from agentloop import Agent, MockProvider, build_default_registry

    agent = Agent(MockProvider(), build_default_registry())
    result = asyncio.run(agent.run("What is 12.5% of 3,200?"))
    print(result.output, result.stop_reason)

有 key 的话，同一段代码会自动认环境里配好的东西::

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
    # 循环
    "Agent",
    "AgentConfig",
    "run_stream",
    # 类型
    "Delta",
    "Event",
    "LLMResponse",
    "Message",
    "RunResult",
    "ToolCall",
    "ToolResult",
    "Usage",
    # provider 层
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
    # 工具
    "SandboxConfig",
    "Tool",
    "ToolRegistry",
    "build_default_registry",
    "build_tool",
    "format_number",
    "json_schema_for",
    "safe_eval",
    # 重试
    "RetryPolicy",
    "with_retry",
    # 错误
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
