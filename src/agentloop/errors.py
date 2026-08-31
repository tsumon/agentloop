"""错误分类。

循环对错误的处理分三档：值得重试的、值得告诉模型的、以及致命的。把这个判断
放在异常类型里（而不是在调用点对错误消息做字符串匹配），正是 `retry.py` 里的
重试策略能做到 provider 无关的原因。
"""

from __future__ import annotations


class AgentLoopError(Exception):
    """本包抛出的所有异常的基类。"""


# --------------------------------------------------------------------------- #
# provider 错误
# --------------------------------------------------------------------------- #


class ProviderError(AgentLoopError):
    """跟模型通信时出了问题。"""

    retryable: bool = False

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class RateLimited(ProviderError):
    """429 / 配额耗尽。任何时候都值得退避重试。"""

    retryable = True

    def __init__(self, message: str, *, retry_after: float | None = None, status: int | None = 429) -> None:
        super().__init__(message, status=status)
        self.retry_after = retry_after


class ProviderUnavailable(ProviderError):
    """5xx、连接被重置、DNS 失败——默认当成瞬时故障。"""

    retryable = True


class AuthError(ProviderError):
    """凭证错误或缺失。重试没有任何用。"""

    retryable = False


class BadRequest(ProviderError):
    """我们发过去的东西被 provider 拒了（上下文太长、schema 不合法）。"""

    retryable = False


class ProviderNotConfigured(AgentLoopError):
    """请求的 provider 没有可用凭证。

    由工厂函数抛出而不是 provider 自己抛，这样调用方可以回退到 mock provider，
    demo 照样跑得起来。
    """


# --------------------------------------------------------------------------- #
# 工具错误
# --------------------------------------------------------------------------- #


class ToolError(AgentLoopError):
    """在工具内部抛出。作为一条观察呈现*给模型*，而不是作为崩溃丢给用户——
    模型通常有能力自己纠正。"""


class ToolNotFound(ToolError):
    pass


class ToolValidationError(ToolError):
    """参数没通过 schema 校验，工具函数体还没跑。"""


class ToolTimeout(ToolError):
    pass


class ToolDenied(ToolError):
    """被策略拦下（未获批准的副作用、路径逃逸、被禁的 host）。"""


# --------------------------------------------------------------------------- #
# 循环控制
# --------------------------------------------------------------------------- #


class BudgetExceeded(AgentLoopError):
    """步数 / token / 墙钟预算用尽。"""

    def __init__(self, message: str, *, kind: str) -> None:
        super().__init__(message)
        self.kind = kind  # "max_steps" | "token_budget" | "timeout"
