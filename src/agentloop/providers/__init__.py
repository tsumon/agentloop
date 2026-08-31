"""Provider 层：所有跟厂商相关的东西都关在这条边界后面。

`openai_compat` 和 `anthropic` 这里*故意*没 import。它们会拉进 `httpx`，而且
只有配了 key 才用得上，所以 import 这个包既便宜、又不会在一台只跑 mock provider
的机器上失败。`factory.build_provider` 会惰性 import 它们。
"""

from .base import ModelInfo, Provider, approx_tokens, count_message_tokens
from .factory import (
    Vendor,
    available_providers,
    build_provider,
    describe_active,
    detect_vendor,
    parse_spec,
)
from .mock import MockProvider, ReplayProvider

__all__ = [
    "ModelInfo",
    "MockProvider",
    "Provider",
    "ReplayProvider",
    "Vendor",
    "approx_tokens",
    "available_providers",
    "build_provider",
    "count_message_tokens",
    "describe_active",
    "detect_vendor",
    "parse_spec",
]
