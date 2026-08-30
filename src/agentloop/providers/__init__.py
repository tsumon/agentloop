"""Provider layer: everything vendor-specific lives behind this boundary.

`openai_compat` and `anthropic` are deliberately *not* imported here. They pull
in `httpx` and only matter when a key is present, so importing this package
stays cheap and cannot fail on a machine that only ever runs the mock provider.
`factory.build_provider` imports them lazily.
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
