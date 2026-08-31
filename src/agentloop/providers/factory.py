"""Provider 工厂——整个「自带 key」的故事都在这里。

设计目标：`clone && run` 必须**零**配置就能跑，而换成真实的 key 又必须**零**
代码改动。这意味着 provider 的选择是数据，不是散落在应用各处的分支逻辑。

解析顺序：

1. 显式传入的 `spec` 参数（`"deepseek:deepseek-chat"`）
2. `AGENTLOOP_PROVIDER` 环境变量
3. `VENDORS` 里第一个 API key 在环境变量中存在的厂商
4. `mock`——永远能用，永远不碰网络

加一个厂商就是加一条 `Vendor` 记录。这条抽象到底有没有在干活，就看这一点。
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from ..errors import ProviderNotConfigured
from .anthropic import AnthropicProvider
from .base import Provider
from .mock import MockProvider, ReplayProvider
from .openai_compat import OpenAICompatProvider


@dataclass(frozen=True)
class Vendor:
    id: str
    env_key: str
    base_url: str
    default_model: str
    kind: str = "openai"  # "openai" | "anthropic"
    context_window: int = 128_000
    label: str = ""

    def display(self) -> str:
        return self.label or self.id


# 顺序有意义：这就是自动探测的优先级。
VENDORS: tuple[Vendor, ...] = (
    Vendor(
        "openai",
        "OPENAI_API_KEY",
        "https://api.openai.com/v1",
        "gpt-4o-mini",
        label="OpenAI",
    ),
    Vendor(
        "anthropic",
        "ANTHROPIC_API_KEY",
        "https://api.anthropic.com/v1",
        "claude-sonnet-4-20250514",
        kind="anthropic",
        context_window=200_000,
        label="Anthropic",
    ),
    Vendor(
        "deepseek",
        "DEEPSEEK_API_KEY",
        "https://api.deepseek.com/v1",
        "deepseek-chat",
        context_window=64_000,
        label="DeepSeek",
    ),
    Vendor(
        "moonshot",
        "MOONSHOT_API_KEY",
        "https://api.moonshot.cn/v1",
        "moonshot-v1-8k",
        context_window=8_000,
        label="Moonshot / Kimi",
    ),
    Vendor(
        "zhipu",
        "ZHIPU_API_KEY",
        "https://open.bigmodel.cn/api/paas/v4",
        "glm-4-plus",
        label="Zhipu / GLM",
    ),
    Vendor(
        "groq",
        "GROQ_API_KEY",
        "https://api.groq.com/openai/v1",
        "llama-3.3-70b-versatile",
        context_window=32_000,
        label="Groq",
    ),
    Vendor(
        "openrouter",
        "OPENROUTER_API_KEY",
        "https://openrouter.ai/api/v1",
        "anthropic/claude-3.5-sonnet",
        label="OpenRouter",
    ),
    Vendor(
        "together",
        "TOGETHER_API_KEY",
        "https://api.together.xyz/v1",
        "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        label="Together",
    ),
    # 本地运行时：不需要 key，所以永远不会被自动探测到（不阻塞就没法知道那个
    # 守护进程起没起来）。要用就显式指定。
    Vendor(
        "ollama",
        "",
        "http://localhost:11434/v1",
        "qwen2.5:7b",
        context_window=32_000,
        label="Ollama (local)",
    ),
    Vendor(
        "vllm",
        "",
        "http://localhost:8000/v1",
        "local-model",
        label="vLLM (local)",
    ),
)

VENDORS_BY_ID: dict[str, Vendor] = {v.id: v for v in VENDORS}


# --------------------------------------------------------------------------- #
# 探测
# --------------------------------------------------------------------------- #


def detect_vendor() -> Vendor | None:
    """环境里第一个带凭证的厂商，都没有就返回 None。"""
    for v in VENDORS:
        if v.env_key and os.getenv(v.env_key, "").strip():
            return v
    return None


def available_providers() -> list[dict[str, object]]:
    """给界面上的 provider 徽标和 `doctor` 命令做内省用。"""
    out: list[dict[str, object]] = []
    for v in VENDORS:
        out.append(
            {
                "id": v.id,
                "label": v.display(),
                "env_key": v.env_key or None,
                "configured": bool(v.env_key and os.getenv(v.env_key, "").strip()),
                "local": not v.env_key,
                "default_model": v.default_model,
            }
        )
    out.append(
        {
            "id": "mock",
            "label": "Offline mock",
            "env_key": None,
            "configured": True,
            "local": True,
            "default_model": "mock-1",
        }
    )
    return out


# --------------------------------------------------------------------------- #
# 构造
# --------------------------------------------------------------------------- #


def parse_spec(spec: str) -> tuple[str, str | None]:
    """`"deepseek:deepseek-chat"` -> `("deepseek", "deepseek-chat")`。

    模型名里本身就带冒号（`qwen2.5:7b`），所以只切一次。
    """
    spec = spec.strip()
    if not spec:
        return ("", None)
    if ":" not in spec:
        return (spec, None)
    vendor, model = spec.split(":", 1)
    return (vendor.strip(), model.strip() or None)


def build_provider(
    spec: str | None = None,
    *,
    model: str | None = None,
    allow_mock_fallback: bool = True,
    timeout: float = 90.0,
) -> Provider:
    """解析出一个 provider。只要 `allow_mock_fallback` 开着就绝不抛异常。"""
    spec = (spec or os.getenv("AGENTLOOP_PROVIDER", "")).strip()
    model = model or os.getenv("AGENTLOOP_MODEL", "").strip() or None

    if spec.startswith("replay:"):
        return ReplayProvider(spec.split(":", 1)[1])

    vendor_id, spec_model = parse_spec(spec) if spec else ("", None)
    model = spec_model or model

    if vendor_id == "mock":
        return MockProvider(model or "mock-1")

    vendor: Vendor | None
    if vendor_id:
        vendor = VENDORS_BY_ID.get(vendor_id)
        if vendor is None:
            raise ProviderNotConfigured(
                f"unknown provider {vendor_id!r}; known: "
                f"{', '.join(sorted(VENDORS_BY_ID))}, mock"
            )
    else:
        vendor = detect_vendor()

    if vendor is None:
        if allow_mock_fallback:
            return MockProvider()
        raise ProviderNotConfigured(
            "no API key found. Set one of: "
            + ", ".join(v.env_key for v in VENDORS if v.env_key)
        )

    api_key = os.getenv(vendor.env_key, "").strip() if vendor.env_key else "not-needed"
    if vendor.env_key and not api_key:
        if allow_mock_fallback:
            return MockProvider()
        raise ProviderNotConfigured(f"{vendor.env_key} is not set")

    base_url = os.getenv(f"{vendor.id.upper()}_BASE_URL", "").strip() or vendor.base_url
    chosen_model = model or vendor.default_model

    if vendor.kind == "anthropic":
        return AnthropicProvider(
            chosen_model,
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            context_window=vendor.context_window,
        )

    extra: dict[str, str] = {}
    if vendor.id == "openrouter":
        # 可选，但礼貌一点；OpenRouter 用这两个头做来源归属。
        extra["HTTP-Referer"] = "https://github.com/agentloop"
        extra["X-Title"] = "agentloop"

    provider = OpenAICompatProvider(
        chosen_model,
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
        context_window=vendor.context_window,
        extra_headers=extra or None,
    )
    provider.id = vendor.id
    return provider


def describe_active(provider: Provider) -> dict[str, object]:
    info = provider.info()
    return {
        "provider": provider.id,
        "model": info.name,
        "context_window": info.context_window,
        "is_mock": provider.id in ("mock", "replay"),
        "priced": bool(info.input_price or info.output_price),
    }
