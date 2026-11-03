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

    #: 自部署：模型跑在你自己的机器/集群上。影响三件事——
    #: 1. 不参与自动探测（没有 key 可以探，而且探测意味着一次阻塞连接）
    #: 2. 成本显示成「自部署」而不是 `$0.0000`（后者看起来像 bug）
    #: 3. `doctor` 会真去连一下：本地端点探活很便宜，而**「我的 vLLM 起来了吗」
    #:    正是自部署场景下第一个要问的问题**
    self_hosted: bool = False

    #: 原生 tool calling 是否可靠。自部署的开源模型这一项差异极大：有的完全不认
    #: `tools` 参数，有的认但吐出格式坏掉的 tool_call。设成 False 会让工厂套上
    #: 提示词式工具调用的兜底层（见 `prompted.py`）。
    native_tools: bool = True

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
    # -- 自部署 ------------------------------------------------------------- #
    #
    # 企业落地里这一档往往是唯一可选项：数据不许出内网，或者已经买了卡。
    # 这些条目都不参与自动探测——没有 key 可探，而想知道守护进程起没起来就得发一次
    # 阻塞连接，不该在 import 阶段干这种事。要用就显式指定。
    #
    # `AGENTLOOP_BASE_URL` 或 `<VENDOR>_BASE_URL` 可以把它们指到任意地址，
    # 所以下面的端口只是各家的默认值，不是限制。
    Vendor(
        "vllm",
        "",
        "http://localhost:8000/v1",
        "local-model",
        label="vLLM",
        self_hosted=True,
    ),
    Vendor(
        "ollama",
        "",
        "http://localhost:11434/v1",
        "qwen2.5:7b",
        context_window=32_000,
        label="Ollama",
        self_hosted=True,
    ),
    Vendor(
        "sglang",
        "",
        "http://localhost:30000/v1",
        "local-model",
        label="SGLang",
        self_hosted=True,
    ),
    Vendor(
        "lmdeploy",
        "",
        "http://localhost:23333/v1",
        "internlm2-chat-7b",
        context_window=32_000,
        label="LMDeploy",
        self_hosted=True,
    ),
    Vendor(
        "xinference",
        "",
        "http://localhost:9997/v1",
        "qwen2.5-instruct",
        context_window=32_000,
        label="Xinference",
        self_hosted=True,
    ),
    Vendor(
        # TGI 的 OpenAI 兼容层直到 2.0 才有，而且 tool calling 一直不稳，
        # 所以默认走提示词兜底。
        "tgi",
        "",
        "http://localhost:8080/v1",
        "tgi",
        context_window=32_000,
        label="TGI (HF)",
        self_hosted=True,
        native_tools=False,
    ),
    Vendor(
        # 兜底：任何 OpenAI 兼容的内网网关。配 AGENTLOOP_BASE_URL 使用。
        "local",
        "",
        "http://localhost:8000/v1",
        "local-model",
        label="自建 OpenAI 兼容端点",
        self_hosted=True,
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
                "self_hosted": v.self_hosted,
                "native_tools": v.native_tools,
                "base_url": v.base_url,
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
            "self_hosted": False,
            "native_tools": True,
            "base_url": "",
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
    spec = (spec or os.getenv("AGENTLOOP_PROVIDER") or "").strip()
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

    # `AGENTLOOP_BASE_URL` 是通吃的那个：自部署时你多半只是想把请求指到内网某个
    # 地址，而不关心它在 VENDORS 里叫什么名字。厂商专属的那个变量优先级更高。
    base_url = (
        os.getenv(f"{vendor.id.upper()}_BASE_URL", "").strip()
        or os.getenv("AGENTLOOP_BASE_URL", "").strip()
        or vendor.base_url
    )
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

    provider: Provider = OpenAICompatProvider(
        chosen_model,
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
        context_window=vendor.context_window,
        extra_headers=extra or None,
    )
    provider.id = vendor.id

    # 原生 tool calling 不可靠时，套上提示词兜底层。`AGENTLOOP_PROMPTED_TOOLS`
    # 让你在不改代码的情况下强制开关——自部署时你未必事先知道手上这个权重认不认
    # `tools` 参数，而这个答案往往要等到第一次 400 才揭晓。
    forced = os.getenv("AGENTLOOP_PROMPTED_TOOLS", "").strip().lower()
    use_prompted = vendor.native_tools is False
    if forced in ("1", "true", "yes", "on"):
        use_prompted = True
    elif forced in ("0", "false", "no", "off"):
        use_prompted = False

    if use_prompted:
        from .prompted import PromptedToolsProvider

        provider = PromptedToolsProvider(provider)

    return provider


def probe_endpoint(provider_id: str, base_url: str, timeout: float = 3.0) -> dict[str, object]:
    """去连一下 OpenAI 兼容端点的 `/models`，看它活着没有。

    只对自部署端点做这件事，而且是**同步阻塞**的——这是给 `doctor` 用的，那是个
    人在终端前等着看结果的场景。对云厂商不做：一次探测要花钱（哪怕很少），而且
    「key 对不对」和「服务通不通」是两个不同的问题，混在一起报会更难查。

    超时给得很短。本地端点要么几毫秒回，要么就是没起来，等三秒以上没有意义。
    """
    import httpx

    url = base_url.rstrip("/") + "/models"
    try:
        r = httpx.get(url, timeout=timeout)
    except httpx.ConnectError:
        return {"ok": False, "reason": "连接被拒绝——服务没起来，或者地址/端口不对"}
    except httpx.TimeoutException:
        return {"ok": False, "reason": f"{timeout}s 内无响应"}
    except Exception as exc:  # noqa: BLE001 - 探测失败不该让 doctor 崩掉
        return {"ok": False, "reason": f"{type(exc).__name__}: {exc}"}

    if r.status_code >= 400:
        return {"ok": False, "reason": f"HTTP {r.status_code}"}

    models: list[str] = []
    try:
        data = r.json().get("data") or []
        models = [m.get("id", "") for m in data if isinstance(m, dict)]
    except Exception:  # noqa: BLE001 - 端点活着但 /models 格式不标准，也算活着
        pass
    return {"ok": True, "models": models}


def describe_active(provider: Provider) -> dict[str, object]:
    info = provider.info()
    # `+prompted` 后缀来自提示词兜底层的包装。取原始 id 来判断是不是自部署，
    # 否则套了兜底层之后 vendor 就查不到了。
    raw_id = provider.id.split("+")[0]
    vendor = VENDORS_BY_ID.get(raw_id)
    return {
        "provider": provider.id,
        "model": info.name,
        "context_window": info.context_window,
        "is_mock": raw_id in ("mock", "replay"),
        "priced": bool(info.input_price or info.output_price),
        #: 自部署时成本是「已经付过的卡钱」，按 token 记账没有意义。
        #: 界面据此显示「自部署」而不是 `$0.0000`——后者看起来像是统计坏了。
        "self_hosted": bool(vendor and vendor.self_hosted),
        "prompted_tools": provider.id.endswith("+prompted"),
    }
