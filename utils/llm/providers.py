# Copyright 2026 Shaunak Galvankar
# SPDX-License-Identifier: Apache-2.0
"""Which model providers exist, and how to turn "provider/model" into a target.

Adding a provider that speaks the OpenAI chat API only takes one entry in
PROVIDERS. Every model is addressed as "<provider>/<model>", for example:

    anthropic/claude-opus-5-5     openrouter/qwen/qwen4-max
    ollama/qwen3.6                vllm              (asks the server what it serves)
"""

import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import dotenv

ENV_FILE = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.env"))
dotenv.load_dotenv(ENV_FILE)


@dataclass(frozen=True)
class Provider:
    name: str
    label: str
    kind: str = "openai"  # openai (any OpenAI-compatible API) | anthropic | gemini | ollama
    base_url: Optional[str] = None
    key_envs: Tuple[str, ...] = ()
    default_model: Optional[str] = None  # None: ask the server which model it serves
    aliases: Tuple[str, ...] = ()
    group: str = "cloud"  # cloud | china | gateway | local
    image_model: Optional[str] = None  # model that can draw diagrams, if it has one
    image_api: Optional[str] = None  # gemini | images | chat
    native_pdf: bool = False  # accepts PDF files directly
    send_temperature: bool = True
    token_param: Optional[str] = "max_tokens"  # None: let the server decide
    max_output: int = 32768
    concurrency: int = 8
    autodetect: bool = True  # may be picked just because its key is set
    key_url: str = ""

    @property
    def is_local(self) -> bool:
        return self.group == "local"

    @property
    def env_prefix(self) -> str:
        return self.name.upper().replace("-", "_")


def _local(name, label, port, kind="openai", path="/v1", concurrency=1, aliases=()):
    return Provider(
        name,
        label,
        kind=kind,
        base_url=f"http://localhost:{port}{path}",
        key_envs=(f"{name.upper()}_API_KEY",),
        aliases=aliases,
        group="local",
        token_param=None,
        concurrency=concurrency,
        autodetect=False,
    )


# Order matters: when PAPER_MODEL is not set, the first provider with a key wins.
PROVIDERS: Dict[str, Provider] = {
    p.name: p
    for p in [
        # --- Major labs ---
        Provider("anthropic", "Anthropic (Claude)", kind="anthropic",
                 key_envs=("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"),
                 default_model="claude-opus-5-5", aliases=("claude",),
                 native_pdf=True, send_temperature=False, max_output=64000,
                 key_url="https://console.anthropic.com/settings/keys"),
        Provider("openai", "OpenAI (GPT)", base_url="https://api.openai.com/v1",
                 key_envs=("OPENAI_API_KEY",), default_model="gpt-6.2-sol",
                 aliases=("gpt", "chatgpt"), image_model="gpt-image-2", image_api="images",
                 native_pdf=True, send_temperature=False,
                 token_param="max_completion_tokens", max_output=64000,
                 key_url="https://platform.openai.com/api-keys"),
        Provider("gemini", "Google (Gemini)", kind="gemini",
                 key_envs=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
                 default_model="gemini-3.1-pro-preview", aliases=("google", "vertex"),
                 image_model="gemini-3-pro-image", image_api="gemini",
                 native_pdf=True, token_param=None,
                 key_url="https://aistudio.google.com/apikey"),
        Provider("xai", "xAI (Grok)", base_url="https://api.x.ai/v1",
                 key_envs=("XAI_API_KEY",), default_model="grok-4.7", aliases=("grok",),
                 image_model="grok-imagine-image", image_api="images",
                 key_url="https://console.x.ai"),
        Provider("mistral", "Mistral", base_url="https://api.mistral.ai/v1",
                 key_envs=("MISTRAL_API_KEY",), default_model="mistral-large-latest",
                 key_url="https://console.mistral.ai/api-keys"),
        Provider("cohere", "Cohere", base_url="https://api.cohere.ai/compatibility/v1",
                 key_envs=("COHERE_API_KEY",), default_model="command-a-plus-05-2026",
                 key_url="https://dashboard.cohere.com/api-keys"),
        Provider("meta", "Meta (Muse)", base_url="https://api.meta.ai/v1",
                 key_envs=("META_MODEL_API_KEY", "META_API_KEY"),
                 default_model="muse-spark-1.3"),
        # --- Chinese labs (use the -cn name for a mainland-China account) ---
        Provider("deepseek", "DeepSeek", base_url="https://api.deepseek.com",
                 key_envs=("DEEPSEEK_API_KEY",), default_model="deepseek-v4-pro",
                 group="china", key_url="https://platform.deepseek.com/api_keys"),
        Provider("qwen", "Alibaba (Qwen)",
                 base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
                 key_envs=("DASHSCOPE_API_KEY", "QWEN_API_KEY"),
                 default_model="qwen4-max", aliases=("alibaba", "dashscope"), group="china",
                 key_url="https://modelstudio.console.alibabacloud.com"),
        Provider("qwen-cn", "Alibaba (Qwen), mainland China",
                 base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                 key_envs=("DASHSCOPE_API_KEY", "QWEN_API_KEY"),
                 default_model="qwen4-max", group="china", autodetect=False),
        Provider("kimi", "Moonshot (Kimi)", base_url="https://api.moonshot.ai/v1",
                 key_envs=("MOONSHOT_API_KEY", "KIMI_API_KEY"),
                 default_model="kimi-k3.1-pro", aliases=("moonshot", "moonshotai"),
                 group="china", send_temperature=False,
                 key_url="https://platform.moonshot.ai/console/api-keys"),
        Provider("kimi-cn", "Moonshot (Kimi), mainland China",
                 base_url="https://api.moonshot.cn/v1",
                 key_envs=("MOONSHOT_API_KEY", "KIMI_API_KEY"),
                 default_model="kimi-k3.1-pro", group="china", autodetect=False,
                 send_temperature=False),
        Provider("glm", "Z.ai (GLM)", base_url="https://api.z.ai/api/paas/v4",
                 key_envs=("ZAI_API_KEY", "ZHIPU_API_KEY"), default_model="glm-5.4",
                 aliases=("zai", "zhipu"), group="china",
                 key_url="https://z.ai/manage-apikey/apikey-list"),
        Provider("glm-cn", "Zhipu (GLM), mainland China",
                 base_url="https://open.bigmodel.cn/api/paas/v4",
                 key_envs=("ZHIPU_API_KEY", "ZAI_API_KEY"), default_model="glm-5.4",
                 group="china", autodetect=False),
        Provider("minimax", "MiniMax", base_url="https://api.minimax.io/v1",
                 key_envs=("MINIMAX_API_KEY",), default_model="MiniMax-M4", group="china",
                 key_url="https://platform.minimax.io"),
        Provider("minimax-cn", "MiniMax, mainland China",
                 base_url="https://api.minimax.cn/v1", key_envs=("MINIMAX_API_KEY",),
                 default_model="MiniMax-M4", group="china", autodetect=False),
        Provider("stepfun", "StepFun", base_url="https://api.stepfun.ai/v1",
                 key_envs=("STEPFUN_API_KEY",), default_model="step-5", group="china"),
        Provider("doubao", "ByteDance (Doubao)",
                 base_url="https://ark.cn-beijing.volces.com/api/v3",
                 key_envs=("ARK_API_KEY", "DOUBAO_API_KEY"),
                 default_model="doubao-seed-2-1-pro-260915",
                 aliases=("volcengine", "ark"), group="china"),
        Provider("hunyuan", "Tencent (Hunyuan)", base_url="https://tokenhub.tencentmaas.com/v1",
                 key_envs=("TENCENT_TOKENHUB_API_KEY", "HUNYUAN_API_KEY"),
                 default_model="hy4", aliases=("tencent",), group="china"),
        Provider("mimo", "Xiaomi (MiMo)", base_url="https://api.xiaomimimo.com/v1",
                 key_envs=("XIAOMI_API_KEY", "MIMO_API_KEY"),
                 default_model="mimo-v2.6-pro", aliases=("xiaomi",), group="china"),
        # --- Gateways: one key, many models ---
        Provider("openrouter", "OpenRouter", base_url="https://openrouter.ai/api/v1",
                 key_envs=("OPENROUTER_API_KEY",),
                 default_model="anthropic/claude-sonnet-5.5", group="gateway",
                 image_model="google/gemini-3-pro-image", image_api="chat",
                 key_url="https://openrouter.ai/settings/keys"),
        Provider("together", "Together AI", base_url="https://api.together.xyz/v1",
                 key_envs=("TOGETHER_API_KEY",), default_model="Qwen/Qwen4-Max",
                 aliases=("togetherai",), group="gateway"),
        Provider("fireworks", "Fireworks AI", base_url="https://api.fireworks.ai/inference/v1",
                 key_envs=("FIREWORKS_API_KEY",),
                 default_model="accounts/fireworks/models/qwen4-max", group="gateway"),
        Provider("groq", "Groq", base_url="https://api.groq.com/openai/v1",
                 key_envs=("GROQ_API_KEY",), default_model="openai/gpt-oss-120b",
                 group="gateway", concurrency=2),
        Provider("cerebras", "Cerebras", base_url="https://api.cerebras.ai/v1",
                 key_envs=("CEREBRAS_API_KEY",), default_model="qwen-3.8-27b",
                 group="gateway", concurrency=2),
        Provider("deepinfra", "DeepInfra", base_url="https://api.deepinfra.com/v1/openai",
                 key_envs=("DEEPINFRA_API_KEY",), default_model="Qwen/Qwen4-Max",
                 group="gateway"),
        Provider("siliconflow", "SiliconFlow", base_url="https://api.siliconflow.com/v1",
                 key_envs=("SILICONFLOW_API_KEY",), default_model="zai-org/GLM-5.3",
                 group="gateway"),
        Provider("novita", "Novita AI", base_url="https://api.novita.ai/openai/v1",
                 key_envs=("NOVITA_API_KEY",), default_model="qwen/qwen4-max",
                 group="gateway"),
        Provider("nvidia", "NVIDIA NIM", base_url="https://integrate.api.nvidia.com/v1",
                 key_envs=("NVIDIA_API_KEY",), default_model="moonshotai/kimi-k3.1-pro",
                 aliases=("nim",), group="gateway", concurrency=2),
        Provider("huggingface", "Hugging Face", base_url="https://router.huggingface.co/v1",
                 key_envs=("HF_TOKEN", "HUGGINGFACE_API_KEY"),
                 default_model="Qwen/Qwen4-35B-A3B", aliases=("hf",), group="gateway",
                 autodetect=False),
        Provider("azure", "Azure OpenAI", base_url=None,
                 key_envs=("AZURE_OPENAI_API_KEY",), group="gateway",
                 send_temperature=False, token_param="max_completion_tokens",
                 autodetect=False),
        # --- Running on your own machine or cluster ---
        _local("ollama", "Ollama", 11434, kind="ollama", path=""),
        _local("lmstudio", "LM Studio", 1234, aliases=("lm-studio",)),
        _local("llamacpp", "llama.cpp server", 8080, aliases=("llama.cpp", "llama-server")),
        _local("vllm", "vLLM", 8000, concurrency=8),
        _local("sglang", "SGLang", 30000, concurrency=8),
        _local("tensorrt", "TensorRT-LLM (trtllm-serve)", 8000, concurrency=8,
               aliases=("tensorrt-llm", "trtllm", "trt")),
        # --- Anything else that speaks the OpenAI chat API ---
        Provider("custom", "Any OpenAI-compatible server (LLM_BASE_URL)",
                 key_envs=("LLM_API_KEY",), group="local", token_param=None,
                 concurrency=4, autodetect=False, aliases=("local",)),
    ]
}

_ALIASES = {alias: p.name for p in PROVIDERS.values() for alias in p.aliases}

# So plain names such as "gpt-6.2-sol" keep working without a prefix.
_NAME_PATTERNS = [
    (r"gemini", "gemini"),
    (r"(gpt-(?!oss)|chatgpt|o\d(-|$))", "openai"),
    (r"claude", "anthropic"),
    (r"grok", "xai"),
    (r"deepseek-(v\d|chat|reasoner|flash)", "deepseek"),
    (r"(kimi|moonshot)", "kimi"),
    (r"glm-", "glm"),
    (r"minimax-", "minimax"),
    (r"qwen\d*-(max|plus|turbo|flash)|qwen\d+(\.\d+)?-(max|plus|flash)", "qwen"),
    (r"(mistral-(large|medium|small)|magistral)", "mistral"),
]


@dataclass(frozen=True)
class ModelRef:
    provider: Provider
    model: str

    def __str__(self):
        return f"{self.provider.name}/{self.model}"


def get_provider(name: str) -> Optional[Provider]:
    key = name.strip().lower()
    return PROVIDERS.get(_ALIASES.get(key, key))


def _env(name: str) -> Optional[str]:
    value = os.environ.get(name, "").strip()
    return value or None


def api_key(provider: Provider) -> Optional[str]:
    for env in provider.key_envs:
        value = _env(env)
        if value:
            return value
    return None


def base_url(provider: Provider) -> Optional[str]:
    """Where a provider's API is."""
    url = _base_url(provider)
    host = _env("LOCAL_LLM_HOST")
    if url and host and provider.is_local:
        # Inside Docker, "localhost" is the container and not the user's computer.
        url = re.sub(r"//(localhost|127\.0\.0\.1)(?=[:/]|$)", f"//{host}", url)
    return url


def _base_url(provider: Provider) -> Optional[str]:
    if provider.name == "custom":
        return _env("LLM_BASE_URL")
    if provider.name == "azure":
        endpoint = _env("AZURE_OPENAI_ENDPOINT")
        if endpoint and "/openai/v1" not in endpoint:
            endpoint = endpoint.rstrip("/") + "/openai/v1"
        return endpoint
    override = _env(f"{provider.env_prefix}_BASE_URL")
    if provider.name == "ollama":
        override = override or _env("OLLAMA_HOST")
        if override:
            # OLLAMA_HOST is often written as "host:port", or 0.0.0.0 (a bind address).
            if "://" not in override:
                override = f"http://{override}"
            override = override.replace("//0.0.0.0", "//localhost")
            override = re.sub(r"/(v1|api)/?$", "", override)
            if not re.search(r":\d+", override.split("://", 1)[1]):
                override += ":11434" if override.startswith("http://") else ""
    if override:
        return override.rstrip("/")
    if provider.base_url:
        return provider.base_url
    return None


def is_configured(provider: Provider) -> bool:
    """True if the settings needed to call this provider are present."""
    if provider.name == "custom":
        return bool(base_url(provider))
    if provider.name == "azure":
        return bool(base_url(provider) and api_key(provider))
    if provider.is_local:
        return True
    if provider.name == "gemini" and _env("VERTEX_AI_PROJECT") and _env("VERTEX_AI_LOCATION"):
        return True
    return bool(api_key(provider))


def autodetected() -> List[Provider]:
    """Providers whose key is set, in order of preference."""
    found = [p for p in PROVIDERS.values() if p.autodetect and is_configured(p)]
    if _env("LLM_BASE_URL"):
        found.insert(0, PROVIDERS["custom"])
    return found


NOT_CONFIGURED = (
    "No model is configured. Run `python orchestra.py setup`, or put PAPER_MODEL and that "
    "provider's API key in .env (see .env.example). Run `python orchestra.py providers` to "
    "see what is supported."
)


def default_model() -> str:
    """The model to use when none was named: PAPER_MODEL, else the first configured key."""
    if _env("PAPER_MODEL"):
        return _env("PAPER_MODEL")
    for provider in autodetected():
        return (
            f"{provider.name}/{provider.default_model}"
            if provider.default_model
            else provider.name
        )
    raise ValueError(NOT_CONFIGURED)


def resolve(spec: Optional[str]) -> ModelRef:
    """Turns "provider/model", "provider" or a well-known model name into a ModelRef.

    A ModelRef with an empty model means "ask the server which model it serves".
    """
    spec = (spec or "").strip() or default_model()

    head, _, rest = spec.partition("/")
    provider = get_provider(head)
    if provider:
        return ModelRef(provider, rest or provider.default_model or "")

    for pattern, name in _NAME_PATTERNS:
        if re.match(pattern, spec, re.IGNORECASE):
            return ModelRef(PROVIDERS[name], spec)

    if _env("LLM_BASE_URL"):
        return ModelRef(PROVIDERS["custom"], spec)

    raise ValueError(
        f"Cannot tell which provider serves '{spec}'. Write it as provider/model, for "
        f"example ollama/{spec} or openrouter/{spec}. Providers: {', '.join(PROVIDERS)}"
    )


def default_image_model(writer_spec: Optional[str]) -> str:
    """The image model of the writer's own provider, or "code".

    Diagrams are never sent to a provider the user did not choose: with no image
    model available, the writer draws them as matplotlib code instead.
    """
    if _env("PAPER_IMAGE_MODEL"):
        return _env("PAPER_IMAGE_MODEL")
    provider = resolve(writer_spec).provider
    if provider.image_model:
        return f"{provider.name}/{provider.image_model}"
    return "code"
