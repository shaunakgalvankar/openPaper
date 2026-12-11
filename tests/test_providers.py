import pytest

from utils.llm import providers as P


@pytest.mark.parametrize(
    "spec, expected",
    [
        ("anthropic/claude-opus-5-5", "anthropic/claude-opus-5-5"),
        ("claude", "anthropic/claude-opus-5-5"),  # a provider alone: its default model
        ("grok", "xai/grok-4.7"),
        ("ollama/qwen3.6:latest", "ollama/qwen3.6:latest"),
        ("groq/openai/gpt-oss-120b", "groq/openai/gpt-oss-120b"),  # slashes in the model
        ("openrouter/qwen/qwen4-max", "openrouter/qwen/qwen4-max"),
        ("gemini-3.1-pro-preview", "gemini/gemini-3.1-pro-preview"),  # plain names
        ("gpt-6.2-sol", "openai/gpt-6.2-sol"),
        ("o3", "openai/o3"),
        ("claude-sonnet-5-5", "anthropic/claude-sonnet-5-5"),
        ("deepseek-v4-pro", "deepseek/deepseek-v4-pro"),
        ("kimi-k3", "kimi/kimi-k3"),
        ("glm-5.4", "glm/glm-5.4"),
        ("vllm", "vllm/"),  # ask the server
        ("trtllm", "tensorrt/"),
    ],
)
def test_resolve(spec, expected):
    assert str(P.resolve(spec)) == expected


def test_ambiguous_name_is_an_error_with_advice():
    with pytest.raises(ValueError, match="ollama/llama3:8b"):
        P.resolve("llama3:8b")


def test_ambiguous_name_goes_to_the_custom_server_if_there_is_one(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://gpu-node:9000/v1")
    assert str(P.resolve("llama3:8b")) == "custom/llama3:8b"


def test_default_model_order(monkeypatch):
    with pytest.raises(ValueError, match="orchestra.py setup"):
        P.default_model()
    monkeypatch.setenv("DEEPSEEK_API_KEY", "k")
    assert P.default_model().startswith("deepseek/")
    monkeypatch.setenv("LLM_BASE_URL", "http://gpu-node:9000/v1")
    assert P.default_model() == "custom"
    monkeypatch.setenv("PAPER_MODEL", "ollama/x")
    assert P.default_model() == "ollama/x"


def test_empty_key_counts_as_missing(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")  # as copied from .env.example
    assert P.autodetected() == []


def test_diagrams_stay_with_the_chosen_provider(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    assert P.default_image_model("openai/gpt-6.2-sol").startswith("openai/")
    # An OpenAI key is set, but the user chose a local model: nothing may be sent out.
    assert P.default_image_model("ollama/qwen3.6") == "code"
    monkeypatch.setenv("PAPER_IMAGE_MODEL", "openai/gpt-image-2")
    assert P.default_image_model("ollama/qwen3.6") == "openai/gpt-image-2"


@pytest.mark.parametrize(
    "value, expected",
    [
        (None, "http://localhost:11434"),
        ("gpu-node:11434", "http://gpu-node:11434"),
        ("0.0.0.0", "http://localhost:11434"),
        ("http://10.0.0.5:11434/v1", "http://10.0.0.5:11434"),
        ("https://ollama.com", "https://ollama.com"),
    ],
)
def test_ollama_url(monkeypatch, value, expected):
    if value:
        monkeypatch.setenv("OLLAMA_HOST", value)
    assert P.base_url(P.PROVIDERS["ollama"]) == expected


def test_local_urls(monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_HOST", "host.docker.internal")
    assert P.base_url(P.PROVIDERS["vllm"]) == "http://host.docker.internal:8000/v1"
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:9000/v1")  # as a user would write it
    assert P.base_url(P.PROVIDERS["custom"]) == "http://host.docker.internal:9000/v1"
    assert P.base_url(P.PROVIDERS["openai"]) == "https://api.openai.com/v1"
    monkeypatch.setenv("VLLM_BASE_URL", "http://node7:8000/v1/")
    assert P.base_url(P.PROVIDERS["vllm"]) == "http://node7:8000/v1"


def test_azure_url(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://me.openai.azure.com/")
    assert P.base_url(P.PROVIDERS["azure"]) == "https://me.openai.azure.com/openai/v1"


def test_registry_is_consistent():
    aliases = [a for p in P.PROVIDERS.values() for a in p.aliases]
    assert len(aliases) == len(set(aliases))
    assert not set(aliases) & set(P.PROVIDERS)
    for p in P.PROVIDERS.values():
        assert p.kind in ("openai", "anthropic", "gemini", "ollama")
        assert p.key_envs
        if p.image_model:
            assert p.image_api in ("gemini", "images", "chat")
