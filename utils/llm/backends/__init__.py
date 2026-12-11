# Copyright 2026 Shaunak Galvankar
# SPDX-License-Identifier: Apache-2.0
import threading

from utils.llm.providers import Provider

_backends = {}
_lock = threading.Lock()


def get_backend(provider: Provider):
    """The shared client for a provider, created on first use."""
    with _lock:
        if provider.name not in _backends:
            if provider.kind == "anthropic":
                from utils.llm.backends.anthropic_backend import AnthropicBackend as Backend
            elif provider.kind == "gemini":
                from utils.llm.backends.gemini_backend import GeminiBackend as Backend
            elif provider.kind == "ollama":
                from utils.llm.backends.ollama_backend import OllamaBackend as Backend
            else:
                from utils.llm.backends.openai_backend import OpenAIBackend as Backend
            _backends[provider.name] = Backend(provider)
        return _backends[provider.name]


def reset_backends():
    """Forgets every client, so changed keys and URLs take effect."""
    with _lock:
        _backends.clear()
