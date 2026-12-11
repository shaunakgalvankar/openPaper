# Copyright 2026 Shaunak Galvankar
# SPDX-License-Identifier: Apache-2.0
"""Claude, through Anthropic's own Messages API."""

import base64
import os
from typing import List, Set

import anthropic

from utils.llm.media import adapt_parts
from utils.llm.providers import Provider, api_key
from utils.llm.types import Completion, FatalLLMError, Request

# These models may decline a request on safety grounds (biology papers are the likely
# case here). With fallbacks on, the API retries on another Claude model by itself.
_FALLBACK_MODELS = (
    "claude-fable-5-1", "claude-fable-5-2", "claude-opus-5", "claude-sonnet-5-5",
)  # fmt: skip
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicBackend:
    def __init__(self, provider: Provider):
        self.provider = provider
        # Without a key, the SDK can still find an `ant auth login` profile.
        key = api_key(provider) if os.environ.get("ANTHROPIC_API_KEY") else None
        self.client = anthropic.Anthropic(
            api_key=key, timeout=float(os.environ.get("LLM_TIMEOUT", 1800)), max_retries=0
        )

    def list_models(self) -> List[str]:
        return [m.id for m in self.client.models.list()]

    def complete(self, request: Request, quirks: Set[str]) -> Completion:
        content = []
        parts = adapt_parts(
            request, images="no_images" not in quirks, pdfs="no_pdf" not in quirks
        )
        for p in parts:
            if p.is_text:
                if p.text.strip():  # empty text blocks are rejected
                    content.append({"type": "text", "text": p.text})
            else:
                content.append(
                    {
                        "type": "document" if p.is_pdf else "image",
                        "source": {
                            "type": "base64",
                            "media_type": p.mime_type,
                            "data": base64.b64encode(p.data).decode(),
                        },
                    }
                )

        # Sampling settings are left out: the API no longer accepts them.
        kwargs = {
            "model": request.model,
            "max_tokens": 8192
            if "no_max_tokens" in quirks
            else request.max_tokens or self.provider.max_output,
            "messages": [{"role": "user", "content": content}],
        }
        if request.system:
            kwargs["system"] = request.system
        effort = os.environ.get("LLM_REASONING_EFFORT", "").strip()
        if effort and "no_effort" not in quirks:
            kwargs["output_config"] = {"effort": effort}

        messages = self.client.messages
        if request.model.startswith(_FALLBACK_MODELS) and "no_fallbacks" not in quirks:
            messages = self.client.beta.messages
            kwargs["betas"] = [_FALLBACK_BETA]
            kwargs["fallbacks"] = "default"

        try:
            with messages.stream(**kwargs) as stream:
                message = stream.get_final_message()
        except TypeError as e:
            if "authentication" in str(e):
                raise FatalLLMError("Set ANTHROPIC_API_KEY in .env to use Claude.") from e
            raise

        if message.stop_reason == "refusal":
            raise FatalLLMError(
                f"{request.model} declined this request on safety grounds. Try another model."
            )
        text = "".join(b.text for b in message.content if b.type == "text")
        return Completion(
            text, message.stop_reason, message.usage.input_tokens, message.usage.output_tokens
        )
