# Copyright 2026 Shaunak Galvankar
# SPDX-License-Identifier: Apache-2.0
"""Every provider and local server that speaks the OpenAI chat completions API."""

import base64
import os
from typing import List, Set

import requests
from openai import OpenAI

from utils.llm.media import adapt_parts
from utils.llm.providers import Provider, api_key, base_url
from utils.llm.types import Completion, FatalLLMError, ImageResult, Part, Request

_SIZES = {"landscape": "1536x1024", "portrait": "1024x1536", "square": "1024x1024"}


def data_url(part: Part) -> str:
    return f"data:{part.mime_type};base64,{base64.b64encode(part.data).decode()}"


class OpenAIBackend:
    def __init__(self, provider: Provider):
        self.provider = provider
        url = base_url(provider)
        if not url:
            needed = "AZURE_OPENAI_ENDPOINT" if provider.name == "azure" else "LLM_BASE_URL"
            raise FatalLLMError(f"Set {needed} in .env to use {provider.label}.")
        key = api_key(provider)
        if not key and not provider.is_local:
            raise FatalLLMError(f"Set {provider.key_envs[0]} in .env to use {provider.label}.")
        headers = {}
        if provider.name == "openrouter":
            headers["X-Title"] = "PaperOrchestra"
        self.client = OpenAI(
            api_key=key or "not-needed",
            base_url=url,
            timeout=float(os.environ.get("LLM_TIMEOUT", 1800)),
            max_retries=0,  # utils.llm.client does the retrying
            default_headers=headers,
        )

    def list_models(self) -> List[str]:
        return [m.id for m in self.client.models.list()]

    def _parts(self, request: Request, quirks: Set[str]) -> List[Part]:
        return adapt_parts(
            request,
            images="no_images" not in quirks,
            pdfs=self.provider.native_pdf and "no_pdf" not in quirks,
        )

    def complete(self, request: Request, quirks: Set[str]) -> Completion:
        if "responses_api" in quirks:
            return self._complete_responses(request, quirks)

        parts = self._parts(request, quirks)
        system = request.system
        if system and "no_system" in quirks:
            parts = [Part(text=system)] + parts
            system = None

        # Plain strings are understood by every server, so only use a list for media.
        if all(p.is_text for p in parts):
            content = "\n\n".join(p.text for p in parts)
        else:
            content = []
            for p in parts:
                if p.is_text:
                    content.append({"type": "text", "text": p.text})
                elif p.is_pdf:
                    content.append(
                        {
                            "type": "file",
                            "file": {"filename": "paper.pdf", "file_data": data_url(p)},
                        }
                    )
                else:
                    content.append({"type": "image_url", "image_url": {"url": data_url(p)}})

        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": content})
        kwargs = {"model": request.model, "messages": messages}

        if (
            request.temperature is not None
            and self.provider.send_temperature
            and "no_temperature" not in quirks
        ):
            kwargs["temperature"] = request.temperature
        token_param = self.provider.token_param
        if "max_completion_tokens" in quirks:
            token_param = "max_completion_tokens"
        limit = request.max_tokens or (self.provider.max_output if token_param else None)
        if limit and "no_max_tokens" not in quirks:
            kwargs[token_param or "max_tokens"] = limit
        effort = os.environ.get("LLM_REASONING_EFFORT", "").strip()
        if effort and "no_effort" not in quirks:
            kwargs["reasoning_effort"] = effort

        if "no_stream" in quirks:
            response = self.client.chat.completions.create(**kwargs)
            choice = response.choices[0]
            usage = response.usage
            return Completion(
                _content_text(choice.message.content),
                choice.finish_reason,
                getattr(usage, "prompt_tokens", 0) or 0,
                getattr(usage, "completion_tokens", 0) or 0,
            )

        # Streaming keeps long generations alive through proxies and slow local servers.
        if "no_stream_options" not in quirks:
            kwargs["stream_options"] = {"include_usage": True}
        text, finish, tokens_in, tokens_out = [], None, 0, 0
        with self.client.chat.completions.create(stream=True, **kwargs) as stream:
            for chunk in stream:
                if getattr(chunk, "usage", None):
                    tokens_in = chunk.usage.prompt_tokens or tokens_in
                    tokens_out = chunk.usage.completion_tokens or tokens_out
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                if choice.delta and choice.delta.content:
                    text.append(_content_text(choice.delta.content))
                finish = choice.finish_reason or finish
        return Completion("".join(text), finish, tokens_in, tokens_out)

    def _complete_responses(self, request: Request, quirks: Set[str]) -> Completion:
        """For models that are only served by the newer Responses API."""
        content = []
        for p in self._parts(request, quirks):
            if p.is_text:
                content.append({"type": "input_text", "text": p.text})
            elif p.is_pdf:
                content.append(
                    {"type": "input_file", "filename": "paper.pdf", "file_data": data_url(p)}
                )
            else:
                content.append({"type": "input_image", "image_url": data_url(p)})
        kwargs = {}
        if request.system:
            kwargs["instructions"] = request.system
        effort = os.environ.get("LLM_REASONING_EFFORT", "").strip()
        if effort and "no_effort" not in quirks:
            kwargs["reasoning"] = {"effort": effort}
        response = self.client.responses.create(
            model=request.model, input=[{"role": "user", "content": content}], **kwargs
        )
        usage = response.usage
        return Completion(
            response.output_text,
            "length" if response.status == "incomplete" else "stop",
            getattr(usage, "input_tokens", 0) or 0,
            getattr(usage, "output_tokens", 0) or 0,
        )

    def generate_image(self, model: str, prompt: str, aspect_ratio: str) -> ImageResult:
        if self.provider.image_api == "chat":
            response = self.client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                extra_body={
                    "modalities": ["image", "text"],
                    "image_config": {"aspect_ratio": aspect_ratio},
                },
            )
            images = (response.choices[0].message.model_extra or {}).get("images") or []
            if not images:
                raise ValueError(f"{model} returned no image")
            return _fetch_image(images[0]["image_url"]["url"])

        kwargs = {}
        if self.provider.name == "xai":
            kwargs["extra_body"] = {"aspect_ratio": aspect_ratio}
            kwargs["response_format"] = "b64_json"
        else:
            width, height = (float(x) for x in aspect_ratio.split(":"))
            shape = "square" if width == height else "landscape" if width > height else "portrait"
            kwargs["size"] = _SIZES[shape]
        response = self.client.images.generate(model=model, prompt=prompt, **kwargs)
        image = response.data[0]
        if image.b64_json:
            return ImageResult(base64.b64decode(image.b64_json))
        return _fetch_image(image.url)


def _content_text(content) -> str:
    """Some providers return content as a list of blocks instead of a string."""
    if isinstance(content, list):
        return "".join(
            (b.get("text") if isinstance(b, dict) else getattr(b, "text", "")) or ""
            for b in content
        )
    return content or ""


def _fetch_image(url: str) -> ImageResult:
    if url.startswith("data:"):
        header, _, encoded = url.partition(",")
        return ImageResult(base64.b64decode(encoded), header[5:].split(";")[0])
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    return ImageResult(response.content, response.headers.get("content-type", "image/png"))
