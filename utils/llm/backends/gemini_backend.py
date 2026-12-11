# Copyright 2026 Google LLC
# Copyright 2026 Shaunak Galvankar
# SPDX-License-Identifier: Apache-2.0
"""Gemini, through the Gemini API or Vertex AI. Based on PaperOrchestra's gemini_utils.py."""

import os
from typing import List, Set

from google import genai
from google.genai import types

from utils.llm.providers import Provider, api_key
from utils.llm.types import Completion, FatalLLMError, ImageResult, Request


class GeminiBackend:
    def __init__(self, provider: Provider):
        self.provider = provider
        project = os.getenv("VERTEX_AI_PROJECT")
        location = os.getenv("VERTEX_AI_LOCATION")
        key = api_key(provider)
        if project and location:
            self.client = genai.Client(vertexai=True, project=project, location=location)
        elif key:
            self.client = genai.Client(api_key=key)
        else:
            raise FatalLLMError(
                "Set GEMINI_API_KEY, or VERTEX_AI_PROJECT and VERTEX_AI_LOCATION, in .env"
                " to use Gemini."
            )

    def list_models(self) -> List[str]:
        return [m.name.removeprefix("models/") for m in self.client.models.list()]

    def complete(self, request: Request, quirks: Set[str]) -> Completion:
        contents = [
            types.Part.from_text(text=p.text)
            if p.is_text
            else types.Part.from_bytes(data=p.data, mime_type=p.mime_type)
            for p in request.parts
        ]
        config = {}
        if request.system:
            config["system_instruction"] = request.system
        if request.temperature is not None and "no_temperature" not in quirks:
            config["temperature"] = request.temperature
        if request.max_tokens and "no_max_tokens" not in quirks:
            config["max_output_tokens"] = request.max_tokens
        if request.google_search:
            config["tools"] = [types.Tool(google_search=types.GoogleSearch())]

        response = self.client.models.generate_content(
            model=request.model,
            contents=contents,
            config=types.GenerateContentConfig(**config),
        )
        finish = None
        if response.candidates:
            reason = response.candidates[0].finish_reason
            finish = getattr(reason, "name", reason)
        usage = response.usage_metadata
        return Completion(
            response.text or "",
            finish,
            getattr(usage, "prompt_token_count", 0) or 0,
            (getattr(usage, "candidates_token_count", 0) or 0)
            + (getattr(usage, "thoughts_token_count", 0) or 0),
        )

    def generate_image(self, model: str, prompt: str, aspect_ratio: str) -> ImageResult:
        response = self.client.models.generate_content(
            model=model,
            contents=[types.Part.from_text(text=prompt)],
            config=types.GenerateContentConfig(
                temperature=0.7,
                response_modalities=["IMAGE"],
                image_config=types.ImageConfig(aspect_ratio=aspect_ratio, image_size="1K"),
            ),
        )
        for candidate in response.candidates or []:
            for part in (candidate.content.parts if candidate.content else None) or []:
                if part.inline_data:
                    return ImageResult(
                        part.inline_data.data, part.inline_data.mime_type or "image/png"
                    )
        raise ValueError(f"{model} returned no image")
