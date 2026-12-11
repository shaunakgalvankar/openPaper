# Copyright 2026 Shaunak Galvankar
# SPDX-License-Identifier: Apache-2.0
"""Ollama, through its own API.

Ollama also has an OpenAI-compatible API, but that one cannot set the context
size: long prompts are silently cut to the server's default, and the paper is
then written from a fraction of your notes.
"""

import base64
import json
import os
from typing import List, Set

import requests

from utils.llm.media import adapt_parts
from utils.llm.providers import Provider, api_key, base_url
from utils.llm.types import Completion, FatalLLMError, ProviderHTTPError, Request

DEFAULT_CONTEXT = 32768
_warned = set()


class OllamaBackend:
    def __init__(self, provider: Provider):
        self.provider = provider
        self.url = base_url(provider)
        self.timeout = float(os.environ.get("LLM_TIMEOUT", 1800))
        self.context = int(os.environ.get("OLLAMA_NUM_CTX") or DEFAULT_CONTEXT)
        key = api_key(provider)  # only needed for Ollama's cloud
        self.headers = {"Authorization": f"Bearer {key}"} if key else {}

    def _connection_error(self):
        return FatalLLMError(
            f"Cannot reach Ollama at {self.url}. Start it with `ollama serve`, or set "
            "OLLAMA_BASE_URL in .env if it runs on another machine."
        )

    def list_models(self) -> List[str]:
        try:
            response = requests.get(f"{self.url}/api/tags", headers=self.headers, timeout=15)
        except requests.ConnectionError:
            raise self._connection_error()
        response.raise_for_status()
        return [
            m["name"]
            for m in response.json().get("models", [])
            if "embedding" not in (m.get("capabilities") or []) and "embed" not in m["name"]
        ]

    def complete(self, request: Request, quirks: Set[str]) -> Completion:
        texts, images = [], []
        for p in adapt_parts(request, images="no_images" not in quirks, pdfs=False):
            if p.is_text:
                texts.append(p.text)
            else:
                images.append(base64.b64encode(p.data).decode())
                texts.append(f"[Image {len(images)}]")
        prompt = "\n\n".join(texts)

        estimate = (len(prompt) + len(request.system or "")) // 4
        if estimate > self.context * 0.8 and request.model not in _warned:
            _warned.add(request.model)
            print(
                f"⚠️  This prompt is about {estimate} tokens, but Ollama's context is set to"
                f" {self.context}. The model may not see all of it. Raise OLLAMA_NUM_CTX in"
                " .env (uses more memory), or pass a smaller --max_papers."
            )

        message = {"role": "user", "content": prompt}
        if images:
            message["images"] = images
        messages = [message]
        if request.system:
            messages.insert(0, {"role": "system", "content": request.system})

        options = {"num_ctx": self.context}
        if request.temperature is not None:
            options["temperature"] = request.temperature
        if request.max_tokens:
            options["num_predict"] = request.max_tokens
        body = {
            "model": request.model,
            "messages": messages,
            "stream": True,
            "options": options,
            "keep_alive": "30m",
        }
        think = os.environ.get("OLLAMA_THINK", "").strip().lower()
        if think in ("true", "false", "1", "0", "yes", "no") and "no_effort" not in quirks:
            body["think"] = think in ("true", "1", "yes")

        text, final = [], {}
        try:
            with requests.post(
                f"{self.url}/api/chat",
                json=body,
                headers=self.headers,
                stream=True,
                timeout=(15, self.timeout),
            ) as response:
                if response.status_code >= 400:
                    raise ProviderHTTPError(response.status_code, response.text[:800])
                for line in response.iter_lines():
                    if not line:
                        continue
                    event = json.loads(line)
                    if event.get("error"):
                        raise ProviderHTTPError(500, event["error"])
                    text.append((event.get("message") or {}).get("content") or "")
                    if event.get("done"):
                        final = event
        except requests.exceptions.ConnectionError as e:
            if isinstance(e, requests.exceptions.ConnectTimeout) or "refused" in str(e).lower():
                raise self._connection_error()
            raise
        return Completion(
            "".join(text),
            final.get("done_reason"),
            final.get("prompt_eval_count") or 0,
            final.get("eval_count") or 0,
        )
