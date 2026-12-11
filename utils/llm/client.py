# Copyright 2026 Shaunak Galvankar
# SPDX-License-Identifier: Apache-2.0
"""The one function every agent uses to call a model, whoever serves it.

Providers differ in what they accept. Rather than keep a table of every model's
quirks, which goes stale, a rejected request is read for the reason ("temperature
is not supported", "cannot see images"...), adjusted, and sent again. The
adjustment is remembered for the rest of the run.
"""

import json
import os
import random
import re
import threading
import time
from collections import defaultdict
from typing import Any, Callable, Dict, Optional, Set, Tuple

from utils.llm.backends import get_backend
from utils.llm.parsing import parse_json_results
from utils.llm.providers import ModelRef, api_key, resolve
from utils.llm.types import (
    Completion,
    FatalLLMError,
    ImageResult,
    LLMError,
    ProviderHTTPError,
    Request,
    to_parts,
)

_quirks: Dict[str, Set[str]] = defaultdict(set)
_usage: Dict[str, Dict[str, int]] = defaultdict(
    lambda: {"calls": 0, "input_tokens": 0, "output_tokens": 0}
)
_semaphores: Dict[str, threading.Semaphore] = {}
_served_models: Dict[str, str] = {}
_lock = threading.Lock()


# --- Which model -----------------------------------------------------------------


def target(model_name: Optional[str]) -> ModelRef:
    """Resolves a model name, asking the server what it serves if none was given."""
    ref = resolve(model_name)
    if ref.model:
        return ref
    with _lock:
        served = _served_models.get(ref.provider.name)
    if not served:
        backend = get_backend(ref.provider)
        try:
            models = backend.list_models()
        except FatalLLMError:
            raise
        except Exception as e:
            reason = _fatal_reason(e, ref)
            raise FatalLLMError(
                reason
                or f"Cannot reach {ref.provider.label} to ask which model it serves"
                f" ({type(e).__name__}). Is the server running?"
            ) from e
        if not models:
            raise FatalLLMError(f"{ref.provider.label} has no model available.")
        served = models[0]
        with _lock:
            _served_models[ref.provider.name] = served
        print(f"Using {ref.provider.name}/{served}")
    return ModelRef(ref.provider, served)


def _slot(ref: ModelRef) -> threading.Semaphore:
    """Limits how many calls a provider gets at once."""
    with _lock:
        if ref.provider.name not in _semaphores:
            limit = int(os.environ.get("LLM_MAX_CONCURRENCY") or ref.provider.concurrency)
            _semaphores[ref.provider.name] = threading.Semaphore(max(1, limit))
        return _semaphores[ref.provider.name]


# --- Errors ----------------------------------------------------------------------


def _describe(error: Exception) -> Tuple[Optional[int], str]:
    status = getattr(error, "status_code", None) or getattr(error, "code", None)
    return (status if isinstance(status, int) else None), str(error)


def _adapt(
    error: Exception, request: Request, quirks: Set[str], limits_output: bool
) -> Optional[str]:
    """Works out what a provider objected to. Returns the new quirk, if there is one."""
    status, message = _describe(error)
    if status is None or status in (401, 402, 403, 429) or status in (502, 503, 504):
        return None
    text = message.lower()

    def rule(quirk, pattern, applies=True):
        return applies and quirk not in quirks and re.search(pattern, text) is not None

    has_media = request.has_images or request.has_pdf
    if rule("no_pdf", r"pdf|\bfile\b|input_file|document", request.has_pdf):
        return "no_pdf"
    if rule("no_images", r"image|vision|multi-?modal|mmproj|content type", has_media):
        return "no_images"
    if rule("no_effort", r"reasoning_effort|reasoning\.effort|\beffort\b|thinking|\bthink\b"):
        return "no_effort"
    if status >= 500:
        return None
    if rule("no_temperature", r"temperature", request.temperature is not None):
        return "no_temperature"
    if rule("max_completion_tokens", r"max_completion_tokens"):
        return "max_completion_tokens"
    sends_limit = request.max_tokens or limits_output
    if rule("no_max_tokens", r"max_tokens|max_completion_tokens|max_output", sends_limit):
        return "no_max_tokens"
    if rule("no_stream_options", r"stream_options|include_usage"):
        return "no_stream_options"
    if rule("no_stream", r"\bstream"):
        return "no_stream"
    if rule("no_fallbacks", r"fallback"):
        return "no_fallbacks"
    if rule("no_system", r"system (role|message|prompt|instruction)|role.{0,12}system",
            bool(request.system)):
        return "no_system"
    if rule("responses_api", r"/responses|not a chat model|responses api"):
        return "responses_api"
    return None


_CONTEXT = r"context.{0,20}(length|window|size)|maximum.{0,30}tokens|too long|exceed.{0,30}token"


def _fatal_reason(error: Exception, ref: ModelRef) -> Optional[str]:
    """A message for the user if retrying is pointless, else None."""
    if isinstance(error, FatalLLMError):
        return str(error)
    status, message = _describe(error)
    if status is None:
        return None
    text = message.lower()
    key = api_key(ref.provider)  # some providers repeat it in their errors
    brief = (message.replace(key, "***") if key else message)[:300]
    if status in (401, 403) or (status == 400 and re.search(r"api[ _-]?key", text)):
        keys = " or ".join(ref.provider.key_envs)
        return f"{ref.provider.label} rejected the API key. Check {keys} in .env. ({brief})"
    if status == 402 or (
        status == 429 and re.search(r"insufficient_quota|billing|credit|balance", text)
    ):
        return f"Your {ref.provider.label} account is out of credit. ({brief})"
    if status == 404:
        return (
            f"{ref.provider.label} does not know the model '{ref.model}'. Run `python "
            f"orchestra.py models {ref.provider.name}` to list its models. ({brief})"
        )
    if status == 400 and "max_num_tokens" in text:
        return (
            "TensorRT-LLM only takes prompts up to its --max_num_tokens, which is 8192 unless"
            f" you raise it. Restart it with `trtllm-serve ... --max_num_tokens 32768`. ({brief})"
        )
    if status in (400, 413, 422) and re.search(_CONTEXT, text):
        return (
            f"The prompt is too long for {ref}. Use a model with a larger context, or "
            f"pass a smaller --max_papers. ({brief})"
        )
    if status in (400, 413, 422):
        return f"{ref} rejected the request. ({brief})"
    return None


# --- Calling ---------------------------------------------------------------------


def _complete(ref: ModelRef, request: Request) -> Completion:
    """One completion, adjusting the request if the provider objects to part of it."""
    backend = get_backend(ref.provider)
    quirks = _quirks[str(ref)]
    for _ in range(10):
        try:
            with _slot(ref):
                return backend.complete(request, quirks)
        except Exception as e:
            quirk = _adapt(e, request, quirks, bool(ref.provider.token_param))
            if quirk is None:
                raise
            print(f"{ref}: adjusting for this model ({quirk.replace('_', ' ')}).")
            quirks.add(quirk)
    raise LLMError(f"Could not find a request format that {ref} accepts.")


def call_llm(
    contents,
    model_name: Optional[str] = None,
    result_parsing_func: Callable = parse_json_results,
    generation_configs: Optional[Dict[str, Any]] = None,
    check_parsed_response_not_none: bool = True,
    max_retries: int = 5,
    base_interval_sec: int = 5,
) -> Dict[str, Any]:
    """Calls a model and parses its reply, with retries.

    Args:
      contents: text, a Part, or a list of them.
      model_name: "provider/model" (see utils/llm/providers.py).
      generation_configs: system_instruction, temperature, max_tokens, google_search.

    Returns a dict with "raw_response" and "parsed_response".
    """
    ref = target(model_name)
    configs = dict(generation_configs or {})
    request = Request(
        model=ref.model,
        parts=to_parts(contents),
        system=configs.get("system_instruction"),
        temperature=configs.get("temperature"),
        max_tokens=configs.get("max_tokens")
        or int(os.environ.get("LLM_MAX_OUTPUT_TOKENS") or 0)
        or None,
        google_search=bool(configs.get("google_search")),
    )

    for attempt in range(max_retries):
        try:
            completion = _complete(ref, request)
            with _lock:
                usage = _usage[str(ref)]
                usage["calls"] += 1
                usage["input_tokens"] += completion.input_tokens
                usage["output_tokens"] += completion.output_tokens

            if completion.truncated:
                print(
                    f"⚠️  {ref} hit its output limit, so its reply was cut off. Raise"
                    " LLM_MAX_OUTPUT_TOKENS (or OLLAMA_NUM_CTX for Ollama) in .env."
                )
            raw = completion.text
            if not raw or not raw.strip():
                raise LLMError(f"{ref} returned an empty reply ({completion.finish_reason}).")

            parsed = result_parsing_func(raw)
            if check_parsed_response_not_none and parsed is None:
                raise LLMError(f"Could not parse the reply, which began:\n{raw[:500]}")
            return {"raw_response": raw, "parsed_response": parsed}

        except Exception as e:
            reason = _fatal_reason(e, ref)
            if reason:
                raise FatalLLMError(reason) from e
            print(
                f"Warning: call to {ref} failed on attempt {attempt + 1} of"
                f" {max_retries}. {type(e).__name__}: {str(e)[:600]}"
            )
            if attempt + 1 == max_retries:
                print(f"Error: all {max_retries} attempts failed.")
                raise
            time.sleep(_delay(e, attempt, base_interval_sec))


def _delay(error: Exception, attempt: int, base: int) -> float:
    if isinstance(error, LLMError) and not isinstance(error, ProviderHTTPError):
        return 0  # the reply was unusable; nothing to wait for
    headers = getattr(getattr(error, "response", None), "headers", None) or {}
    try:
        return min(float(headers.get("retry-after")), 120)
    except (TypeError, ValueError):
        return base * (2**attempt) * (0.75 + random.random() / 2)


def generate_image(model_name: str, prompt: str, aspect_ratio: str = "16:9") -> ImageResult:
    """Draws an image with an image model. Raises if the provider has none."""
    ref = target(model_name)
    if not ref.provider.image_api:
        raise FatalLLMError(
            f"{ref.provider.label} has no image model that openPaper can use."
        )
    with _slot(ref):
        result = get_backend(ref.provider).generate_image(ref.model, prompt, aspect_ratio)
    with _lock:
        _usage[str(ref)]["calls"] += 1
    return result


# --- Usage -----------------------------------------------------------------------


def usage_report() -> Dict[str, Dict[str, int]]:
    with _lock:
        return {model: dict(counts) for model, counts in _usage.items()}


def save_usage(path: str):
    report = usage_report()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)
    for model, counts in report.items():
        print(
            f"📊 {model}: {counts['calls']} calls, {counts['input_tokens']:,} tokens in,"
            f" {counts['output_tokens']:,} tokens out"
        )
