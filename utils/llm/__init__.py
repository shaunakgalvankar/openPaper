# Copyright 2026 Shaunak Galvankar
# SPDX-License-Identifier: Apache-2.0
"""One interface to every model provider. See docs/providers.md."""

from utils.llm.client import call_llm, generate_image, save_usage, target, usage_report
from utils.llm.parsing import (
    identity_parse,
    parse_json_latex_response,
    parse_json_results,
    parse_latex_document,
    parse_latex_results,
)
from utils.llm.providers import default_image_model, default_model, resolve
from utils.llm.types import FatalLLMError, ImageResult, LLMError, Part

__all__ = [
    "FatalLLMError", "ImageResult", "LLMError", "Part", "call_llm",
    "default_image_model", "default_model", "generate_image", "identity_parse",
    "parse_json_latex_response", "parse_json_results", "parse_latex_document",
    "parse_latex_results", "resolve", "save_usage", "target", "usage_report",
]  # fmt: skip
