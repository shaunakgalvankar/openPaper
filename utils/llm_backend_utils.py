# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Modified from the original PaperOrchestra: calls any provider (see utils/llm).

"""Convenience wrappers around utils.llm.call_llm."""

from typing import Any, Callable, Dict, Optional

from utils.common_utils import get_image_mime_type
from utils.llm import Part, call_llm, identity_parse, parse_json_results


def get_llm_parser(model_name: Optional[str] = None, return_json: bool = True) -> Callable:
    return parse_json_results if return_json else identity_parse


def call_llm_with_contents(contents, model_name: Optional[str] = None, **kwargs):
    """Calls a model with text, or a list of text and utils.llm.Part objects."""
    return call_llm(contents, model_name, **kwargs)


def call_llm_with_text_prompt(
    prompt: str,
    model_name: Optional[str] = None,
    generation_configs: Optional[Dict[str, Any]] = None,
    check_parsed_response_not_none: bool = True,
    return_json: bool = True,
    result_parsing_func: Optional[Callable] = None,
    **kwargs,
) -> Dict[str, Any]:
    return call_llm(
        prompt,
        model_name,
        generation_configs=generation_configs,
        result_parsing_func=result_parsing_func or get_llm_parser(model_name, return_json),
        check_parsed_response_not_none=check_parsed_response_not_none,
        **kwargs,
    )


def call_llm_with_images(
    prompt: str,
    images: list[str],
    model_name: Optional[str] = None,
    generation_configs: Optional[Dict[str, Any]] = None,
    check_parsed_response_not_none: bool = True,
    return_json: bool = True,
    result_parsing_func: Optional[Callable] = None,
    **kwargs,
) -> Dict[str, Any]:
    contents = [Part.from_text(prompt)]
    for image_path in images:
        with open(image_path, "rb") as f:
            contents.append(Part.from_bytes(f.read(), get_image_mime_type(image_path)))
    return call_llm(
        contents,
        model_name,
        generation_configs=generation_configs,
        result_parsing_func=result_parsing_func or get_llm_parser(model_name, return_json),
        check_parsed_response_not_none=check_parsed_response_not_none,
        **kwargs,
    )


def call_llm_with_pdf(
    pdf_path: str,
    prompt: str,
    model_name: Optional[str] = None,
    system_instruction: Optional[str] = None,
    temperature: float = 0.7,
    check_parsed_response_not_none: bool = True,
    return_json: bool = True,
    result_parsing_func: Optional[Callable] = None,
) -> Dict[str, Any]:
    """Evaluates a PDF. Models that cannot read PDFs get its pages as images, or its text."""
    with open(pdf_path, "rb") as f:
        pdf = Part.from_bytes(f.read(), "application/pdf")
    generation_configs = {"temperature": temperature}
    if system_instruction is not None:
        generation_configs["system_instruction"] = system_instruction
    return call_llm(
        [pdf, Part.from_text(prompt)],
        model_name,
        generation_configs=generation_configs,
        result_parsing_func=result_parsing_func or get_llm_parser(model_name, return_json),
        check_parsed_response_not_none=check_parsed_response_not_none,
    )
