# Copyright 2026 Google LLC
# Copyright 2026 Shaunak Galvankar
# SPDX-License-Identifier: Apache-2.0
"""Pulling JSON and LaTeX out of model replies.

Based on the parsers in PaperOrchestra's gemini_utils.py and openai_utils.py,
extended for models that show their reasoning or produce slightly broken output.
"""

import json
import re
from typing import Any, Optional

import json_repair


def strip_reasoning(text: str) -> str:
    """Removes <think>...</think> blocks that some models put in their answer."""
    text = re.sub(r"<(think|thinking)>.*?</\1>", "", text, flags=re.DOTALL)
    # Some chat templates swallow the opening tag.
    text = re.sub(r"^.*?</(think|thinking)>", "", text, count=1, flags=re.DOTALL)
    return text.strip()


def _load_json(candidate: str) -> Optional[Any]:
    candidate = candidate.strip()
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass
    cleaned = re.sub(r"[\x00-\x1F\x7F]", "", candidate)
    cleaned = re.sub(r",\s*([\]}])", r"\1", cleaned)
    cleaned = re.sub(r'\\(?![\\"/bfnrtu])', r"\\\\", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return None


def parse_json_results(response: str) -> Optional[Any]:
    """Returns the first JSON object or array in a reply, or None."""
    if not response or not isinstance(response, str):
        return None
    text = strip_reasoning(response)

    candidates = re.findall(r"```json\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if not candidates:
        candidates = [
            c
            for c in re.findall(r"```\s*\n(.*?)```", text, re.DOTALL)
            if c.strip()[:1] in "{["
        ]
    slices = []
    for opener, closer in ("{}", "[]"):
        start, end = text.find(opener), text.rfind(closer)
        if start != -1 and end > start:
            slices.append((start, text[start : end + 1]))
    candidates += [s for _, s in sorted(slices)]

    for candidate in candidates:
        value = _load_json(candidate)
        if isinstance(value, (dict, list)):
            return value

    # Last resort: repair it. Only an object that opens with a quoted key counts, so
    # prose that happens to contain a brace is not mistaken for an answer.
    match = re.search(r'\{\s*"', text)
    if match:
        repaired = json_repair.loads(text[match.start() :])
        if isinstance(repaired, dict) and repaired:
            return repaired
    return None


def parse_latex_results(response: str) -> str:
    """Returns the LaTeX in a reply, whether or not it is in a (closed) code block."""
    text = strip_reasoning(response)
    blocks = re.findall(r"```(?:latex|tex)\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if blocks:
        return max(blocks, key=len)
    document = re.search(r"\\documentclass.*\\end\{document\}", text, re.DOTALL)
    if document:
        return document.group(0)
    opening = re.search(r"```(?:latex|tex)\s*(.*)", text, re.DOTALL | re.IGNORECASE)
    return opening.group(1).strip() if opening else text


def parse_latex_document(response: str) -> Optional[str]:
    """Like parse_latex_results, but None unless it is a whole document."""
    latex = parse_latex_results(response or "")
    if all(m in latex for m in (r"\documentclass", r"\begin{document}", r"\end{document}")):
        return latex
    return None


def parse_json_latex_response(response_text: str) -> str:
    """Splits a reply into its JSON worklog and its LaTeX, as a JSON string."""
    text = strip_reasoning(response_text)
    result = {"json": None, "latex": None}

    head = re.split(r"```(?:latex|tex)|\\documentclass", text, maxsplit=1)[0]
    result["json"] = parse_json_results(head) or {"error": "Invalid JSON format returned"}

    latex = parse_latex_document(text)
    if latex is None:
        print(" >> Warning: No complete LaTeX document found in the response.")
    result["latex"] = latex
    return json.dumps(result)


def identity_parse(response: str) -> str:
    return strip_reasoning(response)
