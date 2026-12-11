# Copyright 2026 Shaunak Galvankar
# SPDX-License-Identifier: Apache-2.0
"""Checks that everything a run needs is in place, before spending time and money on it."""

import shutil
import time
from dataclasses import dataclass
from typing import List, Optional

from utils.llm.client import call_llm, target
from utils.llm.parsing import identity_parse, parse_json_results
from utils.llm.types import Part

LATEX_HELP = (
    "LaTeX is not installed (no `pdflatex`/`bibtex`). Use the Docker setup, or install it: "
    "`brew install --cask mactex-no-gui` on macOS, `sudo apt install texlive-latex-extra "
    "texlive-fonts-recommended` on Ubuntu, or https://miktex.org on Windows."
)


@dataclass
class Check:
    ok: bool
    message: str


def check_latex() -> Check:
    if shutil.which("pdflatex") and shutil.which("bibtex"):
        return Check(True, "LaTeX is installed")
    return Check(False, LATEX_HELP)


def check_model(model: Optional[str], retries: int = 2) -> Check:
    """Asks a model for a small piece of JSON, which is what most agents need from it."""
    start = time.time()
    try:
        name = str(target(model))
        call_llm(
            'Reply with exactly this JSON and nothing else: {"status": "ready"}',
            model,
            result_parsing_func=parse_json_results,
            max_retries=retries,
        )
    except Exception as e:
        return Check(False, f"{model}: {e}")
    return Check(True, f"{name} answers ({time.time() - start:.1f}s)")


def check_vision(model: Optional[str]) -> Check:
    """Whether a model can see. It only makes figures better, so failing is not an error."""
    import cv2
    import numpy as np

    image = np.full((200, 200, 3), (0, 0, 255), np.uint8)  # red, as OpenCV orders colors
    picture = Part.from_bytes(cv2.imencode(".png", image)[1].tobytes(), "image/png")
    try:
        answer = call_llm(
            ["What color is this image? Answer with one word.", picture],
            model,
            result_parsing_func=identity_parse,
            max_retries=1,
        )["parsed_response"]
    except Exception as e:
        return Check(False, f"could not test images: {str(e)[:150]}")
    if "red" in answer.lower():
        return Check(True, "can see images")
    return Check(False, "cannot see images (it will work from text instead)")


def ready_to_write(models: List[str]) -> bool:
    print("Checking the setup (skip with --skip_checks)...")
    ok = True
    for check in [check_latex()] + [check_model(m) for m in dict.fromkeys(models)]:
        print(f"  {'✅' if check.ok else '❌'} {check.message}")
        ok = ok and check.ok
    return ok
