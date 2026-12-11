# Copyright 2026 Shaunak Galvankar
# SPDX-License-Identifier: Apache-2.0
"""Provider-neutral request and response types."""

from dataclasses import dataclass, field
from typing import List, Optional


class LLMError(Exception):
    """A model call failed."""


class FatalLLMError(LLMError):
    """A model call failed in a way that retrying cannot fix (bad key, unknown model...)."""


class ProviderHTTPError(LLMError):
    """An HTTP error from a backend that is not called through a vendor SDK."""

    def __init__(self, status_code: int, message: str):
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code


@dataclass
class Part:
    """One piece of a prompt: either text, or bytes with a MIME type (image or PDF)."""

    text: Optional[str] = None
    data: Optional[bytes] = None
    mime_type: Optional[str] = None

    @classmethod
    def from_text(cls, text: str) -> "Part":
        return cls(text=text)

    @classmethod
    def from_bytes(cls, data: bytes, mime_type: str) -> "Part":
        return cls(data=data, mime_type=mime_type)

    @property
    def is_text(self) -> bool:
        return self.text is not None

    @property
    def is_image(self) -> bool:
        return bool(self.mime_type) and self.mime_type.startswith("image/")

    @property
    def is_pdf(self) -> bool:
        return self.mime_type == "application/pdf"


def to_parts(contents) -> List[Part]:
    """Accepts a string, a Part, or a list mixing both."""
    if isinstance(contents, (str, Part)):
        contents = [contents]
    return [c if isinstance(c, Part) else Part(text=str(c)) for c in contents]


@dataclass
class Request:
    model: str
    parts: List[Part]
    system: Optional[str] = None
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    google_search: bool = False

    @property
    def has_images(self) -> bool:
        return any(p.is_image for p in self.parts)

    @property
    def has_pdf(self) -> bool:
        return any(p.is_pdf for p in self.parts)


@dataclass
class Completion:
    text: str
    finish_reason: Optional[str] = None
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def truncated(self) -> bool:
        return self.finish_reason in ("length", "max_tokens", "MAX_TOKENS")


@dataclass
class ImageResult:
    data: bytes
    mime_type: str = "image/png"
    meta: dict = field(default_factory=dict)
