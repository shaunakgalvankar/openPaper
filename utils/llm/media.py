# Copyright 2026 Shaunak Galvankar
# SPDX-License-Identifier: Apache-2.0
"""Turning images and PDFs into what each kind of model can read."""

import os
import tempfile
from typing import List, Tuple

from utils.llm.types import Part, Request

MAX_IMAGE_SIDE = 2000
MAX_IMAGE_BYTES = 3_500_000


def sniff_image_type(data: bytes, default: str = "image/png") -> str:
    """The real image type, from the file's first bytes rather than its name."""
    if data.startswith(b"\x89PNG"):
        return "image/png"
    if data.startswith(b"\xff\xd8"):
        return "image/jpeg"
    if data.startswith(b"GIF8"):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return default


def to_jpeg(data: bytes) -> bytes:
    """Re-encodes any image as JPEG."""
    return _encode(data, max_side=None)[0]


def _encode(data: bytes, max_side) -> Tuple[bytes, str]:
    import cv2
    import numpy as np

    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError("not a readable image")
    if image.dtype != np.uint8:
        image = (image / 257).astype(np.uint8)
    if image.ndim == 3 and image.shape[2] == 4:  # put transparency on white
        alpha = image[:, :, 3:4].astype(np.float32) / 255
        image = (image[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
    height, width = image.shape[:2]
    if max_side and max(height, width) > max_side:
        scale = max_side / max(height, width)
        image = cv2.resize(
            image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA
        )
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("could not encode image")
    return buffer.tobytes(), "image/jpeg"


def fit_image(data: bytes, mime_type: str) -> Tuple[bytes, str]:
    """Shrinks an image that is over common API limits; returns it unchanged otherwise."""
    import cv2
    import numpy as np

    mime_type = sniff_image_type(data, mime_type)
    try:
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        if len(data) <= MAX_IMAGE_BYTES and max(image.shape[:2]) <= MAX_IMAGE_SIDE:
            return data, mime_type
        return _encode(data, MAX_IMAGE_SIDE)
    except Exception:
        return data, mime_type


def pdf_to_text(data: bytes) -> str:
    import pymupdf

    with pymupdf.open(stream=data, filetype="pdf") as doc:
        return "\n".join(page.get_text() for page in doc)


def pdf_to_images(data: bytes) -> List[bytes]:
    """Page images, four pages to an image."""
    from utils.pdf_utils import pdf_to_grid_images

    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "paper.pdf")
        with open(path, "wb") as f:
            f.write(data)
        images = []
        for image_path in pdf_to_grid_images(path, os.path.join(folder, "pages")):
            with open(image_path, "rb") as f:
                images.append(f.read())
        return images


def adapt_parts(request: Request, images: bool, pdfs: bool) -> List[Part]:
    """Rewrites a request's parts for a model that may not accept images or PDFs.

    PDF  -> page images if the model can see, else its text.
    Image -> dropped with a note if the model cannot see.
    """
    out: List[Part] = []
    for part in request.parts:
        if part.is_pdf and not pdfs:
            if images:
                for i, page in enumerate(pdf_to_images(part.data)):
                    out.append(Part(text=f"[Paper pages {4 * i + 1}-{4 * i + 4}]"))
                    data, mime = fit_image(page, "image/png")
                    out.append(Part(data=data, mime_type=mime))
            else:
                out.append(Part(text=f"[Text of the attached PDF]\n{pdf_to_text(part.data)}"))
        elif part.is_image:
            if images:
                data, mime = fit_image(part.data, part.mime_type)
                out.append(Part(data=data, mime_type=mime))
            else:
                out.append(Part(text="[An image was attached here, but this model cannot see images.]"))
        else:
            out.append(part)
    return out
