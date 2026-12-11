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

# Modified from the original PaperOrchestra to work with any model provider.

import datetime
import json
import os
import os.path as osp


def create_log_folder(
    prefix: str = "",
    date_str: str = "",
    log_dir: str = "./logs/paper_writing",
):
    now = datetime.datetime.now()
    timestamp_str = now.strftime("%Y_%m_%d_%H_%M_%S")

    log_dir_name = f"log_{timestamp_str}"
    if prefix != "":
        log_dir_name = f"{prefix}_" + log_dir_name

    if date_str == "":
        date_str = now.strftime("%Y%m%d")
    log_path = os.path.join(log_dir, date_str, log_dir_name)

    os.makedirs(log_path, exist_ok=True)

    print(f"Generated Log Directory Name: **{log_dir_name}**")
    print(f"Full Log Path: **{log_path}**")

    return log_path


def load_md_file(md_file_path: str):
    if not osp.exists(md_file_path):
        print(
            f"Error! Markdown file not found at '{md_file_path}', use empty string..."
        )
        return None

    with open(md_file_path, "r", encoding="utf-8") as f:
        prompt_content = f.read()

    return prompt_content


# Map image file extensions to their MIME types.
_IMAGE_EXTENSION_MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}


def get_image_mime_type(image_path: str, default: str = "image/png") -> str:
    """Returns the MIME type for an image based on its file extension, with a customizable default type."""
    extension = osp.splitext(image_path)[1].lower()
    return _IMAGE_EXTENSION_MIME_TYPES.get(extension, default)


def describe_provided_figures(figures_dir: str):
    """Writes figures/info.json, which is how the writer learns about the user's figures.

    An info.json that the user wrote is kept. Otherwise each caption comes from a text
    file with the figure's name (fig1.png -> fig1.txt), or else from the name itself.
    """
    info_path = osp.join(figures_dir, "info.json")
    if not osp.isdir(figures_dir) or osp.exists(info_path):
        return
    figures = []
    for name in sorted(os.listdir(figures_dir)):
        stem, extension = osp.splitext(name)
        if extension.lower() not in (".png", ".jpg", ".jpeg", ".pdf"):
            continue
        caption = stem.replace("_", " ").replace("-", " ")
        caption_path = osp.join(figures_dir, f"{stem}.txt")
        if osp.exists(caption_path):
            with open(caption_path, "r", encoding="utf-8") as f:
                caption = f.read().strip()
        figures.append({"name": name, "caption": caption})
    if figures:
        with open(info_path, "w", encoding="utf-8") as f:
            json.dump(figures, f, indent=4)
