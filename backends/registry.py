from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from runtime_v4.backends.openai_image import generate_or_edit_image
from runtime_v4.backends.yunwu_image import generate_or_edit_image as generate_yunwu_image
from runtime_v4.backends.tuzi_chat_image import generate_or_edit_image as generate_tuzi_chat_image
from runtime_v4.backends.tuzi_gemini_image import generate_or_edit_image as generate_tuzi_gemini_image
from runtime_v4.core.io import read_json


def load_backend(path: str | Path) -> dict[str, Any]:
    return read_json(path)


def generate_image_candidate(
    *,
    condition_image: Path,
    prompt: str,
    output_image: Path,
    backend: Mapping[str, Any],
) -> dict[str, Any]:
    provider = str(backend.get("provider") or "openai_compatible")
    if provider == "openai_compatible":
        return generate_or_edit_image(image_path=[condition_image], prompt=prompt, output_path=output_image, backend=backend)
    if provider == "tuzi_chat_image":
        return generate_tuzi_chat_image(image_path=[condition_image], prompt=prompt, output_path=output_image, backend=backend)
    if provider == "tuzi_gemini_generate_content":
        return generate_tuzi_gemini_image(image_path=[condition_image], prompt=prompt, output_path=output_image, backend=backend)
    if provider == "yunwu_image":
        return generate_yunwu_image(image_path=[condition_image], prompt=prompt, output_path=output_image, backend=backend)
    raise ValueError(f"unsupported_backend_provider:{provider}")
