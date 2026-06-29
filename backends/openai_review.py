from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path
from typing import Any, Mapping

from runtime_v4.backends.openai_image import openai_client_kwargs_from_backend

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None  # type: ignore[assignment]


IMAGE_MIME_BY_SUFFIX = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}


def image_data_url(image_path: str | Path, *, max_side: int = 1400, jpeg_quality: int = 82) -> str:
    path = Path(image_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"missing_review_image:{path}")
    mime_type = IMAGE_MIME_BY_SUFFIX.get(path.suffix.lower())
    if not mime_type:
        raise ValueError(f"unsupported_review_image_type:{path}")
    if Image is not None:
        try:
            with Image.open(path) as image:
                image = image.convert("RGB")
                width, height = image.size
                limit = max(1, int(max_side))
                scale = min(1.0, float(limit) / float(max(width, height)))
                if scale < 1.0:
                    image = image.resize((max(1, int(width * scale)), max(1, int(height * scale))), Image.Resampling.LANCZOS)
                buffer = io.BytesIO()
                image.save(buffer, format="JPEG", quality=max(1, min(95, int(jpeg_quality))), optimize=True)
                return f"data:image/jpeg;base64,{base64.b64encode(buffer.getvalue()).decode('ascii')}"
        except Exception:
            pass
    return f"data:{mime_type};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def extract_response_text(response_payload: Any) -> str:
    for key in ("output_text", "text"):
        value = getattr(response_payload, key, None)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(response_payload, Mapping):
            value = response_payload.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    payload = response_payload.model_dump() if hasattr(response_payload, "model_dump") else response_payload
    if not isinstance(payload, Mapping):
        return str(response_payload or "").strip()
    chunks: list[str] = []
    for item in list(payload.get("output") or []):
        item_payload = dict(item or {})
        if item_payload.get("type") in {"output_text", "text"}:
            chunks.append(str(item_payload.get("text", "") or ""))
        for content in list(item_payload.get("content") or []):
            content_payload = dict(content or {})
            if content_payload.get("type") in {"output_text", "text"}:
                chunks.append(str(content_payload.get("text", "") or ""))
    return "\n".join(chunk for chunk in chunks if chunk).strip()


def parse_json_object(text: str) -> dict[str, Any]:
    token = str(text or "").strip()
    if token.startswith("```"):
        lines = token.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        token = "\n".join(lines).strip()
    try:
        value = json.loads(token)
        return dict(value) if isinstance(value, Mapping) else {"value": value}
    except Exception:
        pass
    start = token.find("{")
    end = token.rfind("}")
    if start >= 0 and end > start:
        value = json.loads(token[start : end + 1])
        return dict(value) if isinstance(value, Mapping) else {"value": value}
    raise ValueError("review_output_json_unparseable")


def create_responses_review(
    *,
    instructions: str,
    user_payload: Mapping[str, Any],
    image_paths: list[Path],
    backend: Mapping[str, Any],
) -> dict[str, Any]:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("openai_sdk_missing: install openai") from exc

    model = str(backend.get("model") or "gpt-5.5")
    timeout = float(backend.get("timeout_seconds") or 180)
    max_output_tokens = int(backend.get("max_output_tokens") or 1800)
    temperature = float(backend.get("temperature") or 0.0)
    client = OpenAI(timeout=timeout, **openai_client_kwargs_from_backend(backend))

    content: list[dict[str, Any]] = [
        {
            "type": "input_text",
            "text": json.dumps(dict(user_payload), ensure_ascii=False),
        }
    ]
    for image_path in image_paths:
        content.append({"type": "input_image", "image_url": image_data_url(image_path)})

    started = time.time()
    response = client.responses.create(
        model=model,
        instructions=instructions,
        input=[{"role": "user", "content": content}],
        max_output_tokens=max_output_tokens,
        temperature=temperature,
    )
    raw_text = extract_response_text(response)
    return {
        "backend": "openai_compatible_responses",
        "model": model,
        "elapsed_seconds": round(time.time() - started, 3),
        "attached_image_count": len(image_paths),
        "raw_output_text": raw_text,
        "response_id": getattr(response, "id", None),
    }
