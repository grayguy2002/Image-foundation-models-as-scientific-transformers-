from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from urllib import error, request


DEFAULT_BASE_URL = "https://api.tu-zi.com"
DEFAULT_MODEL = "seedream-5.0"
IMAGE_URL_RE = re.compile(
    r"!\[[^\]]*\]\((https?://[^)\s]+)\)|(https?://[^\s<>'\"\]]+\.(?:png|jpe?g|webp)(?:\?[^\s<>'\"\]]*)?)",
    re.IGNORECASE,
)


def _env_names(value: Any, default: Iterable[str]) -> list[str]:
    if value is None:
        return list(default)
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, Iterable):
        return [str(item) for item in value if str(item)]
    return [str(value)]


def _first_env(names: Iterable[str]) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value.strip().strip('"').strip("'").strip("“”")
    return None


def _read_bytes(path: Path) -> bytes:
    return path.expanduser().resolve().read_bytes()


def _image_mime_type(path: Path) -> str:
    guess, _ = mimetypes.guess_type(str(path))
    return guess or "image/png"


def _data_url(path: Path) -> str:
    mime_type = _image_mime_type(path)
    data = base64.b64encode(_read_bytes(path)).decode("ascii")
    return f"data:{mime_type};base64,{data}"


def _json_request(url: str, *, token: str, payload: Mapping[str, Any], timeout: float) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )
    try:
        with request.urlopen(req, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"tuzi_http_error:{exc.code}:{detail[:1000]}") from exc
    except error.URLError as exc:
        raise RuntimeError(f"tuzi_url_error:{exc.reason}") from exc
    return json.loads(raw)


def _iter_strings(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _iter_strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_strings(item)


def _find_inline_data(value: Any) -> tuple[str, str] | None:
    if isinstance(value, Mapping):
        for key in ("inline_data", "inlineData"):
            inline = value.get(key)
            if isinstance(inline, Mapping):
                data = inline.get("data")
                if isinstance(data, str) and data:
                    mime_type = str(inline.get("mime_type") or inline.get("mimeType") or "image/png")
                    return mime_type, data
        for item in value.values():
            found = _find_inline_data(item)
            if found:
                return found
    elif isinstance(value, (list, tuple)):
        for item in value:
            found = _find_inline_data(item)
            if found:
                return found
    return None


def _find_image_url(value: Any) -> str | None:
    for text in _iter_strings(value):
        match = IMAGE_URL_RE.search(text)
        if match:
            return match.group(1) or match.group(2)
    if isinstance(value, Mapping):
        for key in ("url", "image_url"):
            candidate = value.get(key)
            if isinstance(candidate, str):
                match = IMAGE_URL_RE.search(candidate)
                if match:
                    return match.group(1) or match.group(2)
        for item in value.values():
            found = _find_image_url(item)
            if found:
                return found
    elif isinstance(value, (list, tuple)):
        for item in value:
            found = _find_image_url(item)
            if found:
                return found
    return None


def _download_bytes(url: str, timeout: float) -> bytes:
    req = request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with request.urlopen(req, timeout=timeout) as response:
        return response.read()


def _sanitize(value: Any) -> Any:
    if isinstance(value, str):
        if len(value) > 500:
            return value[:500] + f"...<truncated {len(value) - 500} chars>"
        return value
    if isinstance(value, Mapping):
        return {str(key): _sanitize(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_sanitize(item) for item in value]
    if isinstance(value, tuple):
        return [_sanitize(item) for item in value]
    return value


def _coerce_sources(image_path: str | Path | Sequence[str | Path] | None) -> list[Path]:
    if image_path is None:
        return []
    if isinstance(image_path, (str, Path)):
        return [Path(image_path).expanduser().resolve()]
    return [Path(path).expanduser().resolve() for path in image_path]


def _build_content(prompt: str, sources: Sequence[Path]) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for source in sources:
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": _data_url(source),
                },
            }
        )
    return content


def generate_or_edit_image(
    *,
    image_path: str | Path | Sequence[str | Path] | None = None,
    prompt: str,
    output_path: str | Path,
    backend: Mapping[str, Any],
) -> dict[str, Any]:
    model = str(backend.get("model") or DEFAULT_MODEL)
    base_url = str(backend.get("base_url") or DEFAULT_BASE_URL).rstrip("/")
    api_key_envs = _env_names(
        backend.get("api_key_envs", backend.get("api_key_env")),
        default=("TUZI_IMAGE_API_KEY",),
    )
    api_key = _first_env(api_key_envs)
    if not api_key:
        raise RuntimeError(f"missing_tuzi_image_api_key_env:{','.join(api_key_envs)}")

    timeout = float(backend.get("timeout_seconds") or 180)
    stream = bool(backend.get("stream") if backend.get("stream") is not None else False)
    target = Path(output_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    sources = _coerce_sources(image_path)
    operation = str(backend.get("operation") or ("edit" if sources else "generate")).strip().lower() or "generate"

    payload: dict[str, Any] = {
        "model": model,
        "stream": stream,
        "messages": [
            {
                "role": "user",
                "content": _build_content(prompt, sources),
            }
        ],
        "temperature": float(backend.get("temperature") or 0.7),
        "max_tokens": int(backend.get("max_tokens") or 512),
    }

    started = time.time()
    response = _json_request(
        f"{base_url}/v1/chat/completions",
        token=api_key,
        payload=payload,
        timeout=timeout,
    )

    response_text = ""
    candidates = response.get("choices") or response.get("candidates") or []
    if candidates:
        first = candidates[0]
        if isinstance(first, Mapping):
            message = first.get("message") or first.get("content") or {}
            if isinstance(message, Mapping):
                content = message.get("content") or message.get("text") or ""
                if isinstance(content, str):
                    response_text = content
                elif isinstance(content, list):
                    chunks: list[str] = []
                    for item in content:
                        if isinstance(item, Mapping) and isinstance(item.get("text"), str):
                            chunks.append(str(item["text"]))
                    response_text = "\n".join(chunks)
                elif isinstance(content, Mapping) and isinstance(content.get("text"), str):
                    response_text = str(content["text"])
            elif isinstance(message, str):
                response_text = message
    if not response_text:
        response_text = "\n".join(text for text in _iter_strings(response) if text)

    image_url = _find_image_url(response_text) or _find_image_url(response)
    inline_data = _find_inline_data(response)
    if image_url:
        target.write_bytes(_download_bytes(image_url, timeout=timeout))
    elif inline_data:
        _, data = inline_data
        target.write_bytes(base64.b64decode(data))
    else:
        raise RuntimeError("tuzi_chat_image_response_missing_image_payload")

    return {
        "backend": "tuzi_chat_image",
        "model": model,
        "operation": operation,
        "base_url": base_url,
        "stream": stream,
        "input_image_paths": [str(path) for path in sources],
        "input_image_count": len(sources),
        "output_image_path": str(target),
        "image_url": image_url or "",
        "elapsed_seconds": round(time.time() - started, 3),
        "response_text": response_text,
        "response": _sanitize(response),
    }
