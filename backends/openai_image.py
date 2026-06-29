from __future__ import annotations

import base64
import os
from pathlib import Path
import time
from typing import Any, Iterable, Mapping, Sequence
import urllib.request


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
            return value
    return None


def openai_client_kwargs_from_backend(backend: Mapping[str, Any]) -> dict[str, Any]:
    api_key_envs = _env_names(
        backend.get("api_key_envs", backend.get("api_key_env")),
        default=("CODEX_API_KEY_OPENAI", "OPENAI_API_KEY"),
    )
    base_url_envs = _env_names(
        backend.get("base_url_envs", backend.get("base_url_env")),
        default=("OPENAI_BASE_URL",),
    )
    kwargs: dict[str, Any] = {}
    api_key = _first_env(api_key_envs)
    base_url = str(backend.get("base_url") or "") or _first_env(base_url_envs)
    if api_key:
        kwargs["api_key"] = api_key
    if base_url:
        kwargs["base_url"] = base_url
    return kwargs


def _extract_b64(result: Any) -> str:
    data = getattr(result, "data", None)
    if data is None and isinstance(result, Mapping):
        data = result.get("data")
    if not data:
        raise RuntimeError("image_backend_empty_response")
    first = data[0]
    value = getattr(first, "b64_json", None)
    if value is None and isinstance(first, Mapping):
        value = first.get("b64_json")
    if not value:
        raise RuntimeError("image_backend_missing_b64_json")
    return str(value)


def _extract_image_bytes(result: Any) -> bytes:
    data = getattr(result, "data", None)
    if data is None and isinstance(result, Mapping):
        data = result.get("data")
    if not data:
        raise RuntimeError("image_backend_empty_response")
    first = data[0]
    b64_value = getattr(first, "b64_json", None)
    if b64_value is None and isinstance(first, Mapping):
        b64_value = first.get("b64_json")
    if b64_value:
        return base64.b64decode(str(b64_value))
    url_value = getattr(first, "url", None)
    if url_value is None and isinstance(first, Mapping):
        url_value = first.get("url")
    if url_value:
        with urllib.request.urlopen(str(url_value), timeout=120) as response:
            return response.read()
    raise RuntimeError("image_backend_missing_image_payload")


def image_operation_from_backend(backend: Mapping[str, Any]) -> str:
    operation = str(backend.get("operation") or backend.get("endpoint") or "edit").strip().lower()
    if operation in {"image_edit", "images_edit", "edits"}:
        return "edit"
    if operation in {"image_generate", "images_generate", "generations"}:
        return "generate"
    if operation not in {"edit", "generate"}:
        raise ValueError(f"unsupported_openai_image_operation:{operation}")
    return operation


def _add_request_param(
    params: dict[str, Any],
    backend: Mapping[str, Any],
    key: str,
    *,
    api_key: str | None = None,
    default: Any = None,
) -> None:
    value = backend.get(key, default)
    if value is None:
        return
    if isinstance(value, str) and not value:
        return
    params[api_key or key] = value


def generate_or_edit_image(
    *,
    image_path: str | Path | Sequence[str | Path] | None = None,
    prompt: str,
    output_path: str | Path,
    backend: Mapping[str, Any],
) -> dict[str, Any]:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("openai_sdk_missing: install openai") from exc

    model = str(backend.get("model") or "gpt-image-2")
    operation = image_operation_from_backend(backend)
    timeout = float(backend.get("timeout_seconds") or 180)
    client = OpenAI(timeout=timeout, **openai_client_kwargs_from_backend(backend))

    if image_path is None:
        sources: list[Path] = []
    elif isinstance(image_path, (str, Path)):
        sources = [Path(image_path).expanduser().resolve()]
    else:
        sources = [Path(path).expanduser().resolve() for path in image_path]
    if operation == "edit" and not sources:
        raise RuntimeError("image_backend_requires_condition_image")

    target = Path(output_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)

    started = time.time()
    request: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
    }
    _add_request_param(request, backend, "size", default="1024x1024")
    _add_request_param(request, backend, "quality", default="low" if operation == "edit" else None)
    _add_request_param(request, backend, "output_format", default="png" if operation == "edit" else None)
    _add_request_param(request, backend, "response_format")
    _add_request_param(request, backend, "background")
    _add_request_param(request, backend, "input_fidelity")
    _add_request_param(request, backend, "moderation")
    _add_request_param(request, backend, "style")
    _add_request_param(request, backend, "n")

    if operation == "edit":
        handles = [source.open("rb") for source in sources]
        try:
            request["image"] = handles[0] if len(handles) == 1 else handles
            result = client.images.edit(**request)
        finally:
            for handle in handles:
                handle.close()
    else:
        result = client.images.generate(**request)

    target.write_bytes(_extract_image_bytes(result))
    return {
        "backend": f"openai_compatible_images_{operation}",
        "model": model,
        "operation": operation,
        "size": str(request.get("size", "")),
        "quality": str(request.get("quality", "")),
        "input_image_paths": [str(source) for source in sources],
        "input_image_count": len(sources) if operation == "edit" else 0,
        "output_image_path": str(target),
        "elapsed_seconds": round(time.time() - started, 3),
    }


def edit_image(
    *,
    image_path: str | Path | Sequence[str | Path],
    prompt: str,
    output_path: str | Path,
    backend: Mapping[str, Any],
) -> dict[str, Any]:
    return generate_or_edit_image(
        image_path=image_path,
        prompt=prompt,
        output_path=output_path,
        backend={**dict(backend), "operation": "edit"},
    )
