from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Mapping
from urllib import error, request

from runtime_v4.core.io import read_json, write_json


DEFAULT_PROMPT = (
    "Create one clean grayscale scientific image with a centered structure, subtle background texture, "
    "and no text, labels, or decorative styling."
)
DEFAULT_BASE_URL = "https://api.tu-zi.com"
IMAGE_URL_RE = re.compile(
    r"!\[[^\]]*\]\((https?://[^)\s]+)\)|(https?://[^\s<>'\"\]]+\.(?:png|jpe?g|webp)(?:\?[^\s<>'\"\]]*)?)",
    re.IGNORECASE,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Smoke-test gemini-2.5-flash-image through the Tuzi API.")
    parser.add_argument(
        "--backend-config",
        default="/Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/backends/gemini_2_5_flash_image_tuzi.json",
    )
    parser.add_argument(
        "--output-image",
        default="/Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/reports_out/gemini_2_5_flash_image_smoke/candidate.png",
    )
    parser.add_argument(
        "--metadata-out",
        default="/Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/reports_out/gemini_2_5_flash_image_smoke/candidate.metadata.json",
    )
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--timeout-seconds", type=float, default=180.0)
    return parser


def _first_env(names: list[str]) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value.strip().strip('"').strip("'").strip("“”")
    return None


def _json_request(url: str, *, token: str, payload: Mapping[str, Any], timeout: float) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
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


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    backend = read_json(args.backend_config)
    model = str(backend.get("model") or "gemini-2.5-flash-image")
    base_url = str(backend.get("base_url") or DEFAULT_BASE_URL).rstrip("/")
    api_key_envs = [str(name) for name in backend.get("api_key_envs", ["TUZI_IMAGE_API_KEY"])]
    api_key = _first_env(api_key_envs)
    if not api_key:
        raise RuntimeError(f"missing_tuzi_image_api_key_env:{','.join(api_key_envs)}")

    output_image = Path(args.output_image).expanduser().resolve()
    metadata_out = Path(args.metadata_out).expanduser().resolve()
    output_image.parent.mkdir(parents=True, exist_ok=True)
    metadata_out.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "contents": [
            {
                "parts": [
                    {
                        "text": str(args.prompt),
                    }
                ]
            }
        ],
        "generationConfig": {
            "responseModalities": ["IMAGE", "TEXT"],
            "imageConfig": {
                "aspectRatio": str(backend.get("aspect_ratio") or "4:3"),
                **(
                    {"imageSize": str(backend.get("image_size"))}
                    if backend.get("image_size")
                    else {}
                ),
            },
        },
    }

    started = time.time()
    response = _json_request(
        f"{base_url}/v1beta/models/{model}:generateContent",
        token=api_key,
        payload=payload,
        timeout=float(args.timeout_seconds or backend.get("timeout_seconds") or 180),
    )

    image_url = _find_image_url(response)
    inline_data = _find_inline_data(response)
    if image_url:
        output_image.write_bytes(_download_bytes(image_url, timeout=float(args.timeout_seconds)))
    elif inline_data:
        mime_type, data = inline_data
        if mime_type == "image/png":
            output_image.write_bytes(base64.b64decode(data))
        else:
            output_image.write_bytes(base64.b64decode(data))
    else:
        raise RuntimeError("tuzi_gemini_response_missing_image_payload")

    response_texts = [text for text in _iter_strings(response) if "http" in text or "![image]" in text]
    metadata = {
        "schema": "runtime_v4.gemini_image_smoke.v1",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "backend_config": str(Path(args.backend_config).expanduser().resolve()),
        "base_url": base_url,
        "model": model,
        "prompt": str(args.prompt),
        "image_url": image_url or "",
        "inline_data_mime_type": inline_data[0] if inline_data else "",
        "output_image": str(output_image),
        "elapsed_seconds": round(time.time() - started, 3),
        "response_text_snippets": response_texts[:5],
        "response": _sanitize(response),
    }
    write_json(metadata_out, metadata)

    print(
        json.dumps(
            {
                "status": "completed",
                "model": model,
                "output_image": str(output_image),
                "metadata": str(metadata_out),
                "image_url": image_url,
                "elapsed_seconds": metadata["elapsed_seconds"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
