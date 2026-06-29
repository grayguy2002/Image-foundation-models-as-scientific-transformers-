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

from runtime_v4.backends.tuzi_chat_image import generate_or_edit_image as generate_tuzi_chat_image
from runtime_v4.core.io import read_json, write_json


DEFAULT_PROMPT = (
    "Create one clean grayscale scientific image with a centered structure, subtle background texture, "
    "and no text, labels, or decorative styling."
)
DEFAULT_MODEL = "seedream-5.0"
DEFAULT_BACKEND_CONFIG = Path(__file__).resolve().parents[1] / "backends" / "seedream_5_0_tuzi.json"
IMAGE_URL_RE = re.compile(
    r"!\[[^\]]*\]\((https?://[^)\s]+)\)|(https?://[^\s<>'\"\]]+\.(?:png|jpe?g|webp)(?:\?[^\s<>'\"\]]*)?)",
    re.IGNORECASE,
)
SEEDREAM_SUFFIXES = (
    "Return a single Markdown image link and nothing else.",
    "Do not add decorative illustration, painterly effects, or extra narrative text.",
)
MODEL_PROMPT_SUFFIXES = {
    "seedream-5.0": SEEDREAM_SUFFIXES,
    "seedream-3.0": SEEDREAM_SUFFIXES,
    "qwen-image-2.0": (
        "Return a single Markdown image link and nothing else.",
        "Do not add decorative illustration, painterly effects, or extra narrative text.",
    ),
    "gemini-2.5-flash": (
        "Return a single Markdown image link and nothing else.",
        "Do not add decorative illustration, painterly effects, or extra narrative text.",
    ),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Smoke-test Tuzi chat-image models through one unified script.")
    parser.add_argument(
        "--backend-config",
        default=str(DEFAULT_BACKEND_CONFIG),
    )
    parser.add_argument(
        "--output-image",
        default="/Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/reports_out/tuzi_chat_image_smoke/candidate.png",
    )
    parser.add_argument(
        "--metadata-out",
        default="/Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/reports_out/tuzi_chat_image_smoke/candidate.metadata.json",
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


def _build_prompt(model: str, prompt: str) -> str:
    suffixes = MODEL_PROMPT_SUFFIXES.get(model, MODEL_PROMPT_SUFFIXES[DEFAULT_MODEL])
    return "\n".join([prompt, *suffixes])


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    backend = read_json(args.backend_config)
    model = str(backend.get("model") or DEFAULT_MODEL)
    base_url = str(backend.get("base_url") or "https://api.tu-zi.com").rstrip("/")
    api_key_envs = [str(name) for name in backend.get("api_key_envs", ["TUZI_IMAGE_API_KEY"])]
    api_key = _first_env(api_key_envs)
    if not api_key:
        raise RuntimeError(f"missing_tuzi_image_api_key_env:{','.join(api_key_envs)}")

    output_image = Path(args.output_image).expanduser().resolve()
    metadata_out = Path(args.metadata_out).expanduser().resolve()
    output_image.parent.mkdir(parents=True, exist_ok=True)
    metadata_out.parent.mkdir(parents=True, exist_ok=True)

    prompt = _build_prompt(model, str(args.prompt))
    started = time.time()
    backend_result = generate_tuzi_chat_image(
        image_path=None,
        prompt=prompt,
        output_path=output_image,
        backend={**backend, "model": model},
    )
    response_text = str(backend_result.get("response_text") or "")
    image_url = str(backend_result.get("image_url") or "")

    metadata = {
        "schema": "runtime_v4.tuzi_chat_image_smoke.v1",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "backend_config": str(Path(args.backend_config).expanduser().resolve()),
        "base_url": base_url,
        "model": model,
        "prompt": str(args.prompt),
        "final_prompt": prompt,
        "image_url": image_url or "",
        "output_image": str(output_image),
        "elapsed_seconds": round(time.time() - started, 3),
        "response_text_snippet": response_text[:2000],
        "response": backend_result.get("response", {}),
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
