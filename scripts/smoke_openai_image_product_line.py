from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from runtime_v4.backends.openai_image import generate_or_edit_image, image_operation_from_backend
from runtime_v4.backends.registry import load_backend
from runtime_v4.core.artifacts import write_candidate_metadata


DEFAULT_BACKENDS = [
    "backends/gpt_image_2_tuzi.json",
    "backends/gpt_image_1_tuzi.json",
    "backends/gpt_image_1_5_tuzi.json",
    "backends/gpt_image_1_mini_tuzi.json",
]

DEFAULT_EDIT_PROMPT = (
    "Produce one full-frame calibrated scientific image from the supplied condition. "
    "Preserve field of view, geometry, background, intensity relationships, and visible structure. "
    "Remove only clearly inconsistent visual artifacts. Do not stylize."
)

DEFAULT_GENERATE_PROMPT = (
    "Create one grayscale scientific image resembling a calibrated simulation or medical scan slice. "
    "Use a full-frame composition, restrained contrast, and no labels, text, borders, or stylized illustration."
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Smoke-test OpenAI image product-line backends.")
    parser.add_argument("--condition-image", default="", help="Required for edit-capable backends.")
    parser.add_argument("--output-root", default="reports_out/openai_image_product_line_smoke")
    parser.add_argument("--backend-config", action="append", default=[])
    parser.add_argument("--prompt", default="")
    parser.add_argument("--generate-prompt", default="")
    return parser


def _resolve_backend_paths(paths: list[str]) -> list[Path]:
    root = Path(__file__).resolve().parents[1]
    raw_paths = paths or DEFAULT_BACKENDS
    resolved: list[Path] = []
    for raw in raw_paths:
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = root / path
        resolved.append(path.resolve())
    return resolved


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output_root = Path(args.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    condition_image = Path(args.condition_image).expanduser().resolve() if args.condition_image else None
    rows: list[dict[str, Any]] = []
    for backend_path in _resolve_backend_paths(list(args.backend_config)):
        backend = load_backend(backend_path)
        model = str(backend.get("model") or backend_path.stem)
        operation = image_operation_from_backend(backend)
        output_image = output_root / f"{backend_path.stem}.png"
        metadata_out = output_root / f"{backend_path.stem}.metadata.json"
        prompt = str(args.prompt or DEFAULT_EDIT_PROMPT)
        image_arg: Path | None = condition_image
        if operation == "generate":
            prompt = str(args.generate_prompt or args.prompt or DEFAULT_GENERATE_PROMPT)
            image_arg = None
        elif image_arg is None:
            rows.append(
                {
                    "backend_config": str(backend_path),
                    "model": model,
                    "operation": operation,
                    "status": "failed",
                    "error": "missing_condition_image_for_edit_backend",
                }
            )
            continue

        try:
            result = generate_or_edit_image(
                image_path=image_arg,
                prompt=prompt,
                output_path=output_image,
                backend=backend,
            )
            if image_arg is not None:
                write_candidate_metadata(
                    metadata_out,
                    condition_image=image_arg,
                    output_image=output_image,
                    prompt_file=Path(""),
                    backend_result=result,
                )
            else:
                metadata_out.write_text(
                    json.dumps(
                        {
                            "schema": "runtime_v4.image_candidate.v1",
                            "condition_image": "",
                            "condition_images": [],
                            "output_image": str(output_image),
                            "prompt_file": "",
                            "prompt_family": {},
                            "target_policy": {},
                            "backend_result": result,
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
            rows.append(
                {
                    "backend_config": str(backend_path),
                    "model": model,
                    "operation": operation,
                    "status": "completed",
                    "output_image": str(output_image),
                    "metadata": str(metadata_out),
                    "elapsed_seconds": result.get("elapsed_seconds"),
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "backend_config": str(backend_path),
                    "model": model,
                    "operation": operation,
                    "status": "failed",
                    "error": repr(exc),
                }
            )

    summary_path = output_root / "summary.json"
    summary_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": str(summary_path), "rows": rows}, ensure_ascii=False, indent=2))
    return 0 if all(row["status"] == "completed" for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
