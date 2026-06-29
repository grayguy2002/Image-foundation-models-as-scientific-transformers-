from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from runtime_v4.backends.registry import generate_image_candidate, load_backend
from runtime_v4.core.artifacts import write_candidate_metadata


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate one image candidate with a runtime_v4 backend.")
    parser.add_argument("--condition-image", required=True)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--prompt-file", default="")
    parser.add_argument("--backend-config", required=True)
    parser.add_argument("--output-image", required=True)
    parser.add_argument("--metadata-out", default="")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.prompt_file:
        prompt_file = Path(args.prompt_file).expanduser().resolve()
        prompt = prompt_file.read_text(encoding="utf-8")
    elif args.prompt:
        prompt_file = Path("")
        prompt = str(args.prompt)
    else:
        raise ValueError("generate_image_candidate_requires_prompt")

    backend = load_backend(args.backend_config)
    condition_image = Path(args.condition_image).expanduser().resolve()
    output_image = Path(args.output_image).expanduser().resolve()
    result = generate_image_candidate(
        condition_image=condition_image,
        prompt=prompt,
        output_image=output_image,
        backend=backend,
    )
    metadata_out = Path(args.metadata_out).expanduser().resolve() if args.metadata_out else output_image.with_suffix(".metadata.json")
    write_candidate_metadata(
        metadata_out,
        condition_image=condition_image,
        output_image=output_image,
        prompt_file=prompt_file if str(prompt_file) else Path(""),
        backend_result=result,
    )
    print(json.dumps({"output_image": str(output_image), "metadata": str(metadata_out)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

