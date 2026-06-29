from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from runtime_v4.core.spec import load_experiment_spec, validate_experiment_spec


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate a runtime_v4 diagnostic experiment spec.")
    parser.add_argument("--experiment-spec", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    spec = load_experiment_spec(Path(args.experiment_spec))
    errors = validate_experiment_spec(spec)
    result = {
        "schema": "runtime_v4.experiment_spec_validation.v1",
        "spec_path": str(spec.path),
        "valid": not errors,
        "errors": errors,
        "suggested_command": (
            "python3 -m runtime_v4.scripts.run_scientific_diagnostic "
            f"--experiment-spec {spec.path}"
            + (f" --max-workers {spec.max_workers}" if spec.max_workers else "")
        ),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
