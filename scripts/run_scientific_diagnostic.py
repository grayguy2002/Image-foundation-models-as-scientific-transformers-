from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime_v4.core.runner import run_diagnostic
from runtime_v4.core.spec import load_experiment_spec, validate_experiment_spec


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a runtime_v4 scientific diagnostic experiment.")
    parser.add_argument("--experiment-spec", required=True)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Concurrent sample-level API requests. Overrides experiment-spec max_workers when provided.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    spec = load_experiment_spec(Path(args.experiment_spec))
    errors = validate_experiment_spec(spec)
    if errors:
        print(json.dumps({"valid": False, "errors": errors}, ensure_ascii=False, indent=2))
        return 2
    resolved_max_workers = int(args.max_workers) if args.max_workers is not None else int(spec.max_workers or 1)
    result = run_diagnostic(
        spec,
        force=args.force,
        skip_existing=args.skip_existing,
        dry_run=args.dry_run,
        max_workers=resolved_max_workers,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
