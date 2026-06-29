from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from runtime_v4.reviews.runner import run_target_blind_reviews


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run runtime_v4 SOTA LLM review for sealed scientific diagnostic artifacts.")
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--backend-config", required=True)
    parser.add_argument("--mode", default="target_blind", choices=["target_blind"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--max-workers", type=int, default=1, help="Concurrent review API requests. Default keeps legacy serial behavior.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = run_target_blind_reviews(
        run_root=Path(args.run_root),
        backend_config=Path(args.backend_config),
        limit=int(args.limit),
        force=bool(args.force),
        max_workers=int(args.max_workers),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
