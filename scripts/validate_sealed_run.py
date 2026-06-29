from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from runtime_v4.core.sealed import validate_run_sealed_contract


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate runtime_v4 sealed inference artifacts for a run.")
    parser.add_argument("--run-root", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = validate_run_sealed_contract(Path(args.run_root))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
