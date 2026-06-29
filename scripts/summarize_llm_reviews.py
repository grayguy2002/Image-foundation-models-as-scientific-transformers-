from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics
import sys
from typing import Any

from runtime_v4.core.io import read_json, utc_now, write_json
from runtime_v4.reviews.schema import REVIEW_DIMENSIONS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Aggregate runtime_v4 LLM review summaries.")
    parser.add_argument("--summary-glob", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-csv", required=True)
    return parser


def _glob_paths(pattern: str) -> list[Path]:
    if pattern.startswith("/"):
        return sorted(Path(path) for path in Path("/").glob(pattern[1:]))
    return sorted(Path().glob(pattern))


def _mean(values: list[int]) -> float | str:
    return float(statistics.mean(values)) if values else ""


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary_paths = _glob_paths(args.summary_glob)
    rows: list[dict[str, Any]] = []
    aggregate_rows: list[dict[str, Any]] = []
    for path in summary_paths:
        summary = read_json(path)
        run_root = Path(str(summary.get("run_root") or ""))
        experiment = read_json(run_root / "experiment.json")
        run_rows = list(summary.get("rows") or [])
        rows.extend({**dict(row), "run_id": run_root.name, "prompt_family_id": experiment.get("prompt_family_id")} for row in run_rows)
        aggregate: dict[str, Any] = {
            "run_id": run_root.name,
            "prompt_family_id": experiment.get("prompt_family_id"),
            "condition_source": experiment.get("condition_source"),
            "reviewer_backend_model": summary.get("reviewer_model"),
            "review_count": len(run_rows),
        }
        for dimension in REVIEW_DIMENSIONS:
            vals: list[int] = []
            for row in run_rows:
                try:
                    value = int(dict(row).get(dimension))
                except Exception:
                    continue
                vals.append(value)
            aggregate[f"mean_{dimension}"] = _mean(vals)
        aggregate_rows.append(aggregate)

    payload = {
        "schema": "runtime_v4.llm_review_matrix_summary.v1",
        "created_at_utc": utc_now(),
        "summary_glob": args.summary_glob,
        "run_count": len(summary_paths),
        "review_count": len(rows),
        "aggregate_rows": aggregate_rows,
        "rows": rows,
    }
    write_json(args.output_json, payload)

    csv_path = Path(args.output_csv).expanduser().resolve()
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(aggregate_rows[0].keys()) if aggregate_rows else []
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(aggregate_rows)
    print(json.dumps({"json": str(Path(args.output_json).expanduser().resolve()), "csv": str(csv_path), "run_count": len(summary_paths), "review_count": len(rows)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
