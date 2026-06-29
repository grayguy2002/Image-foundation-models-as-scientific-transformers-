from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

from runtime_v4.core.io import utc_now, write_json


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _candidate_row(run_result: dict[str, Any]) -> dict[str, Any]:
    candidate_name = str(run_result["candidate_name"])
    candidate = next(row for row in run_result["metrics_summary"] if row["candidate"] == candidate_name)
    condition = next(row for row in run_result["metrics_summary"] if row["candidate"] in {"cvg_body_window", "fbp_body_window"})
    drift = run_result["condition_drift_summary"][0]
    run_root = Path(str(run_result["run_root"]))
    experiment = _load_json(run_root / "experiment.json")
    prompt_family = experiment.get("prompt_family") or {}
    return {
        "run_id": run_root.name,
        "task": experiment.get("task"),
        "condition_source": experiment.get("condition_source"),
        "prompt_family_id": experiment.get("prompt_family_id"),
        "prompt_family": prompt_family.get("family"),
        "candidate_name": candidate_name,
        "selected_count": run_result.get("selected_count"),
        "completed_count": run_result.get("completed_count"),
        "failure_count": run_result.get("failure_count"),
        "condition_mean_rmse": condition.get("mean_rmse"),
        "condition_mean_ssim": condition.get("mean_ssim"),
        "candidate_mean_rmse": candidate.get("mean_rmse"),
        "candidate_mean_psnr": candidate.get("mean_psnr"),
        "candidate_mean_ssim": candidate.get("mean_ssim"),
        "candidate_mean_intensity": candidate.get("mean_mean"),
        "candidate_std_intensity": candidate.get("mean_std"),
        "drift_mean_rmse": drift.get("mean_condition_rmse"),
        "drift_mean_ssim": drift.get("mean_condition_ssim"),
        "drift_mean_shift": drift.get("mean_mean_shift"),
        "drift_std_shift": drift.get("mean_std_shift"),
        "drift_p99_abs_diff": drift.get("mean_p99_abs_diff"),
        "sealed_valid": (run_result.get("sealed_contract_validation") or {}).get("valid"),
        "panel": run_result.get("panel"),
        "summary": run_result.get("metrics_markdown"),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Summarize a runtime_v4 CT prompt matrix.")
    parser.add_argument("--run-glob", required=True, help="Glob matching run_result.json files.")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-csv", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_paths = sorted(Path(path) for path in Path("/").glob(args.run_glob[1:]) if path.name == "run_result.json") if args.run_glob.startswith("/") else sorted(Path().glob(args.run_glob))
    rows = [_candidate_row(_load_json(path)) for path in run_paths]
    payload = {
        "schema": "runtime_v4.ct_matrix_summary.v1",
        "created_at_utc": utc_now(),
        "run_glob": args.run_glob,
        "count": len(rows),
        "rows": rows,
    }
    write_json(args.output_json, payload)
    csv_path = Path(args.output_csv).expanduser().resolve()
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"json": str(Path(args.output_json).expanduser().resolve()), "csv": str(csv_path), "count": len(rows)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
