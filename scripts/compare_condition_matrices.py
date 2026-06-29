from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

from runtime_v4.core.io import utc_now, write_json


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).expanduser().resolve().open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _float(row: dict[str, str], key: str) -> float:
    return float(row[key])


def _index(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    return {row["prompt_family_id"]: row for row in rows}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare two runtime_v4 CT condition prompt matrices.")
    parser.add_argument("--left-label", required=True)
    parser.add_argument("--left-metrics", required=True)
    parser.add_argument("--left-reviews", required=True)
    parser.add_argument("--right-label", required=True)
    parser.add_argument("--right-metrics", required=True)
    parser.add_argument("--right-reviews", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-md", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    left_metrics = _index(_read_csv(args.left_metrics))
    right_metrics = _index(_read_csv(args.right_metrics))
    left_reviews = _index(_read_csv(args.left_reviews))
    right_reviews = _index(_read_csv(args.right_reviews))
    prompt_ids = sorted(set(left_metrics).intersection(right_metrics))
    rows: list[dict[str, Any]] = []
    for prompt_id in prompt_ids:
        lm = left_metrics[prompt_id]
        rm = right_metrics[prompt_id]
        lr = left_reviews.get(prompt_id, {})
        rr = right_reviews.get(prompt_id, {})
        rows.append(
            {
                "prompt_family_id": prompt_id,
                f"{args.left_label}_rmse": _float(lm, "candidate_mean_rmse"),
                f"{args.right_label}_rmse": _float(rm, "candidate_mean_rmse"),
                "delta_rmse_right_minus_left": _float(rm, "candidate_mean_rmse") - _float(lm, "candidate_mean_rmse"),
                f"{args.left_label}_ssim": _float(lm, "candidate_mean_ssim"),
                f"{args.right_label}_ssim": _float(rm, "candidate_mean_ssim"),
                "delta_ssim_right_minus_left": _float(rm, "candidate_mean_ssim") - _float(lm, "candidate_mean_ssim"),
                f"{args.left_label}_drift_rmse": _float(lm, "drift_mean_rmse"),
                f"{args.right_label}_drift_rmse": _float(rm, "drift_mean_rmse"),
                "delta_drift_rmse_right_minus_left": _float(rm, "drift_mean_rmse") - _float(lm, "drift_mean_rmse"),
                f"{args.left_label}_llm_condition": float(lr.get("mean_condition_preservation", "nan")),
                f"{args.right_label}_llm_condition": float(rr.get("mean_condition_preservation", "nan")),
                f"{args.left_label}_llm_usability": float(lr.get("mean_scientific_usability", "nan")),
                f"{args.right_label}_llm_usability": float(rr.get("mean_scientific_usability", "nan")),
            }
        )
    payload = {
        "schema": "runtime_v4.condition_matrix_comparison.v1",
        "created_at_utc": utc_now(),
        "left_label": args.left_label,
        "right_label": args.right_label,
        "rows": rows,
    }
    write_json(args.output_json, payload)
    md_path = Path(args.output_md).expanduser().resolve()
    md_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# CT Condition Matrix Comparison",
        "",
        f"Left condition: `{args.left_label}`. Right condition: `{args.right_label}`.",
        "",
        "| Prompt | Left RMSE | Right RMSE | ΔRMSE | Left SSIM | Right SSIM | ΔSSIM | Left Drift | Right Drift | ΔDrift | Left LLM Cond | Right LLM Cond | Left LLM Use | Right LLM Use |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {prompt} | {lrmse:.3f} | {rrmse:.3f} | {drmse:.3f} | {lssim:.4f} | {rssim:.4f} | {dssim:.4f} | {ldrift:.3f} | {rdrift:.3f} | {ddrift:.3f} | {llc:.2f} | {rlc:.2f} | {llu:.2f} | {rlu:.2f} |".format(
                prompt=row["prompt_family_id"],
                lrmse=row[f"{args.left_label}_rmse"],
                rrmse=row[f"{args.right_label}_rmse"],
                drmse=row["delta_rmse_right_minus_left"],
                lssim=row[f"{args.left_label}_ssim"],
                rssim=row[f"{args.right_label}_ssim"],
                dssim=row["delta_ssim_right_minus_left"],
                ldrift=row[f"{args.left_label}_drift_rmse"],
                rdrift=row[f"{args.right_label}_drift_rmse"],
                ddrift=row["delta_drift_rmse_right_minus_left"],
                llc=row[f"{args.left_label}_llm_condition"],
                rlc=row[f"{args.right_label}_llm_condition"],
                llu=row[f"{args.left_label}_llm_usability"],
                rlu=row[f"{args.right_label}_llm_usability"],
            )
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"json": str(Path(args.output_json).expanduser().resolve()), "markdown": str(md_path), "count": len(rows)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
