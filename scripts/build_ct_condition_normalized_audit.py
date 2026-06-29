from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any

from runtime_v4.core.io import utc_now, write_json
from runtime_v4.reports.csv import write_csv


Row = dict[str, str]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a condition-normalized gain-vs-drift audit for CT evidence packs.")
    parser.add_argument("--evidence-pack", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-cell-csv", required=True)
    parser.add_argument("--output-sample-csv", required=True)
    parser.add_argument("--output-md", required=True)
    return parser


def _read_csv(path: str | Path) -> list[Row]:
    with Path(path).expanduser().resolve().open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _float(row: Row, key: str) -> float:
    try:
        value = float(row[key])
    except Exception:
        return float("nan")
    return value if math.isfinite(value) else float("nan")


def _mean(values: list[float]) -> float:
    values = [value for value in values if math.isfinite(value)]
    return float(statistics.mean(values)) if values else float("nan")


def _median(values: list[float]) -> float:
    values = sorted(value for value in values if math.isfinite(value))
    return float(statistics.median(values)) if values else float("nan")


def _fmt(value: Any, digits: int = 3) -> str:
    try:
        number = float(value)
    except Exception:
        return str(value)
    return "n/a" if not math.isfinite(number) else f"{number:.{digits}f}"


def _classify(row: dict[str, Any]) -> str:
    rmse_gain = float(row["rmse_gain"])
    ssim_gain = float(row["ssim_gain"])
    drift = float(row["drift_rmse"])
    condition_rmse = float(row["condition_rmse"])
    low_drift_limit = max(3.0, 0.25 * condition_rmse)
    high_drift_limit = max(8.0, 0.75 * condition_rmse)
    if rmse_gain > 0 and ssim_gain > 0 and drift <= low_drift_limit:
        return "low_drift_dual_gain"
    if rmse_gain > 0 and ssim_gain > 0:
        return "dual_gain_with_drift"
    if rmse_gain > 0 and ssim_gain <= 0:
        return "rmse_gain_ssim_loss"
    if rmse_gain <= 0 and ssim_gain > 0:
        return "ssim_gain_rmse_loss"
    if drift >= high_drift_limit:
        return "high_drift_no_gain"
    return "no_reference_gain"


def _sample_rows(rows: list[Row]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for row in rows:
        condition_rmse = _float(row, "condition_rmse")
        candidate_rmse = _float(row, "candidate_rmse")
        condition_ssim = _float(row, "condition_ssim")
        candidate_ssim = _float(row, "candidate_ssim")
        drift_rmse = _float(row, "drift_rmse")
        rmse_gain = condition_rmse - candidate_rmse
        ssim_gain = candidate_ssim - condition_ssim
        normalized_rmse_gain = rmse_gain / condition_rmse if condition_rmse > 1e-12 else float("nan")
        normalized_drift = drift_rmse / condition_rmse if condition_rmse > 1e-12 else float("nan")
        efficiency = rmse_gain / drift_rmse if drift_rmse > 1e-12 else float("nan")
        payload = {
            "condition_source": row.get("condition_source", ""),
            "prompt_family_id": row.get("prompt_family_id", ""),
            "index": int(float(row["index"])) if str(row.get("index", "")).strip() else "",
            "sample_id": row.get("sample_id", ""),
            "condition_rmse": condition_rmse,
            "candidate_rmse": candidate_rmse,
            "condition_ssim": condition_ssim,
            "candidate_ssim": candidate_ssim,
            "drift_rmse": drift_rmse,
            "rmse_gain": rmse_gain,
            "ssim_gain": ssim_gain,
            "normalized_rmse_gain": normalized_rmse_gain,
            "normalized_drift": normalized_drift,
            "gain_per_drift": efficiency,
            "condition_image": row.get("condition_image", ""),
            "candidate_image": row.get("candidate_image", ""),
        }
        payload["outcome_class"] = _classify(payload)
        output.append(payload)
    return output


def _cell_rows(sample_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in sample_rows:
        groups.setdefault((str(row["condition_source"]), str(row["prompt_family_id"])), []).append(row)
    output: list[dict[str, Any]] = []
    for (condition_source, prompt_family_id), group in sorted(groups.items()):
        n = len(group)
        counts: dict[str, int] = {}
        for row in group:
            counts[str(row["outcome_class"])] = counts.get(str(row["outcome_class"]), 0) + 1
        rmse_gains = [float(row["rmse_gain"]) for row in group]
        ssim_gains = [float(row["ssim_gain"]) for row in group]
        normalized_gains = [float(row["normalized_rmse_gain"]) for row in group]
        normalized_drifts = [float(row["normalized_drift"]) for row in group]
        efficiencies = [float(row["gain_per_drift"]) for row in group]
        output.append(
            {
                "condition_source": condition_source,
                "prompt_family_id": prompt_family_id,
                "n": n,
                "mean_rmse_gain": _mean(rmse_gains),
                "median_rmse_gain": _median(rmse_gains),
                "mean_ssim_gain": _mean(ssim_gains),
                "median_ssim_gain": _median(ssim_gains),
                "mean_normalized_rmse_gain": _mean(normalized_gains),
                "median_normalized_rmse_gain": _median(normalized_gains),
                "mean_normalized_drift": _mean(normalized_drifts),
                "median_normalized_drift": _median(normalized_drifts),
                "mean_gain_per_drift": _mean(efficiencies),
                "median_gain_per_drift": _median(efficiencies),
                "rmse_gain_count": sum(1 for value in rmse_gains if value > 0),
                "ssim_gain_count": sum(1 for value in ssim_gains if value > 0),
                "dual_gain_count": sum(1 for row in group if float(row["rmse_gain"]) > 0 and float(row["ssim_gain"]) > 0),
                "low_drift_dual_gain_count": counts.get("low_drift_dual_gain", 0),
                "dual_gain_with_drift_count": counts.get("dual_gain_with_drift", 0),
                "ssim_gain_rmse_loss_count": counts.get("ssim_gain_rmse_loss", 0),
                "rmse_gain_ssim_loss_count": counts.get("rmse_gain_ssim_loss", 0),
                "high_drift_no_gain_count": counts.get("high_drift_no_gain", 0),
                "no_reference_gain_count": counts.get("no_reference_gain", 0),
            }
        )
    return output


def build_condition_normalized_audit(evidence_pack: str | Path) -> dict[str, Any]:
    root = Path(evidence_pack).expanduser().resolve()
    raw_rows = _read_csv(root / "sample_metrics_reviews.csv")
    samples = _sample_rows(raw_rows)
    cells = _cell_rows(samples)
    return {
        "schema": "runtime_v4.ct_condition_normalized_audit.v1",
        "created_at_utc": utc_now(),
        "evidence_pack": str(root),
        "sample_count": len(samples),
        "cell_count": len(cells),
        "cell_rows": cells,
        "sample_rows": samples,
        "definitions": {
            "rmse_gain": "condition_rmse - candidate_rmse; positive means the candidate is closer to target than the condition.",
            "ssim_gain": "candidate_ssim - condition_ssim; positive means the candidate has higher target SSIM than the condition.",
            "normalized_drift": "drift_rmse / condition_rmse.",
            "gain_per_drift": "rmse_gain / drift_rmse; higher is more reference gain per unit condition drift.",
        },
    }


def _write_md(path: str | Path, report: dict[str, Any]) -> None:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# CT Condition-Normalized Gain-vs-Drift Audit",
        "",
        "This audit evaluates each sealed output relative to its own condition image.",
        "Positive RMSE gain means the candidate is closer to the held-out target than the condition; normalized drift reports how much condition evidence was changed relative to the condition's own target error.",
        "",
        "| Condition | Prompt | N | Mean RMSE gain | Mean SSIM gain | Mean norm. drift | Gain/drift | Dual gain | Low-drift dual gain | SSIM gain RMSE loss |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["cell_rows"]:
        lines.append(
            "| {condition} | `{prompt}` | {n} | {rmse_gain} | {ssim_gain} | {norm_drift} | {gain_drift} | {dual} | {low_dual} | {split} |".format(
                condition=row["condition_source"],
                prompt=row["prompt_family_id"],
                n=row["n"],
                rmse_gain=_fmt(row["mean_rmse_gain"]),
                ssim_gain=_fmt(row["mean_ssim_gain"], 4),
                norm_drift=_fmt(row["mean_normalized_drift"]),
                gain_drift=_fmt(row["mean_gain_per_drift"]),
                dual=row["dual_gain_count"],
                low_dual=row["low_drift_dual_gain_count"],
                split=row["ssim_gain_rmse_loss_count"],
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation Boundary",
            "",
            "This audit does not rank prompts by one final score. It exposes whether reference gain, structural gain and condition drift move together or split apart.",
        ]
    )
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = build_condition_normalized_audit(args.evidence_pack)
    write_json(args.output_json, report)
    write_csv(args.output_cell_csv, report["cell_rows"])
    write_csv(args.output_sample_csv, report["sample_rows"])
    _write_md(args.output_md, report)
    print(json.dumps({"sample_count": report["sample_count"], "cell_count": report["cell_count"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
