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


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).expanduser().resolve().open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _float(row: dict[str, str], key: str) -> float:
    return float(row[key])


def _maybe_float(row: dict[str, str], key: str) -> float | None:
    try:
        value = float(row[key])
    except Exception:
        return None
    if math.isnan(value) or math.isinf(value):
        return None
    return value


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    mx = statistics.mean(xs)
    my = statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx <= 1e-12 or dy <= 1e-12:
        return None
    return float(num / (dx * dy))


def _ranks(values: list[float]) -> list[float]:
    sorted_pairs = sorted((value, index) for index, value in enumerate(values))
    ranks = [0.0] * len(values)
    i = 0
    while i < len(sorted_pairs):
        j = i
        while j + 1 < len(sorted_pairs) and sorted_pairs[j + 1][0] == sorted_pairs[i][0]:
            j += 1
        rank = (i + j + 2) / 2.0
        for _, index in sorted_pairs[i : j + 1]:
            ranks[index] = rank
        i = j + 1
    return ranks


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    return _pearson(_ranks(xs), _ranks(ys))


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a runtime_v4 metric-review agreement report.")
    parser.add_argument("--metric-summary-csv", required=True)
    parser.add_argument("--review-summary-csv", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-md", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    metric_rows = _read_csv(args.metric_summary_csv)
    review_rows = _read_csv(args.review_summary_csv)
    reviews = {row.get("run_id") or row["prompt_family_id"]: row for row in review_rows}
    merged: list[dict[str, Any]] = []
    for metric in metric_rows:
        run_id = metric.get("run_id") or ""
        prompt_id = metric["prompt_family_id"]
        review = reviews.get(run_id) or reviews.get(prompt_id)
        if not review:
            continue
        merged.append(
            {
                "run_id": run_id,
                "prompt_family_id": prompt_id,
                "condition_source": metric["condition_source"],
                "candidate_mean_rmse": _maybe_float(metric, "candidate_mean_rmse"),
                "candidate_mean_ssim": _maybe_float(metric, "candidate_mean_ssim"),
                "drift_mean_rmse": _maybe_float(metric, "drift_mean_rmse"),
                "drift_mean_ssim": _maybe_float(metric, "drift_mean_ssim"),
                "drift_mean_shift": _maybe_float(metric, "drift_mean_shift"),
                "review_count": int(float(review["review_count"])),
                "llm_condition_preservation": _maybe_float(review, "mean_condition_preservation"),
                "llm_artifact_suppression": _maybe_float(review, "mean_artifact_suppression"),
                "llm_over_enhancement_safe": _maybe_float(review, "mean_over_enhancement_risk"),
                "llm_hallucination_safe": _maybe_float(review, "mean_hallucination_risk"),
                "llm_scientific_usability": _maybe_float(review, "mean_scientific_usability"),
            }
        )

    pairs = {
        "drift_rmse_vs_llm_condition_preservation": ("drift_mean_rmse", "llm_condition_preservation"),
        "drift_ssim_vs_llm_condition_preservation": ("drift_mean_ssim", "llm_condition_preservation"),
        "mean_shift_vs_llm_over_enhancement_safe": ("drift_mean_shift", "llm_over_enhancement_safe"),
        "target_ssim_vs_llm_scientific_usability": ("candidate_mean_ssim", "llm_scientific_usability"),
        "target_rmse_vs_llm_scientific_usability": ("candidate_mean_rmse", "llm_scientific_usability"),
    }
    agreement: dict[str, dict[str, float | None]] = {}
    for name, (x_key, y_key) in pairs.items():
        paired = [
            (float(row[x_key]), float(row[y_key]))
            for row in merged
            if row.get(x_key) is not None and row.get(y_key) is not None
        ]
        xs = [pair[0] for pair in paired]
        ys = [pair[1] for pair in paired]
        agreement[name] = {"n": len(paired), "pearson": _pearson(xs, ys), "spearman": _spearman(xs, ys)}

    payload = {
        "schema": "runtime_v4.metric_review_agreement.v1",
        "created_at_utc": utc_now(),
        "n_runs": len(merged),
        "n_prompt_families": len({row["prompt_family_id"] for row in merged}),
        "note": "Correlations are diagnostic sanity checks, not statistical claims.",
        "merged_rows": merged,
        "agreement": agreement,
    }
    write_json(args.output_json, payload)

    md_path = Path(args.output_md).expanduser().resolve()
    md_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Metric-Review Agreement Report",
        "",
        "This report merges posthoc diagnostic metrics with target-blind SOTA LLM review scores.",
        "Agreement values are diagnostic sanity checks, not statistical claims.",
        "",
        "## Merged Prompt-Family Rows",
        "",
        "| Run | Prompt | RMSE | SSIM | Drift RMSE | Drift SSIM | LLM Cond | LLM Enh-Safe | LLM Usability |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in merged:
        lines.append(
            "| {run} | {prompt} | {rmse} | {ssim} | {drift_rmse} | {drift_ssim} | {llm_cond} | {llm_enh} | {llm_use} |".format(
                run=row["run_id"],
                prompt=row["prompt_family_id"],
                rmse=_fmt(row["candidate_mean_rmse"]),
                ssim=_fmt(row["candidate_mean_ssim"]),
                drift_rmse=_fmt(row["drift_mean_rmse"]),
                drift_ssim=_fmt(row["drift_mean_ssim"]),
                llm_cond=_fmt(row["llm_condition_preservation"]),
                llm_enh=_fmt(row["llm_over_enhancement_safe"]),
                llm_use=_fmt(row["llm_scientific_usability"]),
            )
        )
    lines.extend(["", "## Agreement Checks", "", "| Pair | N | Pearson | Spearman |", "|---|---:|---:|---:|"])
    for name, values in agreement.items():
        lines.append(f"| `{name}` | {values['n']} | {_fmt(values['pearson'])} | {_fmt(values['spearman'])} |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"json": str(Path(args.output_json).expanduser().resolve()), "markdown": str(md_path), "n": len(merged)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
