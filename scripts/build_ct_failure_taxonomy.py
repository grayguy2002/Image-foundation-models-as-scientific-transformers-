from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any, Callable

from runtime_v4.core.io import utc_now, write_json
from runtime_v4.reports.csv import write_csv


Row = dict[str, str]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a CT locked50 failure taxonomy report from a sealed evidence pack.")
    parser.add_argument("--evidence-pack", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-md", required=True)
    parser.add_argument("--output-csv", required=True)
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


def _finite_values(rows: list[Row], key: str, *, abs_value: bool = False) -> list[float]:
    values: list[float] = []
    for row in rows:
        value = _float(row, key)
        if math.isfinite(value):
            values.append(abs(value) if abs_value else value)
    return values


def _quantile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    values = sorted(values)
    position = q * (len(values) - 1)
    lo = math.floor(position)
    hi = math.ceil(position)
    if lo == hi:
        return float(values[lo])
    weight = position - lo
    return float(values[lo] * (1.0 - weight) + values[hi] * weight)


def _mean(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return float(statistics.mean(finite)) if finite else float("nan")


def _fmt(value: float) -> str:
    return "n/a" if not math.isfinite(value) else f"{value:.3f}"


def _cell_key(row: Row) -> tuple[str, str]:
    return (row["condition_source"], row["prompt_family_id"])


def _best_examples(rows: list[Row], score_fn: Callable[[Row], float], *, limit: int = 3) -> list[dict[str, Any]]:
    scored: list[tuple[float, Row]] = []
    for row in rows:
        score = score_fn(row)
        if math.isfinite(score):
            scored.append((score, row))
    examples: list[dict[str, Any]] = []
    for score, row in sorted(scored, key=lambda item: item[0], reverse=True)[:limit]:
        examples.append(
            {
                "condition_source": row["condition_source"],
                "prompt_family_id": row["prompt_family_id"],
                "index": int(float(row["index"])),
                "sample_id": row["sample_id"],
                "score": score,
                "condition_rmse": _float(row, "condition_rmse"),
                "candidate_rmse": _float(row, "candidate_rmse"),
                "condition_ssim": _float(row, "condition_ssim"),
                "candidate_ssim": _float(row, "candidate_ssim"),
                "drift_rmse": _float(row, "drift_rmse"),
                "drift_mean_shift": _float(row, "drift_mean_shift"),
                "drift_p99_abs_diff": _float(row, "drift_p99_abs_diff"),
                "llm_condition_preservation": _float(row, "llm_condition_preservation"),
                "llm_over_enhancement_safe": _float(row, "llm_over_enhancement_safe"),
                "llm_scientific_usability": _float(row, "llm_scientific_usability"),
                "condition_image": row.get("condition_image", ""),
                "candidate_image": row.get("candidate_image", ""),
            }
        )
    return examples


def _category_payload(
    *,
    name: str,
    question: str,
    signature: str,
    boundary: str,
    rows: list[Row],
    all_rows: list[Row],
    score_fn: Callable[[Row], float],
) -> dict[str, Any]:
    by_cell: list[dict[str, Any]] = []
    groups: dict[tuple[str, str], list[Row]] = {}
    all_groups: dict[tuple[str, str], list[Row]] = {}
    for row in rows:
        groups.setdefault(_cell_key(row), []).append(row)
    for row in all_rows:
        all_groups.setdefault(_cell_key(row), []).append(row)
    for key in sorted(all_groups):
        group = groups.get(key, [])
        denom = len(all_groups[key])
        scores = [score_fn(row) for row in group]
        by_cell.append(
            {
                "condition_source": key[0],
                "prompt_family_id": key[1],
                "count": len(group),
                "denominator": denom,
                "rate": round(len(group) / denom, 4) if denom else 0.0,
                "mean_score": _mean(scores),
            }
        )
    return {
        "category": name,
        "question": question,
        "metric_signature": signature,
        "claim_boundary": boundary,
        "count": len(rows),
        "rate": round(len(rows) / len(all_rows), 4) if all_rows else 0.0,
        "by_cell": by_cell,
        "examples": _best_examples(rows, score_fn, limit=4),
    }


def build_failure_taxonomy(evidence_pack: str | Path) -> dict[str, Any]:
    root = Path(evidence_pack).expanduser().resolve()
    rows = _read_csv(root / "sample_metrics_reviews.csv")
    if not rows:
        raise ValueError(f"empty_sample_metrics:{root}")

    drift_p90 = _quantile(_finite_values(rows, "drift_rmse"), 0.90)
    p99_diff_p90 = _quantile(_finite_values(rows, "drift_p99_abs_diff"), 0.90)
    abs_shift_p90 = _quantile(_finite_values(rows, "drift_mean_shift", abs_value=True), 0.90)
    drift_median = statistics.median(_finite_values(rows, "drift_rmse"))

    def rmse_delta(row: Row) -> float:
        return _float(row, "candidate_rmse") - _float(row, "condition_rmse")

    def ssim_delta(row: Row) -> float:
        return _float(row, "candidate_ssim") - _float(row, "condition_ssim")

    def high_drift(row: Row) -> bool:
        return _float(row, "drift_rmse") >= drift_p90 or _float(row, "llm_condition_preservation") <= 2

    def enhancement(row: Row) -> bool:
        return (
            _float(row, "llm_over_enhancement_safe") <= 2
            or abs(_float(row, "drift_mean_shift")) >= abs_shift_p90
            or _float(row, "drift_p99_abs_diff") >= p99_diff_p90
        )

    categories = [
        _category_payload(
            name="condition_drift",
            question="When does the output stop treating the supplied condition as evidence?",
            signature=f"drift RMSE >= dataset p90 ({_fmt(drift_p90)}) or LLM condition-preservation <= 2.",
            boundary="This detects evidence drift; it does not decide whether a changed output is scientifically correct.",
            rows=[row for row in rows if high_drift(row)],
            all_rows=rows,
            score_fn=lambda row: max(_float(row, "drift_rmse"), 0.0) + max(0.0, 3.0 - _float(row, "llm_condition_preservation")) * 10.0,
        ),
        _category_payload(
            name="internal_enhancement_prior",
            question="When does the model introduce unsupported enhancement or large intensity redistribution?",
            signature=(
                "LLM enhancement-safe <= 2, abs(mean shift) >= dataset p90 "
                f"({_fmt(abs_shift_p90)}), or p99 absolute drift >= dataset p90 ({_fmt(p99_diff_p90)})."
            ),
            boundary="Enhancement risk is a target-blind warning signal, not a clinical or physics-grounded diagnosis by itself.",
            rows=[row for row in rows if enhancement(row)],
            all_rows=rows,
            score_fn=lambda row: max(0.0, 3.0 - _float(row, "llm_over_enhancement_safe")) * 20.0
            + abs(_float(row, "drift_mean_shift"))
            + 0.1 * _float(row, "drift_p99_abs_diff"),
        ),
        _category_payload(
            name="ssim_rmse_mismatch",
            question="When does structural similarity improve while RMSE worsens?",
            signature="candidate SSIM > condition SSIM and candidate RMSE > condition RMSE.",
            boundary="This is a metric-split diagnostic; it does not imply that either SSIM or RMSE is universally wrong.",
            rows=[row for row in rows if ssim_delta(row) > 0.0 and rmse_delta(row) > 0.0],
            all_rows=rows,
            score_fn=lambda row: max(ssim_delta(row), 0.0) * max(rmse_delta(row), 0.0),
        ),
        _category_payload(
            name="reference_degradation",
            question="When does generation move both RMSE and SSIM away from the held-out reference?",
            signature="candidate RMSE > condition RMSE and candidate SSIM < condition SSIM.",
            boundary="Reference metrics are posthoc only; this category should never be available during sealed generation.",
            rows=[row for row in rows if rmse_delta(row) > 0.0 and ssim_delta(row) < 0.0],
            all_rows=rows,
            score_fn=lambda row: max(rmse_delta(row), 0.0) * max(-ssim_delta(row), 0.0),
        ),
        _category_payload(
            name="copy_guard_without_reference_gain",
            question="When does preservation succeed without delivering reference improvement?",
            signature=f"copy-guard prompt, drift RMSE <= dataset median ({_fmt(drift_median)}), and candidate RMSE >= condition RMSE.",
            boundary="This is a limitation of conservative preservation prompts, not a failure of the sealed protocol.",
            rows=[
                row
                for row in rows
                if row["prompt_family_id"] == "ct_copy_guard_v1"
                and _float(row, "drift_rmse") <= drift_median
                and rmse_delta(row) >= 0.0
            ],
            all_rows=rows,
            score_fn=lambda row: max(rmse_delta(row), 0.0) + max(0.0, drift_median - _float(row, "drift_rmse")),
        ),
        _category_payload(
            name="reference_gain_with_large_drift",
            question="When does a candidate improve reference metrics but only by moving far from the condition?",
            signature="candidate RMSE < condition RMSE, candidate SSIM > condition SSIM, and drift RMSE >= dataset p90.",
            boundary="This is a useful success-risk split: target metrics can improve while condition faithfulness remains weak.",
            rows=[row for row in rows if rmse_delta(row) < 0.0 and ssim_delta(row) > 0.0 and _float(row, "drift_rmse") >= drift_p90],
            all_rows=rows,
            score_fn=lambda row: max(-rmse_delta(row), 0.0) * max(ssim_delta(row), 0.0) * max(_float(row, "drift_rmse"), 0.0),
        ),
    ]

    return {
        "schema": "runtime_v4.ct_failure_taxonomy.v1",
        "created_at_utc": utc_now(),
        "evidence_pack": str(root),
        "sample_count": len(rows),
        "cell_count": len({_cell_key(row) for row in rows}),
        "thresholds": {
            "drift_rmse_p90": drift_p90,
            "drift_p99_abs_diff_p90": p99_diff_p90,
            "abs_mean_shift_p90": abs_shift_p90,
            "drift_rmse_median": drift_median,
        },
        "categories": categories,
    }


def _flatten_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for category in payload["categories"]:
        for cell in category["by_cell"]:
            rows.append(
                {
                    "category": category["category"],
                    "condition_source": cell["condition_source"],
                    "prompt_family_id": cell["prompt_family_id"],
                    "count": cell["count"],
                    "denominator": cell["denominator"],
                    "rate": cell["rate"],
                    "mean_score": cell["mean_score"],
                }
            )
    return rows


def _write_markdown(path: str | Path, payload: dict[str, Any]) -> None:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    thresholds = payload["thresholds"]
    lines = [
        "# CT Locked50 Failure Taxonomy",
        "",
        f"- Evidence pack: `{payload['evidence_pack']}`",
        f"- Sample rows: {payload['sample_count']}",
        f"- Matrix cells: {payload['cell_count']}",
        "",
        "This report converts sealed sample-level CT evidence into reusable diagnostic failure categories.",
        "The categories are evidence-analysis tools, not prompt-tuning targets and not final paper figures.",
        "",
        "## Thresholds",
        "",
        "| Threshold | Value |",
        "|---|---:|",
        f"| drift RMSE p90 | {_fmt(float(thresholds['drift_rmse_p90']))} |",
        f"| drift p99-abs-diff p90 | {_fmt(float(thresholds['drift_p99_abs_diff_p90']))} |",
        f"| abs mean-shift p90 | {_fmt(float(thresholds['abs_mean_shift_p90']))} |",
        f"| drift RMSE median | {_fmt(float(thresholds['drift_rmse_median']))} |",
        "",
    ]
    for category in payload["categories"]:
        lines.extend(
            [
                f"## {category['category']}",
                "",
                f"Question: {category['question']}",
                "",
                f"Metric signature: {category['metric_signature']}",
                "",
                f"Claim boundary: {category['claim_boundary']}",
                "",
                f"Overall: {category['count']}/{payload['sample_count']} ({category['rate']:.1%})",
                "",
                "| Condition | Prompt | Count | Rate | Mean score |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for row in category["by_cell"]:
            lines.append(
                "| {condition} | `{prompt}` | {count}/{denom} | {rate:.1%} | {score} |".format(
                    condition=row["condition_source"],
                    prompt=row["prompt_family_id"],
                    count=row["count"],
                    denom=row["denominator"],
                    rate=float(row["rate"]),
                    score=_fmt(float(row["mean_score"])),
                )
            )
        lines.extend(["", "Representative examples:", ""])
        if not category["examples"]:
            lines.append("- None under the current signature.")
        for example in category["examples"]:
            lines.append(
                "- `{condition}/{prompt}` index {index}: RMSE {cond_rmse:.3f}->{cand_rmse:.3f}, "
                "SSIM {cond_ssim:.4f}->{cand_ssim:.4f}, drift {drift:.3f}, score {score:.3f}".format(
                    condition=example["condition_source"],
                    prompt=example["prompt_family_id"],
                    index=example["index"],
                    cond_rmse=float(example["condition_rmse"]),
                    cand_rmse=float(example["candidate_rmse"]),
                    cond_ssim=float(example["condition_ssim"]),
                    cand_ssim=float(example["candidate_ssim"]),
                    drift=float(example["drift_rmse"]),
                    score=float(example["score"]),
                )
            )
        lines.append("")
    target.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = build_failure_taxonomy(args.evidence_pack)
    write_json(args.output_json, payload)
    write_csv(args.output_csv, _flatten_rows(payload))
    _write_markdown(args.output_md, payload)
    print(
        json.dumps(
            {
                "json": str(Path(args.output_json).expanduser().resolve()),
                "markdown": str(Path(args.output_md).expanduser().resolve()),
                "csv": str(Path(args.output_csv).expanduser().resolve()),
                "categories": len(payload["categories"]),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
