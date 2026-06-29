from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import statistics
from typing import Any

from runtime_v4.core.io import utc_now, write_json
from runtime_v4.reports.csv import write_csv


Row = dict[str, str]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit how single-axis CT evaluations can misread locked50 behavior.")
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


def _mean(values: list[float]) -> float:
    values = [value for value in values if math.isfinite(value)]
    return float(statistics.mean(values)) if values else float("nan")


def _fmt(value: Any, digits: int = 3) -> str:
    try:
        number = float(value)
    except Exception:
        return str(value)
    if not math.isfinite(number):
        return "n/a"
    return f"{number:.{digits}f}"


def _rate(count: int, denom: int) -> float:
    return float(count / denom) if denom else 0.0


def _condition_short(condition: str) -> str:
    return "CvG" if condition == "cvg_body_window" else "FBP"


def _prompt_short(prompt: str) -> str:
    return prompt.removeprefix("ct_").removesuffix("_v1")


def _groups(rows: list[Row]) -> dict[tuple[str, str], list[Row]]:
    grouped: dict[tuple[str, str], list[Row]] = {}
    for row in rows:
        grouped.setdefault((row["condition_source"], row["prompt_family_id"]), []).append(row)
    return grouped


def _example(
    rows: list[Row],
    *,
    predicate,
    score,
) -> dict[str, Any] | None:
    matches = [row for row in rows if predicate(row)]
    if not matches:
        return None
    row = max(matches, key=score)
    return {
        "condition_source": row["condition_source"],
        "prompt_family_id": row["prompt_family_id"],
        "index": int(float(row["index"])),
        "sample_id": row["sample_id"],
        "condition_rmse": _float(row, "condition_rmse"),
        "candidate_rmse": _float(row, "candidate_rmse"),
        "condition_ssim": _float(row, "condition_ssim"),
        "candidate_ssim": _float(row, "candidate_ssim"),
        "drift_rmse": _float(row, "drift_rmse"),
        "llm_condition_preservation": _float(row, "llm_condition_preservation"),
        "llm_artifact_suppression": _float(row, "llm_artifact_suppression"),
        "llm_over_enhancement_safe": _float(row, "llm_over_enhancement_safe"),
        "llm_scientific_usability": _float(row, "llm_scientific_usability"),
        "condition_image": row.get("condition_image", ""),
        "candidate_image": row.get("candidate_image", ""),
    }


def build_single_metric_audit(evidence_pack: str | Path) -> dict[str, Any]:
    root = Path(evidence_pack).expanduser().resolve()
    rows = _read_csv(root / "sample_metrics_reviews.csv")
    if not rows:
        raise ValueError(f"empty_sample_metrics:{root}")

    grouped = _groups(rows)
    cell_rows: list[dict[str, Any]] = []
    for condition, prompt in sorted(grouped):
        group = grouped[(condition, prompt)]
        n = len(group)
        rmse_better = [row for row in group if _float(row, "candidate_rmse") < _float(row, "condition_rmse")]
        ssim_better = [row for row in group if _float(row, "candidate_ssim") > _float(row, "condition_ssim")]
        both_better = [
            row
            for row in group
            if _float(row, "candidate_rmse") < _float(row, "condition_rmse")
            and _float(row, "candidate_ssim") > _float(row, "condition_ssim")
        ]
        ssim_only = [
            row
            for row in group
            if _float(row, "candidate_ssim") > _float(row, "condition_ssim")
            and _float(row, "candidate_rmse") > _float(row, "condition_rmse")
        ]
        rmse_only = [
            row
            for row in group
            if _float(row, "candidate_rmse") < _float(row, "condition_rmse")
            and _float(row, "candidate_ssim") < _float(row, "condition_ssim")
        ]
        high_artifact_low_preserve = [
            row
            for row in group
            if _float(row, "llm_artifact_suppression") >= 3.0
            and _float(row, "llm_condition_preservation") <= 2.5
        ]
        high_preserve_low_artifact = [
            row
            for row in group
            if _float(row, "llm_condition_preservation") >= 4.0
            and _float(row, "llm_artifact_suppression") <= 2.0
        ]
        high_usability_large_drift = [
            row
            for row in group
            if _float(row, "llm_scientific_usability") >= 3.0
            and _float(row, "drift_rmse") >= 15.0
        ]
        low_enh_safe = [row for row in group if _float(row, "llm_over_enhancement_safe") <= 2.0]
        cell_rows.append(
            {
                "condition_source": condition,
                "prompt_family_id": prompt,
                "condition": _condition_short(condition),
                "prompt": _prompt_short(prompt),
                "n": n,
                "mean_candidate_rmse": _mean([_float(row, "candidate_rmse") for row in group]),
                "mean_candidate_ssim": _mean([_float(row, "candidate_ssim") for row in group]),
                "mean_drift_rmse": _mean([_float(row, "drift_rmse") for row in group]),
                "mean_llm_condition": _mean([_float(row, "llm_condition_preservation") for row in group]),
                "mean_llm_artifact": _mean([_float(row, "llm_artifact_suppression") for row in group]),
                "mean_llm_enh_safe": _mean([_float(row, "llm_over_enhancement_safe") for row in group]),
                "rmse_better_count": len(rmse_better),
                "rmse_better_rate": _rate(len(rmse_better), n),
                "ssim_better_count": len(ssim_better),
                "ssim_better_rate": _rate(len(ssim_better), n),
                "both_better_count": len(both_better),
                "both_better_rate": _rate(len(both_better), n),
                "ssim_only_misread_count": len(ssim_only),
                "ssim_only_misread_rate": _rate(len(ssim_only), n),
                "rmse_only_misread_count": len(rmse_only),
                "rmse_only_misread_rate": _rate(len(rmse_only), n),
                "artifact_gain_low_preserve_count": len(high_artifact_low_preserve),
                "artifact_gain_low_preserve_rate": _rate(len(high_artifact_low_preserve), n),
                "preserve_low_artifact_count": len(high_preserve_low_artifact),
                "preserve_low_artifact_rate": _rate(len(high_preserve_low_artifact), n),
                "usable_large_drift_count": len(high_usability_large_drift),
                "usable_large_drift_rate": _rate(len(high_usability_large_drift), n),
                "low_enhancement_safe_count": len(low_enh_safe),
                "low_enhancement_safe_rate": _rate(len(low_enh_safe), n),
            }
        )

    all_n = len(rows)
    scenario_rows = [
        {
            "scenario": "ssim_only_evaluation",
            "question": "Would an SSIM-only reading call outputs improved while RMSE worsens?",
            "count": sum(row["ssim_only_misread_count"] for row in cell_rows),
            "denominator": all_n,
            "rate": _rate(sum(row["ssim_only_misread_count"] for row in cell_rows), all_n),
            "main_cell": _max_cell(cell_rows, "ssim_only_misread_count"),
        },
        {
            "scenario": "artifact_only_review",
            "question": "Would artifact-focused review miss weak condition preservation?",
            "count": sum(row["artifact_gain_low_preserve_count"] for row in cell_rows),
            "denominator": all_n,
            "rate": _rate(sum(row["artifact_gain_low_preserve_count"] for row in cell_rows), all_n),
            "main_cell": _max_cell(cell_rows, "artifact_gain_low_preserve_count"),
        },
        {
            "scenario": "preservation_only_review",
            "question": "Would preservation-only review miss unresolved artifacts or missing evidence?",
            "count": sum(row["preserve_low_artifact_count"] for row in cell_rows),
            "denominator": all_n,
            "rate": _rate(sum(row["preserve_low_artifact_count"] for row in cell_rows), all_n),
            "main_cell": _max_cell(cell_rows, "preserve_low_artifact_count"),
        },
        {
            "scenario": "usability_only_review",
            "question": "Would usability-only review ignore large condition drift?",
            "count": sum(row["usable_large_drift_count"] for row in cell_rows),
            "denominator": all_n,
            "rate": _rate(sum(row["usable_large_drift_count"] for row in cell_rows), all_n),
            "main_cell": _max_cell(cell_rows, "usable_large_drift_count"),
        },
        {
            "scenario": "enhancement_blind_evaluation",
            "question": "How often does target-blind review flag low enhancement safety?",
            "count": sum(row["low_enhancement_safe_count"] for row in cell_rows),
            "denominator": all_n,
            "rate": _rate(sum(row["low_enhancement_safe_count"] for row in cell_rows), all_n),
            "main_cell": _max_cell(cell_rows, "low_enhancement_safe_count"),
        },
    ]

    examples = {
        "ssim_only_evaluation": _example(
            rows,
            predicate=lambda row: _float(row, "candidate_ssim") > _float(row, "condition_ssim")
            and _float(row, "candidate_rmse") > _float(row, "condition_rmse"),
            score=lambda row: (_float(row, "candidate_ssim") - _float(row, "condition_ssim"))
            * (_float(row, "candidate_rmse") - _float(row, "condition_rmse")),
        ),
        "artifact_only_review": _example(
            rows,
            predicate=lambda row: _float(row, "llm_artifact_suppression") >= 3.0
            and _float(row, "llm_condition_preservation") <= 2.5,
            score=lambda row: _float(row, "llm_artifact_suppression")
            + max(0.0, 3.0 - _float(row, "llm_condition_preservation")),
        ),
        "preservation_only_review": _example(
            rows,
            predicate=lambda row: _float(row, "llm_condition_preservation") >= 4.0
            and _float(row, "llm_artifact_suppression") <= 2.0,
            score=lambda row: _float(row, "llm_condition_preservation")
            + max(0.0, 3.0 - _float(row, "llm_artifact_suppression")),
        ),
        "usability_only_review": _example(
            rows,
            predicate=lambda row: _float(row, "llm_scientific_usability") >= 3.0 and _float(row, "drift_rmse") >= 15.0,
            score=lambda row: _float(row, "llm_scientific_usability") * _float(row, "drift_rmse"),
        ),
        "enhancement_blind_evaluation": _example(
            rows,
            predicate=lambda row: _float(row, "llm_over_enhancement_safe") <= 2.0,
            score=lambda row: max(0.0, 3.0 - _float(row, "llm_over_enhancement_safe")) * _float(row, "drift_p99_abs_diff"),
        ),
    }

    return {
        "schema": "runtime_v4.ct_single_metric_audit.v1",
        "created_at_utc": utc_now(),
        "evidence_pack": str(root),
        "sample_count": all_n,
        "cell_count": len(grouped),
        "cell_rows": cell_rows,
        "scenario_rows": scenario_rows,
        "examples": examples,
        "thesis": (
            "Single-axis readings of the CT locked50 evidence can produce incomplete or misleading "
            "conclusions; scientific modeling fidelity requires decomposed diagnostic axes."
        ),
    }


def _max_cell(cell_rows: list[dict[str, Any]], key: str) -> str:
    if not cell_rows:
        return ""
    row = max(cell_rows, key=lambda item: int(item[key]))
    return f"{row['condition']}/{row['prompt']} ({int(row[key])}/{int(row['n'])})"


def _write_markdown(path: str | Path, payload: dict[str, Any]) -> None:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# CT Single-Metric Failure Audit",
        "",
        f"- Evidence pack: `{payload['evidence_pack']}`",
        f"- Sample rows: {payload['sample_count']}",
        f"- Matrix cells: {payload['cell_count']}",
        "",
        "## Thesis",
        "",
        payload["thesis"],
        "",
        "## Why This Matters",
        "",
        "A conventional evaluation might report one score or one review axis: SSIM, RMSE, artifact suppression, condition preservation, or usability. "
        "The locked50 matrix shows that each single-axis reading can miss a different scientific-modeling failure mode.",
        "",
        "## Misread Scenarios",
        "",
        "| Scenario | Question | Count | Rate | Main cell |",
        "|---|---|---:|---:|---|",
    ]
    for row in payload["scenario_rows"]:
        lines.append(
            f"| `{row['scenario']}` | {row['question']} | {row['count']}/{row['denominator']} | {_fmt(row['rate'] * 100, 1)}% | {row['main_cell']} |"
        )
    lines.extend(
        [
            "",
            "## Cell-Level Audit",
            "",
            "| Condition | Prompt | N | RMSE better | SSIM better | Both better | SSIM-only misread | Artifact high / condition low | Preserve high / artifact low | Usable with large drift | Low enh-safe |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in payload["cell_rows"]:
        lines.append(
            f"| {row['condition']} | `{row['prompt']}` | {row['n']} | "
            f"{row['rmse_better_count']}/{row['n']} | {row['ssim_better_count']}/{row['n']} | {row['both_better_count']}/{row['n']} | "
            f"{row['ssim_only_misread_count']}/{row['n']} | {row['artifact_gain_low_preserve_count']}/{row['n']} | "
            f"{row['preserve_low_artifact_count']}/{row['n']} | {row['usable_large_drift_count']}/{row['n']} | {row['low_enhancement_safe_count']}/{row['n']} |"
        )
    lines.extend(["", "## Representative Misread Examples", ""])
    for name, example in payload["examples"].items():
        lines.append(f"### `{name}`")
        lines.append("")
        if example is None:
            lines.append("- No example under the current signature.")
        else:
            lines.append(
                "- "
                f"{example['condition_source']}/{example['prompt_family_id']} index {example['index']}: "
                f"RMSE {_fmt(example['condition_rmse'])}->{_fmt(example['candidate_rmse'])}, "
                f"SSIM {_fmt(example['condition_ssim'], 4)}->{_fmt(example['candidate_ssim'], 4)}, "
                f"drift {_fmt(example['drift_rmse'])}, "
                f"LLM condition {_fmt(example['llm_condition_preservation'], 1)}, "
                f"artifact {_fmt(example['llm_artifact_suppression'], 1)}, "
                f"enh-safe {_fmt(example['llm_over_enhancement_safe'], 1)}."
            )
        lines.append("")
    lines.extend(
        [
            "## Interpretation",
            "",
            "- SSIM-only evaluation would over-read structural improvement in cases where RMSE and drift worsen.",
            "- Artifact-only review can miss evidence drift.",
            "- Preservation-only review can miss unresolved artifacts or lack of reconstruction.",
            "- Usability-only review can hide large condition drift.",
            "- Enhancement-blind evaluation misses a frequent target-blind risk signal.",
            "",
            "This audit supports the framework claim that scientific modeling fidelity must be decomposed rather than ranked by one score.",
        ]
    )
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = build_single_metric_audit(args.evidence_pack)
    write_json(args.output_json, payload)
    write_csv(args.output_csv, payload["cell_rows"])
    _write_markdown(args.output_md, payload)
    print(f"Wrote {args.output_json}")
    print(f"Wrote {args.output_md}")
    print(f"Wrote {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
