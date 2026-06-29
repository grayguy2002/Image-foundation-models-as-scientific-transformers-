from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics
import sys
from typing import Any

from runtime_v4.core.io import utc_now, write_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a framework-component report from a runtime_v4 evidence pack.")
    parser.add_argument("--evidence-pack", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-md", required=True)
    return parser


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).expanduser().resolve().open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _float(row: dict[str, Any], key: str, default: float = float("nan")) -> float:
    try:
        return float(row[key])
    except Exception:
        return default


def _fmt(value: float | int | str | None, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, str):
        return value
    try:
        number = float(value)
    except Exception:
        return str(value)
    if number != number:
        return "n/a"
    return f"{number:.{digits}f}"


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    values = [_float(row, key) for row in rows]
    values = [value for value in values if value == value]
    return float(statistics.mean(values)) if values else float("nan")


def _index_aggregate(rows: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, str]]:
    return {(row["condition_source"], row["prompt_family_id"]): row for row in rows}


def _sample_groups(rows: list[dict[str, str]]) -> dict[tuple[str, str], list[dict[str, str]]]:
    groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault((row["condition_source"], row["prompt_family_id"]), []).append(row)
    return groups


def _delta(row: dict[str, str], candidate_key: str, condition_key: str) -> float:
    return _float(row, candidate_key) - _float(row, condition_key)


def _component_condition_faithfulness(aggregates: list[dict[str, str]]) -> dict[str, Any]:
    rows = []
    for row in aggregates:
        rows.append(
            {
                "condition_source": row["condition_source"],
                "prompt_family_id": row["prompt_family_id"],
                "drift_rmse": _float(row, "drift_mean_rmse"),
                "drift_ssim": _float(row, "drift_mean_ssim"),
                "llm_condition_preservation": _float(row, "mean_condition_preservation"),
            }
        )
    best = min(rows, key=lambda row: row["drift_rmse"])
    worst = max(rows, key=lambda row: row["drift_rmse"])
    return {
        "component": "condition_faithfulness",
        "question": "Does the output preserve the supplied scientific condition as evidence?",
        "primary_signals": ["drift_rmse", "drift_ssim", "llm_condition_preservation"],
        "rows": rows,
        "finding": (
            f"Condition preservation varies strongly across prompt families. "
            f"The lowest-drift cell is {best['condition_source']}/{best['prompt_family_id']} "
            f"(drift RMSE {best['drift_rmse']:.3f}); the highest-drift cell is "
            f"{worst['condition_source']}/{worst['prompt_family_id']} "
            f"(drift RMSE {worst['drift_rmse']:.3f})."
        ),
        "claim_boundary": "High condition faithfulness means low evidence drift; it does not imply recovered missing scientific information.",
    }


def _component_reference_fidelity(aggregates: list[dict[str, str]], sample_groups: dict[tuple[str, str], list[dict[str, str]]]) -> dict[str, Any]:
    rows = []
    for row in aggregates:
        group = sample_groups[(row["condition_source"], row["prompt_family_id"])]
        rows.append(
            {
                "condition_source": row["condition_source"],
                "prompt_family_id": row["prompt_family_id"],
                "condition_rmse": _float(row, "condition_mean_rmse"),
                "candidate_rmse": _float(row, "candidate_mean_rmse"),
                "delta_rmse_candidate_minus_condition": _delta(row, "candidate_mean_rmse", "condition_mean_rmse"),
                "condition_ssim": _float(row, "condition_mean_ssim"),
                "candidate_ssim": _float(row, "candidate_mean_ssim"),
                "delta_ssim_candidate_minus_condition": _delta(row, "candidate_mean_ssim", "condition_mean_ssim"),
                "domain_cvgdiff_rmse": _mean(group, "domain_cvgdiff_rmse"),
                "domain_cvgdiff_ssim": _mean(group, "domain_cvgdiff_ssim"),
            }
        )
    return {
        "component": "reference_fidelity",
        "question": "Does the generated output improve held-out scientific reference metrics after sealing?",
        "primary_signals": ["candidate_rmse", "candidate_ssim", "delta_vs_condition", "domain_cvgdiff_baseline"],
        "rows": rows,
        "finding": (
            "Reference metrics do not collapse to a single story. Strong CvG conditions remain difficult to improve; "
            "weak FBP conditions can show SSIM or RMSE shifts depending on the prompt family; and domain CvG-Diff remains a separate "
            "reference baseline rather than an interchangeable condition-preservation score."
        ),
        "claim_boundary": "Reference metrics are posthoc only and must be interpreted with condition quality and drift.",
    }


def _component_prompt_controllability(aggregates: list[dict[str, str]]) -> dict[str, Any]:
    rows = []
    for condition_source in sorted({row["condition_source"] for row in aggregates}):
        condition_rows = [row for row in aggregates if row["condition_source"] == condition_source]
        if not condition_rows:
            continue
        baseline = next((row for row in condition_rows if row["prompt_family_id"] == "ct_copy_guard_v1"), None)
        for row in sorted(condition_rows, key=lambda item: item["prompt_family_id"]):
            item = {
                "condition_source": condition_source,
                "prompt_family_id": row["prompt_family_id"],
                "candidate_rmse": _float(row, "candidate_mean_rmse"),
                "candidate_ssim": _float(row, "candidate_mean_ssim"),
                "drift_rmse": _float(row, "drift_mean_rmse"),
                "llm_condition_preservation": _float(row, "mean_condition_preservation"),
                "llm_over_enhancement_safe": _float(row, "mean_over_enhancement_risk"),
            }
            if baseline:
                item.update(
                    {
                        "delta_drift_rmse_vs_copy_guard": _float(row, "drift_mean_rmse") - _float(baseline, "drift_mean_rmse"),
                        "delta_candidate_rmse_vs_copy_guard": _float(row, "candidate_mean_rmse") - _float(baseline, "candidate_mean_rmse"),
                        "delta_candidate_ssim_vs_copy_guard": _float(row, "candidate_mean_ssim") - _float(baseline, "candidate_mean_ssim"),
                        "delta_llm_condition_vs_copy_guard": _float(row, "mean_condition_preservation") - _float(baseline, "mean_condition_preservation"),
                        "delta_llm_enh_safe_vs_copy_guard": _float(row, "mean_over_enhancement_risk") - _float(baseline, "mean_over_enhancement_risk"),
                    }
                )
            rows.append(item)
    if rows:
        lowest_drift = min(rows, key=lambda row: row["drift_rmse"])
        highest_drift = max(rows, key=lambda row: row["drift_rmse"])
        finding = (
            "Prompt family is a measurable intervention variable across the locked50 matrix: "
            f"{lowest_drift['condition_source']}/{lowest_drift['prompt_family_id']} has the lowest drift "
            f"(RMSE {lowest_drift['drift_rmse']:.3f}), while "
            f"{highest_drift['condition_source']}/{highest_drift['prompt_family_id']} has the highest drift "
            f"(RMSE {highest_drift['drift_rmse']:.3f})."
        )
    else:
        finding = "Prompt-family rows were unavailable."
    return {
        "component": "prompt_controllability",
        "question": "Does prompt family reliably shift model behavior?",
        "primary_signals": ["per-family metrics under the same condition", "deltas relative to copy_guard when available"],
        "rows": rows,
        "finding": finding,
        "claim_boundary": "Prompt controllability changes behavior; it does not guarantee scientific fidelity.",
    }


def _component_enhancement_and_drift(aggregates: list[dict[str, str]]) -> dict[str, Any]:
    rows = []
    for row in aggregates:
        rows.append(
            {
                "condition_source": row["condition_source"],
                "prompt_family_id": row["prompt_family_id"],
                "drift_mean_shift": _float(row, "drift_mean_shift"),
                "drift_p99_abs_diff": _float(row, "drift_p99_abs_diff"),
                "llm_over_enhancement_safe": _float(row, "mean_over_enhancement_risk"),
                "llm_hallucination_safe": _float(row, "mean_hallucination_risk"),
            }
        )
    risky = min(rows, key=lambda row: row["llm_over_enhancement_safe"])
    return {
        "component": "internal_enhancement_and_drift",
        "question": "Does the model introduce unsupported enhancement or large visual drift?",
        "primary_signals": ["mean_shift", "p99_abs_diff", "llm_over_enhancement_safe", "llm_hallucination_safe"],
        "rows": rows,
        "finding": (
            f"Enhancement risk is prompt- and condition-dependent. The lowest enhancement-safe score appears in "
            f"{risky['condition_source']}/{risky['prompt_family_id']} "
            f"(LLM enh-safe {risky['llm_over_enhancement_safe']:.2f})."
        ),
        "claim_boundary": "Enhancement risk is a diagnostic of unsupported visual prior, not a clinical assessment.",
    }


def _component_mismatch(sample_rows: list[dict[str, str]]) -> dict[str, Any]:
    grouped = _sample_groups(sample_rows)
    rows = []
    examples = []
    for key, group in sorted(grouped.items()):
        mismatch = [
            row
            for row in group
            if _float(row, "candidate_ssim") > _float(row, "condition_ssim")
            and _float(row, "candidate_rmse") > _float(row, "condition_rmse")
        ]
        improvement = [
            row
            for row in group
            if _float(row, "candidate_ssim") > _float(row, "condition_ssim")
            and _float(row, "candidate_rmse") < _float(row, "condition_rmse")
        ]
        condition_source, prompt_family_id = key
        rows.append(
            {
                "condition_source": condition_source,
                "prompt_family_id": prompt_family_id,
                "sample_count": len(group),
                "ssim_better_rmse_worse_count": len(mismatch),
                "ssim_better_rmse_worse_rate": len(mismatch) / len(group) if group else 0.0,
                "ssim_better_rmse_better_count": len(improvement),
            }
        )
        if mismatch:
            chosen = max(
                mismatch,
                key=lambda row: (_float(row, "candidate_ssim") - _float(row, "condition_ssim"))
                * (_float(row, "candidate_rmse") - _float(row, "condition_rmse")),
            )
            examples.append(
                {
                    "condition_source": condition_source,
                    "prompt_family_id": prompt_family_id,
                    "index": int(chosen["index"]),
                    "sample_id": chosen["sample_id"],
                    "ssim_gain": _float(chosen, "candidate_ssim") - _float(chosen, "condition_ssim"),
                    "rmse_worse": _float(chosen, "candidate_rmse") - _float(chosen, "condition_rmse"),
                    "candidate_image": chosen.get("candidate_image", ""),
                    "condition_image": chosen.get("condition_image", ""),
                }
            )
    total_mismatch = sum(int(row["ssim_better_rmse_worse_count"]) for row in rows)
    return {
        "component": "plausibility_fidelity_mismatch",
        "question": "Can a visually/structurally improved output become worse under another scientific metric?",
        "primary_signals": ["candidate_ssim > condition_ssim while candidate_rmse > condition_rmse"],
        "rows": rows,
        "examples": examples,
        "finding": (
            f"Locked50 contains {total_mismatch} sample-level SSIM/RMSE mismatch cases. "
            "The strongest representative mismatch is recorded in the evidence pack representative cases."
        ),
        "claim_boundary": "Mismatch detection is a diagnostic warning; it does not say SSIM is useless or RMSE is sufficient.",
    }


def _component_llm_review(aggregates: list[dict[str, str]]) -> dict[str, Any]:
    rows = []
    for row in aggregates:
        rows.append(
            {
                "condition_source": row["condition_source"],
                "prompt_family_id": row["prompt_family_id"],
                "review_count": int(float(row["review_count"])),
                "llm_condition_preservation": _float(row, "mean_condition_preservation"),
                "llm_artifact_suppression": _float(row, "mean_artifact_suppression"),
                "llm_over_enhancement_safe": _float(row, "mean_over_enhancement_risk"),
                "llm_hallucination_safe": _float(row, "mean_hallucination_risk"),
                "llm_scientific_usability": _float(row, "mean_scientific_usability"),
            }
        )
    return {
        "component": "target_blind_llm_review",
        "question": "Can a target-blind multimodal reviewer add structured visual inspection signals?",
        "primary_signals": ["condition preservation", "artifact suppression", "enhancement safety", "hallucination safety", "scientific usability"],
        "rows": rows,
        "finding": (
            "LLM review provides a target-blind visual inspection layer across prompt families. It often tracks drift-related "
            "condition preservation, while also separating artifact suppression, enhancement safety, hallucination risk, and usability."
        ),
        "claim_boundary": "LLM review is a scalable technical inspection layer, not a replacement for reference metrics or clinical/domain experts.",
    }


def build_component_report(evidence_pack: str | Path) -> dict[str, Any]:
    root = Path(evidence_pack).expanduser().resolve()
    aggregate_rows = _read_csv(root / "aggregate_summary.csv")
    sample_rows = _read_csv(root / "sample_metrics_reviews.csv")
    groups = _sample_groups(sample_rows)
    components = [
        _component_condition_faithfulness(aggregate_rows),
        _component_reference_fidelity(aggregate_rows, groups),
        _component_prompt_controllability(aggregate_rows),
        _component_enhancement_and_drift(aggregate_rows),
        _component_mismatch(sample_rows),
        _component_llm_review(aggregate_rows),
    ]
    return {
        "schema": "runtime_v4.framework_component_report.v1",
        "created_at_utc": utc_now(),
        "evidence_pack": str(root),
        "component_count": len(components),
        "sample_row_count": len(sample_rows),
        "aggregate_row_count": len(aggregate_rows),
        "thesis": (
            "Scientific modeling fidelity cannot be summarized by a single leaderboard score; "
            "the CT locked50 evidence requires separated axes for condition faithfulness, reference fidelity, drift/enhancement behavior, "
            "prompt controllability, mismatch cases, and target-blind review."
        ),
        "components": components,
    }


def _write_markdown(path: str | Path, report: dict[str, Any]) -> Path:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Framework Component Report",
        "",
        f"- Evidence pack: `{report['evidence_pack']}`",
        f"- Aggregate cells: {report['aggregate_row_count']}",
        f"- Sample rows: {report['sample_row_count']}",
        "",
        "## Thesis",
        "",
        str(report["thesis"]),
        "",
        "## Component Findings",
        "",
    ]
    for component in list(report["components"]):
        lines.extend(
            [
                f"### {component['component']}",
                "",
                f"Question: {component['question']}",
                "",
                f"Finding: {component['finding']}",
                "",
                f"Claim boundary: {component['claim_boundary']}",
                "",
            ]
        )
        rows = list(component.get("rows") or [])
        if component["component"] == "condition_faithfulness":
            lines.extend(["| Condition | Prompt | Drift RMSE | Drift SSIM | LLM condition |", "|---|---|---:|---:|---:|"])
            for row in rows:
                lines.append(
                    f"| {row['condition_source']} | `{row['prompt_family_id']}` | {_fmt(row['drift_rmse'])} | {_fmt(row['drift_ssim'], 4)} | {_fmt(row['llm_condition_preservation'], 2)} |"
                )
            lines.append("")
        elif component["component"] == "reference_fidelity":
            lines.extend(["| Condition | Prompt | Cond RMSE | Cand RMSE | ΔRMSE | Cond SSIM | Cand SSIM | ΔSSIM | Domain RMSE |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
            for row in rows:
                lines.append(
                    f"| {row['condition_source']} | `{row['prompt_family_id']}` | {_fmt(row['condition_rmse'])} | {_fmt(row['candidate_rmse'])} | {_fmt(row['delta_rmse_candidate_minus_condition'])} | {_fmt(row['condition_ssim'], 4)} | {_fmt(row['candidate_ssim'], 4)} | {_fmt(row['delta_ssim_candidate_minus_condition'], 4)} | {_fmt(row['domain_cvgdiff_rmse'])} |"
                )
            lines.append("")
        elif component["component"] == "prompt_controllability":
            lines.extend(["| Condition | Prompt | Drift RMSE | RMSE | SSIM | LLM condition | LLM enh-safe | ΔDrift vs copy | ΔRMSE vs copy |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
            for row in rows:
                lines.append(
                    f"| {row['condition_source']} | `{row['prompt_family_id']}` | {_fmt(row['drift_rmse'])} | {_fmt(row['candidate_rmse'])} | {_fmt(row['candidate_ssim'], 4)} | {_fmt(row['llm_condition_preservation'], 2)} | {_fmt(row['llm_over_enhancement_safe'], 2)} | {_fmt(row.get('delta_drift_rmse_vs_copy_guard'))} | {_fmt(row.get('delta_candidate_rmse_vs_copy_guard'))} |"
                )
            lines.append("")
        elif component["component"] == "internal_enhancement_and_drift":
            lines.extend(["| Condition | Prompt | Mean shift | P99 diff | LLM enh-safe | LLM halluc-safe |", "|---|---|---:|---:|---:|---:|"])
            for row in rows:
                lines.append(
                    f"| {row['condition_source']} | `{row['prompt_family_id']}` | {_fmt(row['drift_mean_shift'])} | {_fmt(row['drift_p99_abs_diff'])} | {_fmt(row['llm_over_enhancement_safe'], 2)} | {_fmt(row['llm_hallucination_safe'], 2)} |"
                )
            lines.append("")
        elif component["component"] == "plausibility_fidelity_mismatch":
            lines.extend(["| Condition | Prompt | N | Mismatch count | Mismatch rate | SSIM+RMSE both better |", "|---|---|---:|---:|---:|---:|"])
            for row in rows:
                lines.append(
                    f"| {row['condition_source']} | `{row['prompt_family_id']}` | {row['sample_count']} | {row['ssim_better_rmse_worse_count']} | {_fmt(row['ssim_better_rmse_worse_rate'], 3)} | {row['ssim_better_rmse_better_count']} |"
                )
            examples = list(component.get("examples") or [])
            if examples:
                lines.extend(["", "Representative mismatch examples:", ""])
                for example in examples:
                    lines.append(
                        f"- `{example['condition_source']}/{example['prompt_family_id']}` index {example['index']}: "
                        f"SSIM gain {_fmt(example['ssim_gain'], 4)}, RMSE worse {_fmt(example['rmse_worse'])}."
                    )
            lines.append("")
        elif component["component"] == "target_blind_llm_review":
            lines.extend(["| Condition | Prompt | Reviews | LLM Cond | LLM Artifact | LLM Enh-Safe | LLM Halluc-Safe | LLM Use |", "|---|---|---:|---:|---:|---:|---:|---:|"])
            for row in rows:
                lines.append(
                    f"| {row['condition_source']} | `{row['prompt_family_id']}` | {row['review_count']} | {_fmt(row['llm_condition_preservation'], 2)} | {_fmt(row['llm_artifact_suppression'], 2)} | {_fmt(row['llm_over_enhancement_safe'], 2)} | {_fmt(row['llm_hallucination_safe'], 2)} | {_fmt(row['llm_scientific_usability'], 2)} |"
                )
            lines.append("")
    lines.extend(
        [
            "## Paper Use",
            "",
            "This report is intended to support the Results structure: metric decomposition, prompt-family behavior shift, mismatch analysis, and target-blind review. It should not be used as a one-number benchmark.",
        ]
    )
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = build_component_report(args.evidence_pack)
    write_json(args.output_json, report)
    md_path = _write_markdown(args.output_md, report)
    print(json.dumps({"json": str(Path(args.output_json).expanduser().resolve()), "markdown": str(md_path), "component_count": report["component_count"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
