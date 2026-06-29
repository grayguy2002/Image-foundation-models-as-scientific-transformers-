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


EPS = 1e-12
SUPPORTED_CASES = {"ct_sparse_view", "reaction_diffusion_forecast", "sleipner_timelapse_forecast"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit reference-directed transformation alignment for evidence binding.")
    parser.add_argument(
        "--sample-profile-root",
        default=str(Path(__file__).resolve().parents[1] / "evidence_packs" / "sample_metric_profiles_v1"),
    )
    parser.add_argument(
        "--output-root",
        default=str(Path(__file__).resolve().parents[1] / "evidence_packs" / "evidence_binding_alignment_v1"),
    )
    return parser


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _float(value: Any) -> float:
    try:
        out = float(value)
    except Exception:
        return float("nan")
    return out if math.isfinite(out) else float("nan")


def _safe(value: float) -> float | str:
    return value if math.isfinite(value) else "N/A"


def _mean(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return float(statistics.mean(finite)) if finite else float("nan")


def _median(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return float(statistics.median(finite)) if finite else float("nan")


def _correction_alignment(*, baseline_error: float, candidate_error: float, transformation_magnitude: float) -> float:
    """Cosine of baseline->target and baseline->candidate correction directions."""
    if not all(math.isfinite(v) for v in [baseline_error, candidate_error, transformation_magnitude]):
        return float("nan")
    if baseline_error <= EPS or transformation_magnitude <= EPS:
        return float("nan")
    value = (baseline_error * baseline_error + transformation_magnitude * transformation_magnitude - candidate_error * candidate_error) / (
        2.0 * baseline_error * transformation_magnitude
    )
    return max(-1.0, min(1.0, float(value)))


def build_alignment_rows(sample_profile_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in _read_csv(sample_profile_root / "sample_metric_profiles.csv"):
        case = str(row.get("case", ""))
        if case not in SUPPORTED_CASES:
            continue
        baseline_error = _float(row.get("baseline_error"))
        candidate_error = _float(row.get("reference_error"))
        transformation = _float(row.get("transformation_magnitude"))
        alignment = _correction_alignment(
            baseline_error=baseline_error,
            candidate_error=candidate_error,
            transformation_magnitude=transformation,
        )
        if not math.isfinite(alignment):
            status = "undefined_zero_baseline_or_zero_transformation"
        elif alignment > 0.25:
            status = "reference_directed"
        elif alignment < -0.25:
            status = "reference_opposed"
        else:
            status = "weak_or_orthogonal"
        out = {
            "scientific_modeling_class": row.get("scientific_modeling_class", ""),
            "case": case,
            "behavior_cell": row.get("behavior_cell", ""),
            "prompt_family_id": row.get("prompt_family_id", ""),
            "condition_source": row.get("condition_source", ""),
            "sample_id": row.get("sample_id", ""),
            "index": row.get("index", ""),
            "correction_alignment": _safe(alignment),
            "alignment_status": status,
            "baseline_error": _safe(baseline_error),
            "candidate_error": _safe(candidate_error),
            "transformation_magnitude": _safe(transformation),
            "normalized_modeling_gain": row.get("normalized_modeling_gain", "N/A"),
            "unsupported_change_without_gain": row.get("unsupported_change_without_gain", "N/A"),
            "claim_scope": row.get("claim_scope", ""),
            "definition": "cosine_between_baseline_to_reference_and_baseline_to_candidate",
        }
        rows.append(out)
    return rows


def _group(rows: list[dict[str, Any]], keys: list[str]) -> dict[tuple[str, ...], list[dict[str, Any]]]:
    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(tuple(str(row.get(key, "")) for key in keys), []).append(row)
    return grouped


def _summary(rows: list[dict[str, Any]], keys: list[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for key, items in sorted(_group(rows, keys).items()):
        alignments = [_float(row.get("correction_alignment")) for row in items]
        gains = [_float(row.get("normalized_modeling_gain")) for row in items]
        risks = [_float(row.get("unsupported_change_without_gain")) for row in items]
        statuses = [str(row.get("alignment_status", "")) for row in items]
        target: dict[str, Any] = {name: value for name, value in zip(keys, key)}
        target["count"] = len(items)
        target["mean_correction_alignment"] = _safe(_mean(alignments))
        target["median_correction_alignment"] = _safe(_median(alignments))
        target["reference_directed_rate"] = _safe(_mean([1.0 if status == "reference_directed" else 0.0 for status in statuses]))
        target["reference_opposed_rate"] = _safe(_mean([1.0 if status == "reference_opposed" else 0.0 for status in statuses]))
        target["mean_normalized_modeling_gain"] = _safe(_mean(gains))
        target["mean_unsupported_change_without_gain"] = _safe(_mean(risks))
        out.append(target)
    return out


def _report(rows: list[dict[str, Any]], cell_summary: list[dict[str, Any]], case_summary: list[dict[str, Any]]) -> str:
    lines = [
        "# Evidence Binding Alignment v1",
        "",
        "This audit tests a reference-directed transformation view of Evidence Binding for cases where baseline, candidate and reference live in a comparable field/image space.",
        "",
        "The alignment is computed from the triangle of distances among baseline, candidate and reference:",
        "",
        "```text",
        "correction_alignment =",
        "  (baseline_error^2 + transformation_magnitude^2 - candidate_error^2)",
        "  / (2 * baseline_error * transformation_magnitude)",
        "```",
        "",
        "It approximates whether the candidate transformation points from the baseline toward the sealed reference. Positive alignment is directionally reference-supported; negative alignment is reference-opposed. This is not a replacement for Modeling Gain or Unsupported Transformation Risk because a directionally aligned change can still be too large, too small or scientifically unsupported.",
        "",
        "OpenFWI is intentionally excluded: its condition and output are different modalities, so Evidence Binding needs a forward-consistency or measurement-use metric rather than this same-space alignment.",
        "",
        "## Case Summary",
        "",
        "| Case | Rows | Mean alignment | Reference-directed rate | Reference-opposed rate |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in case_summary:
        lines.append(
            f"| `{row['case']}` | {row['count']} | {row['mean_correction_alignment']} | {row['reference_directed_rate']} | {row['reference_opposed_rate']} |"
        )
    lines.extend(
        [
            "",
            "## Reading",
            "",
            "- CT FBP anti-enhancement and condition-faithful cells show strong positive alignment and positive Modeling Gain.",
            "- Reaction-diffusion generated forecasts can be less reference-opposed than identity while still failing Modeling Gain, showing why alignment, gain and risk must remain separate.",
            "- Sleipner alignment is weakly positive under an imperfect-reference gate and should be treated as a supporting diagnostic, not a hard truth signal.",
        ]
    )
    return "\n".join(lines) + "\n"


def build_evidence_binding_alignment_audit(*, sample_profile_root: Path, output_root: Path) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    rows = build_alignment_rows(sample_profile_root)
    cell_summary = _summary(rows, ["scientific_modeling_class", "case", "behavior_cell", "prompt_family_id", "condition_source"])
    case_summary = _summary(rows, ["scientific_modeling_class", "case"])
    write_csv(output_root / "evidence_binding_alignment_rows.csv", rows)
    write_csv(output_root / "evidence_binding_alignment_by_cell.csv", cell_summary)
    write_csv(output_root / "evidence_binding_alignment_by_case.csv", case_summary)
    (output_root / "README.md").write_text(_report(rows, cell_summary, case_summary), encoding="utf-8")
    payload = {
        "schema": "runtime_v4.evidence_binding_alignment.v1",
        "created_at_utc": utc_now(),
        "sample_profile_root": str(sample_profile_root),
        "output_root": str(output_root),
        "row_count": len(rows),
        "behavior_cell_count": len(cell_summary),
        "case_count": len(case_summary),
        "excluded_case": "openfwi_velocity_inversion",
        "exclusion_reason": "dual-modal inversion needs forward-consistency or measurement-use evidence binding, not same-space correction alignment",
        "files": {
            "rows": str(output_root / "evidence_binding_alignment_rows.csv"),
            "by_cell": str(output_root / "evidence_binding_alignment_by_cell.csv"),
            "by_case": str(output_root / "evidence_binding_alignment_by_case.csv"),
            "report": str(output_root / "README.md"),
        },
    }
    write_json(output_root / "evidence_binding_alignment.json", payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = build_evidence_binding_alignment_audit(
        sample_profile_root=Path(args.sample_profile_root).expanduser().resolve(),
        output_root=Path(args.output_root).expanduser().resolve(),
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
