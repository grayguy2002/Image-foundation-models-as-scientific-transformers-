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


CONSTRUCTS = [
    "Reference Fidelity",
    "Modeling Gain",
    "Evidence Binding",
    "Unsupported Transformation Risk",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build final part-set metric results and quantitative validity tables.")
    parser.add_argument(
        "--evidence-root",
        default=str(Path(__file__).resolve().parents[1] / "evidence_packs"),
        help="runtime_v4 evidence_packs root.",
    )
    parser.add_argument(
        "--output-root",
        default=str(Path(__file__).resolve().parents[1] / "evidence_packs" / "metric_results_validity_v1"),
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


def _sum_numeric(values: list[Any]) -> float:
    finite = [_float(value) for value in values]
    finite = [value for value in finite if math.isfinite(value)]
    return float(sum(finite)) if finite else float("nan")


def _min_numeric(values: list[Any]) -> float:
    finite = [_float(value) for value in values]
    finite = [value for value in finite if math.isfinite(value)]
    return min(finite) if finite else float("nan")


def _max_numeric(values: list[Any]) -> float:
    finite = [_float(value) for value in values]
    finite = [value for value in finite if math.isfinite(value)]
    return max(finite) if finite else float("nan")


def _pearson(xs: list[float], ys: list[float]) -> float:
    pairs = [(x, y) for x, y in zip(xs, ys) if math.isfinite(x) and math.isfinite(y)]
    if len(pairs) < 2:
        return float("nan")
    x_mean = _mean([x for x, _ in pairs])
    y_mean = _mean([y for _, y in pairs])
    numerator = sum((x - x_mean) * (y - y_mean) for x, y in pairs)
    x_den = math.sqrt(sum((x - x_mean) ** 2 for x, _ in pairs))
    y_den = math.sqrt(sum((y - y_mean) ** 2 for _, y in pairs))
    if x_den <= 1e-12 or y_den <= 1e-12:
        return float("nan")
    return numerator / (x_den * y_den)


def _ranks(values: list[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        rank = (i + j + 2) / 2.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = rank
        i = j + 1
    return ranks


def _spearman(xs: list[float], ys: list[float]) -> float:
    pairs = [(x, y) for x, y in zip(xs, ys) if math.isfinite(x) and math.isfinite(y)]
    if len(pairs) < 2:
        return float("nan")
    return _pearson(_ranks([x for x, _ in pairs]), _ranks([y for _, y in pairs]))


def _selection_lookup(rows: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, str]]:
    return {
        (str(row.get("scientific_modeling_class", "")), str(row.get("construct", ""))): row
        for row in rows
    }


def _alignment_lookup(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    return {str(row.get("behavior_cell", "")): row for row in rows}


def _case_max_risk(summary_rows: list[dict[str, str]]) -> dict[str, float]:
    grouped: dict[str, list[float]] = {}
    for row in summary_rows:
        grouped.setdefault(str(row.get("case", "")), []).append(_float(row.get("mean_unsupported_change_without_gain")))
    return {case: _max_numeric(values) for case, values in grouped.items()}


def _partset_metric_rows(evidence_root: Path) -> list[dict[str, Any]]:
    cell_rows = _read_csv(evidence_root / "sample_metric_profiles_v1" / "behavior_cell_metric_summary.csv")
    selected = _selection_lookup(_read_csv(evidence_root / "regime_metric_selection_v1" / "selected_regime_metrics.csv"))
    alignment = _alignment_lookup(_read_csv(evidence_root / "evidence_binding_alignment_v1" / "evidence_binding_alignment_by_cell.csv"))
    max_risk = _case_max_risk(cell_rows)
    out: list[dict[str, Any]] = []
    for row in cell_rows:
        scientific_class = str(row.get("scientific_modeling_class", ""))
        case = str(row.get("case", ""))
        behavior_cell = str(row.get("behavior_cell", ""))
        reference_error = _float(row.get("mean_reference_error"))
        modeling_gain = _float(row.get("mean_normalized_modeling_gain"))
        unsupported_risk = _float(row.get("mean_unsupported_change_without_gain"))
        risk_max = max_risk.get(case, float("nan"))
        risk_case_normalized = unsupported_risk / risk_max if math.isfinite(unsupported_risk) and math.isfinite(risk_max) and abs(risk_max) > 1e-12 else float("nan")
        align_row = alignment.get(behavior_cell, {})
        if case == "openfwi_velocity_inversion":
            evidence_binding = _float(row.get("mean_evidence_binding_score"))
            evidence_binding_name = "target_calibrated_cpu_forward_score_delta"
            reference_directed_rate: float | str = "N/A"
            reference_opposed_rate: float | str = "N/A"
        else:
            evidence_binding = _float(align_row.get("mean_correction_alignment"))
            evidence_binding_name = "correction_alignment"
            reference_directed_rate = _safe(_float(align_row.get("reference_directed_rate")))
            reference_opposed_rate = _safe(_float(align_row.get("reference_opposed_rate")))
        ref_sel = selected.get((scientific_class, "Reference Fidelity"), {})
        gain_sel = selected.get((scientific_class, "Modeling Gain"), {})
        bind_sel = selected.get((scientific_class, "Evidence Binding"), {})
        risk_sel = selected.get((scientific_class, "Unsupported Transformation Risk"), {})
        out.append(
            {
                "scientific_modeling_class": scientific_class,
                "case": case,
                "behavior_cell": behavior_cell,
                "prompt_family_id": row.get("prompt_family_id", ""),
                "condition_source": row.get("condition_source", ""),
                "sample_count": row.get("count", ""),
                "reference_metric": ref_sel.get("selected_metric", ""),
                "reference_error_mean": _safe(reference_error),
                "reference_fidelity_score": _safe(-reference_error if math.isfinite(reference_error) else float("nan")),
                "modeling_gain_metric": gain_sel.get("selected_metric", ""),
                "modeling_gain_mean": _safe(modeling_gain),
                "modeling_gain_median": row.get("median_normalized_modeling_gain", "N/A"),
                "positive_modeling_gain_rate": row.get("positive_modeling_gain_rate", "N/A"),
                "evidence_binding_metric": bind_sel.get("selected_metric", evidence_binding_name),
                "evidence_binding_score": _safe(evidence_binding),
                "evidence_binding_signal": evidence_binding_name,
                "reference_directed_rate": reference_directed_rate,
                "reference_opposed_rate": reference_opposed_rate,
                "unsupported_risk_metric": risk_sel.get("selected_metric", ""),
                "unsupported_risk_raw_mean": _safe(unsupported_risk),
                "unsupported_risk_case_normalized": _safe(risk_case_normalized),
                "transformation_magnitude_mean": row.get("mean_transformation_magnitude", "N/A"),
                "claim_scope": ";".join(
                    sorted(
                        {
                            value
                            for value in [
                                ref_sel.get("selection_status", ""),
                                gain_sel.get("selection_status", ""),
                                bind_sel.get("selection_status", ""),
                                risk_sel.get("selection_status", ""),
                            ]
                            if value
                        }
                    )
                ),
            }
        )
    return out


def _group(rows: list[dict[str, Any]], key: str) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row.get(key, "")), []).append(row)
    return grouped


def _case_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for case, items in sorted(_group(rows, "case").items()):
        gains = [_float(row.get("modeling_gain_mean")) for row in items]
        risks = [_float(row.get("unsupported_risk_raw_mean")) for row in items]
        binding = [_float(row.get("evidence_binding_score")) for row in items]
        ref_errors = [_float(row.get("reference_error_mean")) for row in items]
        best_gain = max(items, key=lambda row: _float(row.get("modeling_gain_mean")))
        highest_risk = max(items, key=lambda row: _float(row.get("unsupported_risk_case_normalized")))
        out.append(
            {
                "scientific_modeling_class": items[0].get("scientific_modeling_class", ""),
                "case": case,
                "behavior_cell_count": len(items),
                "sample_rows": _sum_numeric([row.get("sample_count") for row in items]),
                "mean_reference_error": _safe(_mean(ref_errors)),
                "mean_modeling_gain": _safe(_mean(gains)),
                "positive_behavior_cell_rate": _safe(_mean([1.0 if value > 0 else 0.0 for value in gains if math.isfinite(value)])),
                "mean_evidence_binding_score": _safe(_mean(binding)),
                "mean_unsupported_risk": _safe(_mean(risks)),
                "best_gain_cell": best_gain.get("behavior_cell", ""),
                "best_gain_value": best_gain.get("modeling_gain_mean", "N/A"),
                "highest_risk_cell": highest_risk.get("behavior_cell", ""),
                "highest_case_normalized_risk": highest_risk.get("unsupported_risk_case_normalized", "N/A"),
            }
        )
    return out


def _metric_value_for_construct(row: dict[str, Any], construct: str) -> float:
    if construct == "Reference Fidelity":
        return _float(row.get("reference_fidelity_score"))
    if construct == "Modeling Gain":
        return _float(row.get("modeling_gain_mean"))
    if construct == "Evidence Binding":
        return _float(row.get("evidence_binding_score"))
    if construct == "Unsupported Transformation Risk":
        return _float(row.get("unsupported_risk_raw_mean"))
    return float("nan")


def _validity_rows(evidence_root: Path, partset_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected_rows = _read_csv(evidence_root / "regime_metric_selection_v1" / "selected_regime_metrics.csv")
    out: list[dict[str, Any]] = []
    for row in selected_rows:
        scientific_class = str(row.get("scientific_modeling_class", ""))
        construct = str(row.get("construct", ""))
        class_rows = [item for item in partset_rows if item.get("scientific_modeling_class") == scientific_class]
        values = [_metric_value_for_construct(item, construct) for item in class_rows]
        expected_tests = _float(row.get("expected_order_tests"))
        expected_passed = _float(row.get("expected_order_passed"))
        expected_accuracy = expected_passed / expected_tests if math.isfinite(expected_tests) and expected_tests > 0 and math.isfinite(expected_passed) else float("nan")
        paired_count = _float(row.get("paired_comparison_count"))
        paired_mean = _float(row.get("paired_pass_rate_mean"))
        paired_min = _float(row.get("paired_pass_rate_min"))
        finite_values = [value for value in values if math.isfinite(value)]
        sensitivity_range = max(finite_values) - min(finite_values) if finite_values else float("nan")
        status = str(row.get("selection_status", ""))
        proxy_penalty = 1.0 if ("proxy" in status or "mixed_reference" in status) else 0.0
        quantitative_checks = [
            math.isfinite(sensitivity_range) and sensitivity_range > 0,
            math.isfinite(expected_accuracy) and expected_accuracy >= 0.75,
            (not math.isfinite(paired_mean)) or paired_mean >= 0.75,
            (not math.isfinite(paired_min)) or paired_min >= 0.70,
        ]
        support_score = sum(1.0 for passed in quantitative_checks if passed) / len(quantitative_checks)
        support_score = max(0.0, support_score - 0.15 * proxy_penalty)
        out.append(
            {
                "scientific_modeling_class": scientific_class,
                "construct": construct,
                "selected_metric": row.get("selected_metric", ""),
                "selection_status": status,
                "supporting_cases": row.get("supporting_cases", ""),
                "behavior_cell_count": len(class_rows),
                "sample_rows": row.get("sample_rows", "N/A"),
                "expected_order_tests": row.get("expected_order_tests", "N/A"),
                "expected_order_accuracy": _safe(expected_accuracy),
                "paired_comparison_count": row.get("paired_comparison_count", "N/A"),
                "paired_pass_rate_mean": row.get("paired_pass_rate_mean", "N/A"),
                "paired_pass_rate_min": row.get("paired_pass_rate_min", "N/A"),
                "behavior_sensitivity_range": _safe(sensitivity_range),
                "construct_support_score": _safe(support_score),
                "quantitative_reading": _validity_reading(status=status, expected_accuracy=expected_accuracy, paired_mean=paired_mean, sensitivity_range=sensitivity_range),
                "main_limitation": row.get("limitations", ""),
            }
        )
    return out


def _validity_reading(*, status: str, expected_accuracy: float, paired_mean: float, sensitivity_range: float) -> str:
    if "proxy" in status:
        return "proxy: quantitatively useful but not final construct validation"
    if not math.isfinite(sensitivity_range) or sensitivity_range <= 0:
        return "weak: no behavior-cell sensitivity"
    if math.isfinite(expected_accuracy) and expected_accuracy < 0.75:
        return "weak: expected behavior ordering is unstable"
    if math.isfinite(paired_mean) and paired_mean < 0.75:
        return "candidate: behavior-cell ordering holds but paired stability is weak"
    if "candidate" in status:
        return "candidate: quantitative support exists but limitations remain"
    return "strong: quantitative support passes current part-set gates"


def _overview_rows(validity_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for construct in CONSTRUCTS:
        rows = [row for row in validity_rows if row.get("construct") == construct]
        expected_tests = _sum_numeric([row.get("expected_order_tests") for row in rows])
        expected_weighted = []
        for row in rows:
            tests = _float(row.get("expected_order_tests"))
            acc = _float(row.get("expected_order_accuracy"))
            if math.isfinite(tests) and math.isfinite(acc):
                expected_weighted.extend([acc] * int(tests))
        paired = [_float(row.get("paired_pass_rate_mean")) for row in rows]
        support = [_float(row.get("construct_support_score")) for row in rows]
        out.append(
            {
                "construct": construct,
                "regime_implementation_count": len(rows),
                "proxy_or_mixed_count": sum(1 for row in rows if "proxy" in str(row.get("selection_status", "")) or "mixed_reference" in str(row.get("selection_status", ""))),
                "expected_order_tests": _safe(expected_tests),
                "expected_order_accuracy_weighted": _safe(_mean(expected_weighted)),
                "paired_pass_rate_mean": _safe(_mean(paired)),
                "paired_pass_rate_min": _safe(_min_numeric(paired)),
                "mean_construct_support_score": _safe(_mean(support)),
            }
        )
    return out


def _correlation_rows(partset_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fields = [
        ("Reference Fidelity", "reference_fidelity_score"),
        ("Modeling Gain", "modeling_gain_mean"),
        ("Evidence Binding", "evidence_binding_score"),
        ("Unsupported Transformation Risk", "unsupported_risk_case_normalized"),
    ]
    groups = {"ALL": partset_rows}
    for case, items in _group(partset_rows, "case").items():
        groups[case] = items
    rows: list[dict[str, Any]] = []
    for group, items in sorted(groups.items()):
        for i, (metric_a, field_a) in enumerate(fields):
            for metric_b, field_b in fields[i + 1 :]:
                xs = [_float(row.get(field_a)) for row in items]
                ys = [_float(row.get(field_b)) for row in items]
                n = sum(1 for x, y in zip(xs, ys) if math.isfinite(x) and math.isfinite(y))
                rows.append(
                    {
                        "group": group,
                        "metric_a": metric_a,
                        "metric_b": metric_b,
                        "n": n,
                        "pearson": _safe(_pearson(xs, ys)),
                        "spearman": _safe(_spearman(xs, ys)),
                    }
                )
    return rows


def _report(
    *,
    partset_rows: list[dict[str, Any]],
    case_rows: list[dict[str, Any]],
    validity_rows: list[dict[str, Any]],
    overview_rows: list[dict[str, Any]],
    correlation_rows: list[dict[str, Any]],
) -> str:
    overview = {row["construct"]: row for row in overview_rows}
    all_gain_risk = next(
        (
            row
            for row in correlation_rows
            if row["group"] == "ALL"
            and row["metric_a"] == "Modeling Gain"
            and row["metric_b"] == "Unsupported Transformation Risk"
        ),
        {},
    )
    lines = [
        "# Metric Results and Validity v1",
        "",
        "This pack is the current final local metric exploration result for the part-set evidence. It reports metric values on all current behavior cells and quantitative validity checks for the selected regime-aware metric implementations.",
        "",
        "## Main Result",
        "",
        "The best current formulation is not a single universal formula. The stable paper-level object is four universal constructs with regime-aware implementations: Reference Fidelity, Modeling Gain, Evidence Binding and Unsupported Transformation Risk.",
        "",
        "Modeling Gain is the strongest shared performance family. Unsupported Transformation Risk is retained as a gain-conditioned failure-severity diagnostic, not as an independent performance score. Evidence Binding is useful in same-space cases through correction alignment and in OpenFWI through target-calibrated CPU forward consistency.",
        "",
        "## Part-Set Case Results",
        "",
        "| Case | Cells | Mean reference error | Mean gain | Positive-cell rate | Mean evidence binding | Mean risk | Best gain cell | Highest risk cell |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in case_rows:
        lines.append(
            f"| `{row['case']}` | {row['behavior_cell_count']} | {row['mean_reference_error']} | {row['mean_modeling_gain']} | {row['positive_behavior_cell_rate']} | {row['mean_evidence_binding_score']} | {row['mean_unsupported_risk']} | `{row['best_gain_cell']}` | `{row['highest_risk_cell']}` |"
        )
    lines.extend(
        [
            "",
            "## Metric Validity Overview",
            "",
            "| Construct | Regime implementations | Proxy/mixed count | Expected-order accuracy | Mean paired pass rate | Mean support score |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for construct in CONSTRUCTS:
        row = overview[construct]
        lines.append(
            f"| {construct} | {row['regime_implementation_count']} | {row['proxy_or_mixed_count']} | {row['expected_order_accuracy_weighted']} | {row['paired_pass_rate_mean']} | {row['mean_construct_support_score']} |"
        )
    lines.extend(
        [
            "",
            "## Non-Redundancy Reading",
            "",
            f"- Modeling Gain vs Unsupported Transformation Risk: Spearman = {all_gain_risk.get('spearman', 'N/A')} across behavior cells. The relation is strongly negative by design because risk is weighted by lack of gain; this supports using risk as a failure-severity diagnostic rather than a separate performance metric.",
            "- Reference Fidelity and Modeling Gain should both remain because gain requires a task baseline, while reference fidelity retains raw scientific error.",
            "- Evidence Binding should remain because it asks whether the transformation is tied to the evidence relation; OpenFWI now uses a measurement-conditioned CPU forward proxy, while its remaining limitation is simulator fidelity.",
            "",
            "## Files",
            "",
            "- `partset_metric_results.csv`: selected metric values for every behavior cell.",
            "- `partset_case_metric_summary.csv`: case-level summary of metric behavior.",
            "- `metric_validity_quantitative.csv`: regime-by-construct validity checks.",
            "- `metric_validity_overview.csv`: construct-level validity summary.",
            "- `metric_nonredundancy_correlations.csv`: behavior-cell correlations among selected constructs.",
        ]
    )
    return "\n".join(lines) + "\n"


def build_metric_results_validity(*, evidence_root: Path, output_root: Path) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    partset_rows = _partset_metric_rows(evidence_root)
    case_rows = _case_summary(partset_rows)
    validity_rows = _validity_rows(evidence_root, partset_rows)
    overview = _overview_rows(validity_rows)
    correlations = _correlation_rows(partset_rows)
    write_csv(output_root / "partset_metric_results.csv", partset_rows)
    write_csv(output_root / "partset_case_metric_summary.csv", case_rows)
    write_csv(output_root / "metric_validity_quantitative.csv", validity_rows)
    write_csv(output_root / "metric_validity_overview.csv", overview)
    write_csv(output_root / "metric_nonredundancy_correlations.csv", correlations)
    (output_root / "README.md").write_text(
        _report(
            partset_rows=partset_rows,
            case_rows=case_rows,
            validity_rows=validity_rows,
            overview_rows=overview,
            correlation_rows=correlations,
        ),
        encoding="utf-8",
    )
    payload = {
        "schema": "runtime_v4.metric_results_validity.v1",
        "created_at_utc": utc_now(),
        "evidence_root": str(evidence_root),
        "output_root": str(output_root),
        "partset_behavior_cell_count": len(partset_rows),
        "case_count": len(case_rows),
        "validity_row_count": len(validity_rows),
        "files": {
            "partset_metric_results": str(output_root / "partset_metric_results.csv"),
            "partset_case_metric_summary": str(output_root / "partset_case_metric_summary.csv"),
            "metric_validity_quantitative": str(output_root / "metric_validity_quantitative.csv"),
            "metric_validity_overview": str(output_root / "metric_validity_overview.csv"),
            "metric_nonredundancy_correlations": str(output_root / "metric_nonredundancy_correlations.csv"),
            "report": str(output_root / "README.md"),
        },
    }
    write_json(output_root / "metric_results_validity.json", payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = build_metric_results_validity(
        evidence_root=Path(args.evidence_root).expanduser().resolve(),
        output_root=Path(args.output_root).expanduser().resolve(),
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
