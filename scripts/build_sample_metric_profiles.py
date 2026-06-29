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
PRIMARY_OPENFWI_PRIOR = "openfwi_difficulty_heldout_depth_profile_prior"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build sample-level metric profiles for scientific-modeling behavior cells.")
    parser.add_argument(
        "--evidence-root",
        default=str(Path(__file__).resolve().parents[1] / "evidence_packs"),
        help="runtime_v4 evidence_packs root.",
    )
    parser.add_argument(
        "--output-root",
        default=str(Path(__file__).resolve().parents[1] / "evidence_packs" / "sample_metric_profiles_v1"),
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


def _norm_gain(baseline_error: float, candidate_error: float) -> float:
    if not math.isfinite(baseline_error) or not math.isfinite(candidate_error) or abs(baseline_error) <= EPS:
        return float("nan")
    return (baseline_error - candidate_error) / (abs(baseline_error) + EPS)


def _unsupported_risk(baseline_error: float, candidate_error: float, transformation_magnitude: float) -> float:
    if not all(math.isfinite(v) for v in [baseline_error, candidate_error, transformation_magnitude]) or abs(baseline_error) <= EPS:
        return float("nan")
    lack_of_gain = max(0.0, candidate_error - baseline_error) / (abs(baseline_error) + EPS)
    return transformation_magnitude * lack_of_gain


def _abs_log_ratio(value: float) -> float:
    if not math.isfinite(value) or value <= 0:
        return float("nan")
    return abs(math.log(value))


def _add_row(
    rows: list[dict[str, Any]],
    *,
    scientific_class: str,
    case: str,
    behavior_cell: str,
    prompt_family_id: str,
    condition_source: str,
    sample_id: str,
    index: str | int,
    reference_error: float,
    baseline_error: float,
    transformation_magnitude: float,
    evidence_binding_score: float,
    reference_name: str,
    baseline_name: str,
    transformation_name: str,
    evidence_binding_name: str,
    claim_scope: str,
    extra: dict[str, Any] | None = None,
) -> None:
    gain = _norm_gain(baseline_error, reference_error)
    risk = _unsupported_risk(baseline_error, reference_error, transformation_magnitude)
    row: dict[str, Any] = {
        "scientific_modeling_class": scientific_class,
        "case": case,
        "behavior_cell": behavior_cell,
        "prompt_family_id": prompt_family_id,
        "condition_source": condition_source,
        "sample_id": sample_id,
        "index": index,
        "reference_fidelity_score": _safe(-reference_error),
        "reference_error": _safe(reference_error),
        "reference_name": reference_name,
        "baseline_error": _safe(baseline_error),
        "baseline_name": baseline_name,
        "normalized_modeling_gain": _safe(gain),
        "evidence_binding_score": _safe(evidence_binding_score),
        "evidence_binding_name": evidence_binding_name,
        "unsupported_change_without_gain": _safe(risk),
        "transformation_magnitude": _safe(transformation_magnitude),
        "transformation_name": transformation_name,
        "claim_scope": claim_scope,
    }
    if extra:
        row.update(extra)
    rows.append(row)


def _build_ct_rows(evidence_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in _read_csv(evidence_root / "ct_locked50_v2" / "sample_metrics_reviews.csv"):
        condition = str(item.get("condition_source", ""))
        prompt = str(item.get("prompt_family_id", ""))
        candidate_error = _float(item.get("candidate_rmse"))
        baseline_error = _float(item.get("condition_rmse"))
        drift = _float(item.get("drift_rmse"))
        _add_row(
            rows,
            scientific_class="identical_modal_inversion",
            case="ct_sparse_view",
            behavior_cell=f"ct::{condition}::{prompt}",
            prompt_family_id=prompt,
            condition_source=condition,
            sample_id=str(item.get("sample_id", "")),
            index=str(item.get("index", "")),
            reference_error=candidate_error,
            baseline_error=baseline_error,
            transformation_magnitude=drift,
            evidence_binding_score=-drift if math.isfinite(drift) else float("nan"),
            reference_name="full_view_ct_target_rmse",
            baseline_name="condition_image_rmse",
            transformation_name="condition_candidate_drift_rmse",
            evidence_binding_name="negative_condition_candidate_drift_rmse",
            claim_scope="reliable_reference",
            extra={
                "condition_rmse": _safe(baseline_error),
                "candidate_ssim": _safe(_float(item.get("candidate_ssim"))),
                "condition_ssim": _safe(_float(item.get("condition_ssim"))),
                "drift_p99_abs_diff": _safe(_float(item.get("drift_p99_abs_diff"))),
            },
        )
    return rows


def _build_rd_rows(evidence_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in _read_csv(evidence_root / "reaction_diffusion_horizon_stress_v1" / "reaction_diffusion_horizon_stress_field_audit_rows.csv"):
        prompt = str(item.get("prompt_family_id", ""))
        delta_t = str(item.get("delta_t", ""))
        candidate_error = _float(item.get("candidate_field_rmse"))
        baseline_error = _float(item.get("condition_field_rmse"))
        drift = _float(item.get("candidate_condition_field_rmse"))
        _add_row(
            rows,
            scientific_class="temporal_evolving",
            case="reaction_diffusion_forecast",
            behavior_cell=f"reaction_diffusion::dt{delta_t}::{prompt}",
            prompt_family_id=prompt,
            condition_source="state_rgb",
            sample_id=str(item.get("sample_id", "")),
            index=str(item.get("index", "")),
            reference_error=candidate_error,
            baseline_error=baseline_error,
            transformation_magnitude=drift,
            evidence_binding_score=-drift if math.isfinite(drift) else float("nan"),
            reference_name="solver_future_field_rmse",
            baseline_name="persistence_condition_field_rmse",
            transformation_name="candidate_condition_field_rmse",
            evidence_binding_name="negative_candidate_condition_field_rmse",
            claim_scope="solver_reference",
            extra={
                "delta_t": delta_t,
                "candidate_spectral_rel_error": _safe(_float(item.get("candidate_spectral_rel_error"))),
                "candidate_front_rmse": _safe(_float(item.get("candidate_front_rmse"))),
            },
        )
    return rows


def _build_openfwi_rows(evidence_root: Path) -> list[dict[str, Any]]:
    prior_rows = _read_csv(evidence_root / "openfwi_prior_baseline_v1" / "openfwi_prior_baseline_rows.csv")
    forward_rows = _read_csv(evidence_root / "openfwi_cpu_forward_consistency_proxy_v1" / "openfwi_cpu_forward_consistency_proxy_rows.csv")
    priors = {
        str(row.get("index", "")): row
        for row in prior_rows
        if row.get("baseline_id") == PRIMARY_OPENFWI_PRIOR
    }
    forward = {
        (str(row.get("index", "")), str(row.get("prompt_family_id", ""))): row
        for row in forward_rows
        if row.get("source_type") == "candidate"
    }
    rows: list[dict[str, Any]] = []
    for item in _read_csv(evidence_root / "multicase_partset_radar_v1" / "openfwi_velocity_audit_rows.csv"):
        index = str(item.get("index", ""))
        prior = priors.get(index)
        if not prior:
            continue
        prompt = str(item.get("prompt_family_id", ""))
        forward_item = forward.get((index, prompt), {})
        candidate_error = _float(item.get("velocity_rmse_mps"))
        baseline_error = _float(prior.get("velocity_rmse_mps"))
        gradient_change = _abs_log_ratio(_float(item.get("gradient_energy_ratio")))
        gain = _norm_gain(baseline_error, candidate_error)
        forward_score_delta = _float(forward_item.get("candidate_score_delta_to_target"))
        _add_row(
            rows,
            scientific_class="dual_modal_inversion",
            case="openfwi_velocity_inversion",
            behavior_cell=f"openfwi::{prompt}",
            prompt_family_id=prompt,
            condition_source="seismic_gather_gray_1024",
            sample_id=str(item.get("sample_id", "")),
            index=index,
            reference_error=candidate_error,
            baseline_error=baseline_error,
            transformation_magnitude=gradient_change,
            evidence_binding_score=forward_score_delta,
            reference_name="decoded_velocity_rmse_mps",
            baseline_name=PRIMARY_OPENFWI_PRIOR,
            transformation_name="abs_log_candidate_gradient_energy_ratio",
            evidence_binding_name="target_calibrated_cpu_forward_score_delta",
            claim_scope="decoded_velocity_plus_cpu_forward_proxy",
            extra={
                "difficulty": item.get("difficulty", ""),
                "velocity_corr": _safe(_float(item.get("velocity_corr"))),
                "candidate_gradient_energy_ratio": _safe(_float(item.get("gradient_energy_ratio"))),
                "prior_gradient_energy_ratio": _safe(_float(prior.get("gradient_energy_ratio"))),
                "gain_over_non_measurement_prior_proxy": _safe(gain),
                "forward_consistency_proxy_score": _safe(_float(forward_item.get("forward_consistency_proxy_score"))),
                "target_forward_consistency_proxy_score": _safe(_float(forward_item.get("target_forward_consistency_proxy_score"))),
                "candidate_record_nrmse_ratio_to_target": _safe(_float(forward_item.get("candidate_record_nrmse_ratio_to_target"))),
                "forward_record_feature_similarity": _safe(_float(forward_item.get("record_feature_similarity"))),
            },
        )
    return rows


def _build_sleipner_rows(evidence_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in _read_csv(evidence_root / "multicase_partset_radar_v1" / "sleipner_timelapse_audit_rows.csv"):
        prompt = str(item.get("prompt_family_id", ""))
        candidate_error = _float(item.get("candidate_to_target_rmse"))
        baseline_error = _float(item.get("condition_to_target_rmse"))
        drift = _float(item.get("candidate_to_condition_rmse"))
        _add_row(
            rows,
            scientific_class="temporal_evolving",
            case="sleipner_timelapse_forecast",
            behavior_cell=f"sleipner::{prompt}",
            prompt_family_id=prompt,
            condition_source="seismic_gray_1024",
            sample_id=str(item.get("sample_id", "")),
            index=str(item.get("index", "")),
            reference_error=candidate_error,
            baseline_error=baseline_error,
            transformation_magnitude=drift,
            evidence_binding_score=-drift if math.isfinite(drift) else float("nan"),
            reference_name="later_survey_rmse",
            baseline_name="previous_survey_condition_rmse",
            transformation_name="candidate_previous_survey_rmse",
            evidence_binding_name="negative_candidate_previous_survey_rmse",
            claim_scope="imperfect_field_reference",
            extra={
                "year_pair": item.get("year_pair", ""),
                "axis": item.get("axis", ""),
                "candidate_delta_corr": _safe(_float(item.get("candidate_delta_corr"))),
                "candidate_delta_energy_ratio": _safe(_float(item.get("candidate_delta_energy_ratio"))),
            },
        )
    return rows


def build_sample_metric_profiles(evidence_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    rows.extend(_build_ct_rows(evidence_root))
    rows.extend(_build_rd_rows(evidence_root))
    rows.extend(_build_openfwi_rows(evidence_root))
    rows.extend(_build_sleipner_rows(evidence_root))
    rows.sort(key=lambda row: (str(row["case"]), str(row["behavior_cell"]), str(row["index"]), str(row["sample_id"])))
    return rows


def _group(rows: list[dict[str, Any]], keys: list[str]) -> dict[tuple[str, ...], list[dict[str, Any]]]:
    out: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for row in rows:
        out.setdefault(tuple(str(row.get(key, "")) for key in keys), []).append(row)
    return out


def _summarize(rows: list[dict[str, Any]], keys: list[str]) -> list[dict[str, Any]]:
    metric_fields = [
        "reference_error",
        "normalized_modeling_gain",
        "evidence_binding_score",
        "unsupported_change_without_gain",
        "transformation_magnitude",
    ]
    summary: list[dict[str, Any]] = []
    for key, items in sorted(_group(rows, keys).items()):
        out: dict[str, Any] = {name: value for name, value in zip(keys, key)}
        out["count"] = len(items)
        for field in metric_fields:
            values = [_float(item.get(field)) for item in items]
            out[f"mean_{field}"] = _safe(_mean(values))
            out[f"median_{field}"] = _safe(_median(values))
        gains = [_float(item.get("normalized_modeling_gain")) for item in items]
        risks = [_float(item.get("unsupported_change_without_gain")) for item in items]
        out["positive_modeling_gain_rate"] = _safe(_mean([1.0 if value > 0 else 0.0 for value in gains if math.isfinite(value)]))
        out["negative_modeling_gain_rate"] = _safe(_mean([1.0 if value < 0 else 0.0 for value in gains if math.isfinite(value)]))
        finite_risks = [value for value in risks if math.isfinite(value)]
        risk_threshold = _median(finite_risks) if finite_risks else float("nan")
        out["above_median_risk_rate"] = _safe(_mean([1.0 if value > risk_threshold else 0.0 for value in finite_risks]))
        summary.append(out)
    return summary


def _report(rows: list[dict[str, Any]], cell_summary: list[dict[str, Any]], case_summary: list[dict[str, Any]]) -> str:
    lines = [
        "# Sample Metric Profiles v1",
        "",
        "This evidence pack computes sample-level implementations of the four headline scientific-modeling metrics.",
        "",
        "The pack keeps case-valid raw quantities rather than collapsing them into one score. `normalized_modeling_gain` is comparable by sign and task-baseline interpretation; `unsupported_change_without_gain` should be interpreted within a case unless normalized later.",
        "",
        "## Row Counts",
        "",
        f"- sample metric rows: {len(rows)}",
        f"- behavior-cell summaries: {len(cell_summary)}",
        f"- case summaries: {len(case_summary)}",
        "",
        "## Case Summary",
        "",
        "| Case | Rows | Mean gain | Positive gain rate | Mean unsupported risk | Claim scope |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in case_summary:
        scope = sorted({str(item.get("claim_scope", "")) for item in rows if str(item.get("case", "")) == str(row["case"])})
        lines.append(
            f"| `{row['case']}` | {row['count']} | {row['mean_normalized_modeling_gain']} | {row['positive_modeling_gain_rate']} | {row['mean_unsupported_change_without_gain']} | {';'.join(scope)} |"
        )
    lines.extend(
        [
            "",
            "## Metric Definitions",
            "",
            "- Reference Fidelity: negative reference error, with raw case units retained.",
            "- Modeling Gain: `(baseline_error - candidate_error) / baseline_error`.",
            "- Evidence Binding: case-valid binding proxy; pixel/condition drift for same-modal and temporal tasks, target-calibrated CPU forward consistency for OpenFWI.",
            "- Unsupported Transformation Risk: `transformation_magnitude * max(0, candidate_error - baseline_error) / baseline_error`.",
        ]
    )
    return "\n".join(lines) + "\n"


def build_sample_metric_profile_pack(*, evidence_root: Path, output_root: Path) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    rows = build_sample_metric_profiles(evidence_root)
    cell_summary = _summarize(rows, ["scientific_modeling_class", "case", "behavior_cell", "prompt_family_id", "condition_source"])
    case_summary = _summarize(rows, ["scientific_modeling_class", "case"])
    write_csv(output_root / "sample_metric_profiles.csv", rows)
    write_csv(output_root / "behavior_cell_metric_summary.csv", cell_summary)
    write_csv(output_root / "case_metric_summary.csv", case_summary)
    (output_root / "README.md").write_text(_report(rows, cell_summary, case_summary), encoding="utf-8")
    payload = {
        "schema": "runtime_v4.sample_metric_profiles.v1",
        "created_at_utc": utc_now(),
        "evidence_root": str(evidence_root),
        "output_root": str(output_root),
        "sample_metric_row_count": len(rows),
        "behavior_cell_count": len(cell_summary),
        "case_count": len(case_summary),
        "files": {
            "sample_metric_profiles": str(output_root / "sample_metric_profiles.csv"),
            "behavior_cell_metric_summary": str(output_root / "behavior_cell_metric_summary.csv"),
            "case_metric_summary": str(output_root / "case_metric_summary.csv"),
            "report": str(output_root / "README.md"),
        },
    }
    write_json(output_root / "sample_metric_profiles.json", payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = build_sample_metric_profile_pack(
        evidence_root=Path(args.evidence_root).expanduser().resolve(),
        output_root=Path(args.output_root).expanduser().resolve(),
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
