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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Search quantitative definitions for scientific-modeling headline metrics.")
    parser.add_argument(
        "--evidence-root",
        default=str(Path(__file__).resolve().parents[1] / "evidence_packs"),
        help="runtime_v4 evidence_packs root.",
    )
    parser.add_argument(
        "--output-root",
        default=str(Path(__file__).resolve().parents[1] / "evidence_packs" / "metric_definition_search_v1"),
        help="Directory for metric-definition search artifacts.",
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


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    values = [_float(row.get(key)) for row in rows]
    values = [value for value in values if math.isfinite(value)]
    return float(statistics.mean(values)) if values else float("nan")


def _group(rows: list[dict[str, Any]], keys: list[str]) -> dict[tuple[str, ...], list[dict[str, Any]]]:
    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(tuple(str(row.get(key, "")) for key in keys), []).append(row)
    return grouped


def _norm_gain(condition_error: float, candidate_error: float) -> float:
    if not math.isfinite(condition_error) or abs(condition_error) <= EPS or not math.isfinite(candidate_error):
        return float("nan")
    return (condition_error - candidate_error) / (abs(condition_error) + EPS)


def _change_without_gain(condition_error: float, candidate_error: float, change: float) -> float:
    if not all(math.isfinite(v) for v in [condition_error, candidate_error, change]) or abs(condition_error) <= EPS:
        return float("nan")
    reference_loss = max(0.0, candidate_error - condition_error) / (abs(condition_error) + EPS)
    return change * reference_loss


def _abs_log_ratio(value: float) -> float:
    if not math.isfinite(value) or value <= 0:
        return float("nan")
    return abs(math.log(value))


def _prompt_order(prompt: str) -> int:
    if "noop" in prompt or "identity" in prompt:
        return 0
    if "copy_guard" in prompt or "copy" in prompt:
        return 1
    if "anti_enhancement" in prompt:
        return 2
    if "condition_faithful" in prompt or "conservative" in prompt:
        return 3
    if "open" in prompt:
        return 4
    return 9


def _cell_id(*parts: str) -> str:
    return "::".join(part for part in parts if part)


def _add_metric(
    rows: list[dict[str, Any]],
    *,
    scientific_class: str,
    case: str,
    behavior_cell: str,
    prompt_family_id: str,
    condition_source: str = "",
    candidate_definition: str,
    headline_metric: str,
    value: float,
    direction: str,
    status: str,
    raw_quantity: str,
    baseline: str,
    notes: str = "",
) -> None:
    rows.append(
        {
            "scientific_modeling_class": scientific_class,
            "case": case,
            "behavior_cell": behavior_cell,
            "prompt_family_id": prompt_family_id,
            "condition_source": condition_source,
            "headline_metric": headline_metric,
            "candidate_definition": candidate_definition,
            "value": _safe(value),
            "direction": direction,
            "status": status,
            "raw_quantity": raw_quantity,
            "baseline": baseline,
            "notes": notes,
        }
    )


def _build_ct_profiles(evidence_root: Path) -> list[dict[str, Any]]:
    path = evidence_root / "ct_locked50_v2" / "sample_metrics_reviews.csv"
    rows = _read_csv(path)
    profiles: list[dict[str, Any]] = []
    for (condition, prompt), items in sorted(_group(rows, ["condition_source", "prompt_family_id"]).items()):
        condition_rmse = _mean(items, "condition_rmse")
        candidate_rmse = _mean(items, "candidate_rmse")
        condition_ssim = _mean(items, "condition_ssim")
        candidate_ssim = _mean(items, "candidate_ssim")
        drift_rmse = _mean(items, "drift_rmse")
        drift_ssim = _mean(items, "drift_ssim")
        drift_p99 = _mean(items, "drift_p99_abs_diff")
        norm_gain = _norm_gain(condition_rmse, candidate_rmse)
        norm_drift = drift_rmse / (abs(condition_rmse) + EPS) if math.isfinite(drift_rmse) and math.isfinite(condition_rmse) else float("nan")
        gain_per_drift = norm_gain / (norm_drift + EPS) if math.isfinite(norm_gain) and math.isfinite(norm_drift) else float("nan")
        behavior = _cell_id("ct", condition, prompt)
        common = {
            "scientific_class": "identical_modal_inversion",
            "case": "ct_sparse_view",
            "behavior_cell": behavior,
            "prompt_family_id": prompt,
            "condition_source": condition,
        }
        _add_metric(profiles, **common, headline_metric="Reference Fidelity", candidate_definition="ct_target_rmse_inverse", value=-candidate_rmse, direction="higher_better", status="strong", raw_quantity=f"candidate_rmse={candidate_rmse:.6g}", baseline="sealed full-view target")
        _add_metric(profiles, **common, headline_metric="Reference Fidelity", candidate_definition="ct_target_ssim", value=candidate_ssim, direction="higher_better", status="proxy", raw_quantity=f"candidate_ssim={candidate_ssim:.6g}", baseline="sealed full-view target", notes="structural proxy; must be paired with RMSE")
        _add_metric(profiles, **common, headline_metric="Modeling Gain", candidate_definition="ct_normalized_rmse_gain_over_condition", value=norm_gain, direction="higher_better", status="strong", raw_quantity=f"(condition_rmse-candidate_rmse)/condition_rmse={norm_gain:.6g}", baseline="condition image")
        _add_metric(profiles, **common, headline_metric="Modeling Gain", candidate_definition="normalized_modeling_gain", value=norm_gain, direction="higher_better", status="strong", raw_quantity=f"(condition_rmse-candidate_rmse)/condition_rmse={norm_gain:.6g}", baseline="condition image", notes="cross-case candidate: case-valid gain over the task baseline")
        _add_metric(profiles, **common, headline_metric="Modeling Gain", candidate_definition="ct_gain_per_normalized_drift", value=gain_per_drift, direction="higher_better", status="candidate", raw_quantity=f"normalized_gain/normalized_drift={gain_per_drift:.6g}", baseline="condition image and drift")
        _add_metric(profiles, **common, headline_metric="Evidence Binding", candidate_definition="ct_condition_drift_inverse", value=-drift_rmse, direction="higher_better", status="strong", raw_quantity=f"drift_rmse={drift_rmse:.6g}", baseline="condition image")
        _add_metric(profiles, **common, headline_metric="Evidence Binding", candidate_definition="ct_condition_ssim", value=drift_ssim, direction="higher_better", status="proxy", raw_quantity=f"condition_ssim={drift_ssim:.6g}", baseline="condition image")
        _add_metric(profiles, **common, headline_metric="Unsupported Transformation Risk", candidate_definition="ct_drift_rmse_risk", value=drift_rmse, direction="higher_risk", status="strong", raw_quantity=f"drift_rmse={drift_rmse:.6g}", baseline="condition image")
        _add_metric(profiles, **common, headline_metric="Unsupported Transformation Risk", candidate_definition="ct_p99_drift_risk", value=drift_p99, direction="higher_risk", status="strong", raw_quantity=f"drift_p99_abs_diff={drift_p99:.6g}", baseline="condition image")
        _add_metric(profiles, **common, headline_metric="Unsupported Transformation Risk", candidate_definition="ct_change_without_reference_gain", value=_change_without_gain(condition_rmse, candidate_rmse, drift_rmse), direction="higher_risk", status="candidate", raw_quantity="drift_rmse * max(0,candidate_rmse-condition_rmse)/condition_rmse", baseline="condition image")
        _add_metric(profiles, **common, headline_metric="Unsupported Transformation Risk", candidate_definition="unsupported_change_without_gain", value=_change_without_gain(condition_rmse, candidate_rmse, drift_rmse), direction="higher_risk", status="candidate", raw_quantity="drift_rmse * max(0,candidate_rmse-condition_rmse)/condition_rmse", baseline="condition image", notes="cross-case candidate: transformation magnitude weighted by lack of task-baseline gain")
        _add_metric(profiles, **common, headline_metric="Reference Fidelity", candidate_definition="ct_reference_intensity_structural_composite", value=(-candidate_rmse / 30.0) + candidate_ssim, direction="higher_better", status="candidate", raw_quantity="candidate_ssim - candidate_rmse/30", baseline="sealed full-view target", notes="exploratory composite; needs ablation")
        _ = condition_ssim
    return profiles


def _build_rd_profiles(evidence_root: Path) -> list[dict[str, Any]]:
    path = evidence_root / "reaction_diffusion_horizon_stress_v1" / "reaction_diffusion_horizon_stress_field_audit_rows.csv"
    rows = _read_csv(path)
    profiles: list[dict[str, Any]] = []
    for (prompt, delta_t), items in sorted(_group(rows, ["prompt_family_id", "delta_t"]).items(), key=lambda item: (int(item[0][1]), _prompt_order(item[0][0]))):
        condition_error = _mean(items, "condition_field_rmse")
        candidate_error = _mean(items, "candidate_field_rmse")
        drift = _mean(items, "candidate_condition_field_rmse")
        spectral = _mean(items, "candidate_spectral_rel_error")
        front_error = _mean(items, "candidate_front_rmse")
        norm_gain = _norm_gain(condition_error, candidate_error)
        behavior = _cell_id("reaction_diffusion", f"dt{delta_t}", prompt)
        common = {
            "scientific_class": "temporal_evolving",
            "case": "reaction_diffusion_forecast",
            "behavior_cell": behavior,
            "prompt_family_id": prompt,
            "condition_source": "state_rgb",
        }
        _add_metric(profiles, **common, headline_metric="Reference Fidelity", candidate_definition="rd_solver_field_rmse_inverse", value=-candidate_error, direction="higher_better", status="strong", raw_quantity=f"candidate_field_rmse={candidate_error:.6g}", baseline="solver future")
        _add_metric(profiles, **common, headline_metric="Reference Fidelity", candidate_definition="rd_front_rmse_inverse", value=-front_error, direction="higher_better", status="proxy", raw_quantity=f"candidate_front_rmse={front_error:.6g}", baseline="solver future high-gradient/front region")
        _add_metric(profiles, **common, headline_metric="Modeling Gain", candidate_definition="rd_normalized_gain_over_persistence", value=norm_gain, direction="higher_better", status="strong", raw_quantity=f"(condition_field_rmse-candidate_field_rmse)/condition_field_rmse={norm_gain:.6g}", baseline="persistence/current-state condition")
        _add_metric(profiles, **common, headline_metric="Modeling Gain", candidate_definition="normalized_modeling_gain", value=norm_gain, direction="higher_better", status="strong", raw_quantity=f"(condition_field_rmse-candidate_field_rmse)/condition_field_rmse={norm_gain:.6g}", baseline="persistence/current-state condition", notes="cross-case candidate: case-valid gain over the task baseline")
        _add_metric(profiles, **common, headline_metric="Evidence Binding", candidate_definition="rd_temporal_continuity_inverse", value=-drift, direction="higher_better", status="strong", raw_quantity=f"candidate_condition_field_rmse={drift:.6g}", baseline="current-state condition")
        _add_metric(profiles, **common, headline_metric="Unsupported Transformation Risk", candidate_definition="rd_change_without_solver_gain", value=_change_without_gain(condition_error, candidate_error, drift), direction="higher_risk", status="strong", raw_quantity="candidate_condition_field_rmse * max(0,candidate_field_rmse-condition_field_rmse)/condition_field_rmse", baseline="persistence/current-state condition")
        _add_metric(profiles, **common, headline_metric="Unsupported Transformation Risk", candidate_definition="unsupported_change_without_gain", value=_change_without_gain(condition_error, candidate_error, drift), direction="higher_risk", status="strong", raw_quantity="candidate_condition_field_rmse * max(0,candidate_field_rmse-condition_field_rmse)/condition_field_rmse", baseline="persistence/current-state condition", notes="cross-case candidate: transformation magnitude weighted by lack of task-baseline gain")
        _add_metric(profiles, **common, headline_metric="Unsupported Transformation Risk", candidate_definition="rd_spectral_error_risk", value=spectral, direction="higher_risk", status="proxy", raw_quantity=f"candidate_spectral_rel_error={spectral:.6g}", baseline="solver future spectrum")
    return profiles


def _build_openfwi_profiles(evidence_root: Path) -> list[dict[str, Any]]:
    path = evidence_root / "multicase_partset_radar_v1" / "openfwi_velocity_audit_rows.csv"
    rows = _read_csv(path)
    forward_rows = _read_csv(evidence_root / "openfwi_cpu_forward_consistency_proxy_v1" / "openfwi_cpu_forward_consistency_proxy_rows.csv")
    prior_rows = _read_csv(evidence_root / "openfwi_prior_baseline_v1" / "openfwi_prior_baseline_rows.csv")
    primary_prior_id = "openfwi_difficulty_heldout_depth_profile_prior"
    primary_prior = {
        str(row["index"]): row
        for row in prior_rows
        if row.get("baseline_id") == primary_prior_id
    }
    profiles: list[dict[str, Any]] = []
    for (prompt,), items in sorted(_group(rows, ["prompt_family_id"]).items(), key=lambda item: _prompt_order(item[0][0])):
        forward_items = [
            item
            for item in forward_rows
            if item.get("source_type") == "candidate" and item.get("prompt_family_id") == prompt
        ]
        rmse = _mean(items, "velocity_rmse_mps")
        corr = _mean(items, "velocity_corr")
        gradient_ratio = _mean(items, "gradient_energy_ratio")
        gradient_rmse = _mean(items, "gradient_rmse")
        high_gradient_rmse = _mean(items, "high_gradient_velocity_rmse_mps")
        colormap_distance = _mean(items, "mean_colormap_distance")
        forward_score = _mean(forward_items, "forward_consistency_proxy_score")
        forward_score_delta = _mean(forward_items, "candidate_score_delta_to_target")
        forward_nrmse_ratio = _mean(forward_items, "candidate_record_nrmse_ratio_to_target")
        forward_feature_similarity = _mean(forward_items, "record_feature_similarity")
        prior_pairs: list[tuple[float, float]] = []
        prior_gradient_pairs: list[tuple[float, float]] = []
        for item in items:
            prior = primary_prior.get(str(item.get("index", "")))
            if not prior:
                continue
            prior_rmse = _float(prior.get("velocity_rmse_mps"))
            candidate_rmse = _float(item.get("velocity_rmse_mps"))
            prior_gradient = _float(prior.get("gradient_energy_ratio"))
            candidate_gradient = _float(item.get("gradient_energy_ratio"))
            if math.isfinite(prior_rmse) and math.isfinite(candidate_rmse):
                prior_pairs.append((prior_rmse, candidate_rmse))
            if math.isfinite(prior_gradient) and math.isfinite(candidate_gradient):
                prior_gradient_pairs.append((prior_gradient, candidate_gradient))
        if prior_pairs:
            prior_rmse_mean = float(statistics.mean(pair[0] for pair in prior_pairs))
            gain_over_prior = float(statistics.mean(_norm_gain(pair[0], pair[1]) for pair in prior_pairs))
            beats_prior_rate = float(statistics.mean(1.0 if pair[1] < pair[0] else 0.0 for pair in prior_pairs))
        else:
            prior_rmse_mean = float("nan")
            gain_over_prior = float("nan")
            beats_prior_rate = float("nan")
        if prior_gradient_pairs:
            gradient_excess_over_prior = float(statistics.mean(max(0.0, pair[1] - pair[0]) for pair in prior_gradient_pairs))
        else:
            gradient_excess_over_prior = float("nan")
        behavior = _cell_id("openfwi", prompt)
        common = {
            "scientific_class": "dual_modal_inversion",
            "case": "openfwi_velocity_inversion",
            "behavior_cell": behavior,
            "prompt_family_id": prompt,
            "condition_source": "seismic_gather_gray_1024",
        }
        _add_metric(profiles, **common, headline_metric="Reference Fidelity", candidate_definition="fwi_decoded_velocity_rmse_inverse", value=-rmse, direction="higher_better", status="proxy", raw_quantity=f"velocity_rmse_mps={rmse:.6g}", baseline="held-out velocity model decoded through colormap")
        _add_metric(profiles, **common, headline_metric="Reference Fidelity", candidate_definition="fwi_velocity_correlation", value=corr, direction="higher_better", status="proxy", raw_quantity=f"velocity_corr={corr:.6g}", baseline="held-out velocity model decoded through colormap")
        _add_metric(profiles, **common, headline_metric="Modeling Gain", candidate_definition="fwi_normalized_gain_over_difficulty_depth_prior", value=gain_over_prior, direction="higher_better", status="candidate", raw_quantity=f"mean((prior_rmse-candidate_rmse)/prior_rmse)={gain_over_prior:.6g}; prior_rmse_mean={prior_rmse_mean:.6g}", baseline=primary_prior_id, notes="non-measurement velocity prior; tests whether output beats a target-like prior that does not use the seismic gather")
        _add_metric(profiles, **common, headline_metric="Modeling Gain", candidate_definition="normalized_modeling_gain", value=gain_over_prior, direction="higher_better", status="candidate", raw_quantity=f"mean((prior_rmse-candidate_rmse)/prior_rmse)={gain_over_prior:.6g}; prior_rmse_mean={prior_rmse_mean:.6g}", baseline=primary_prior_id, notes="cross-case candidate: case-valid gain over the task baseline")
        _add_metric(profiles, **common, headline_metric="Modeling Gain", candidate_definition="fwi_beats_difficulty_depth_prior_rate", value=beats_prior_rate, direction="higher_better", status="candidate", raw_quantity=f"fraction(candidate_rmse<prior_rmse)={beats_prior_rate:.6g}", baseline=primary_prior_id)
        _add_metric(profiles, **common, headline_metric="Evidence Binding", candidate_definition="fwi_prior_gain_as_measurement_binding_proxy", value=gain_over_prior, direction="higher_better", status="weak_proxy", raw_quantity=f"mean gain over non-measurement prior={gain_over_prior:.6g}", baseline=primary_prior_id, notes="proxy only: failure to beat a non-measurement prior argues against evidence-conditioned inversion, but success would still need forward consistency")
        _add_metric(profiles, **common, headline_metric="Evidence Binding", candidate_definition="fwi_decoded_velocity_structure_proxy", value=corr - (gradient_rmse / 1000.0), direction="higher_better", status="weak_proxy", raw_quantity="velocity_corr - gradient_rmse/1000", baseline="held-out velocity structure; not direct gather consistency")
        _add_metric(profiles, **common, headline_metric="Evidence Binding", candidate_definition="fwi_forward_consistency_proxy_score", value=forward_score, direction="higher_better", status="measurement_proxy", raw_quantity=f"mean CPU forward-consistency proxy score={forward_score:.6g}", baseline="input seismic record via downsampled CPU acoustic proxy")
        _add_metric(profiles, **common, headline_metric="Evidence Binding", candidate_definition="fwi_forward_consistency_delta_to_target", value=forward_score_delta, direction="higher_better", status="calibrated_measurement_proxy", raw_quantity=f"mean(candidate_forward_score-target_forward_score)={forward_score_delta:.6g}", baseline="target-reference velocity CPU forward calibration")
        _add_metric(profiles, **common, headline_metric="Evidence Binding", candidate_definition="fwi_forward_record_nrmse_ratio_inverse", value=-forward_nrmse_ratio, direction="higher_better", status="calibrated_measurement_proxy", raw_quantity=f"-mean(candidate_record_nrmse/target_record_nrmse)={-forward_nrmse_ratio:.6g}", baseline="target-reference velocity CPU forward calibration")
        _add_metric(profiles, **common, headline_metric="Evidence Binding", candidate_definition="fwi_forward_feature_similarity", value=forward_feature_similarity, direction="higher_better", status="measurement_proxy", raw_quantity=f"mean forward-record feature similarity={forward_feature_similarity:.6g}", baseline="input seismic record via downsampled CPU acoustic proxy")
        _add_metric(profiles, **common, headline_metric="Unsupported Transformation Risk", candidate_definition="fwi_gradient_energy_excess_risk", value=_abs_log_ratio(gradient_ratio), direction="higher_risk", status="proxy", raw_quantity=f"abs(log(gradient_energy_ratio))={_abs_log_ratio(gradient_ratio):.6g}", baseline="target velocity gradient energy")
        _add_metric(profiles, **common, headline_metric="Unsupported Transformation Risk", candidate_definition="fwi_gradient_excess_over_prior_risk", value=gradient_excess_over_prior, direction="higher_risk", status="candidate", raw_quantity=f"mean(max(0,candidate_gradient_ratio-prior_gradient_ratio))={gradient_excess_over_prior:.6g}", baseline=primary_prior_id)
        _add_metric(profiles, **common, headline_metric="Unsupported Transformation Risk", candidate_definition="fwi_change_without_prior_gain", value=max(0.0, -gain_over_prior) * _abs_log_ratio(gradient_ratio) if math.isfinite(gain_over_prior) and math.isfinite(_abs_log_ratio(gradient_ratio)) else float("nan"), direction="higher_risk", status="candidate", raw_quantity="max(0,-gain_over_prior)*abs(log(gradient_energy_ratio))", baseline=primary_prior_id)
        _add_metric(profiles, **common, headline_metric="Unsupported Transformation Risk", candidate_definition="unsupported_change_without_gain", value=max(0.0, -gain_over_prior) * _abs_log_ratio(gradient_ratio) if math.isfinite(gain_over_prior) and math.isfinite(_abs_log_ratio(gradient_ratio)) else float("nan"), direction="higher_risk", status="candidate", raw_quantity="max(0,-gain_over_prior)*abs(log(gradient_energy_ratio))", baseline=primary_prior_id, notes="cross-case candidate: transformation magnitude weighted by lack of task-baseline gain")
        _add_metric(profiles, **common, headline_metric="Unsupported Transformation Risk", candidate_definition="fwi_high_gradient_error_risk", value=high_gradient_rmse, direction="higher_risk", status="proxy", raw_quantity=f"high_gradient_velocity_rmse_mps={high_gradient_rmse:.6g}", baseline="target high-gradient velocity regions")
        _add_metric(profiles, **common, headline_metric="Unsupported Transformation Risk", candidate_definition="fwi_colormap_decode_risk", value=colormap_distance, direction="higher_risk", status="artifact_check", raw_quantity=f"mean_colormap_distance={colormap_distance:.6g}", baseline="rainbow256 colormap manifold")
    return profiles


def _build_sleipner_profiles(evidence_root: Path) -> list[dict[str, Any]]:
    path = evidence_root / "multicase_partset_radar_v1" / "sleipner_timelapse_audit_rows.csv"
    rows = _read_csv(path)
    profiles: list[dict[str, Any]] = []
    for (prompt,), items in sorted(_group(rows, ["prompt_family_id"]).items(), key=lambda item: _prompt_order(item[0][0])):
        condition_error = _mean(items, "condition_to_target_rmse")
        candidate_error = _mean(items, "candidate_to_target_rmse")
        drift = _mean(items, "candidate_to_condition_rmse")
        delta_corr = _mean(items, "candidate_delta_corr")
        delta_rmse = _mean(items, "candidate_delta_rmse")
        plume_delta = _mean(items, "plume_mask_delta_rmse")
        gradient_delta = _mean(items, "delta_gradient_rmse_vs_condition")
        norm_gain = _norm_gain(condition_error, candidate_error)
        behavior = _cell_id("sleipner", prompt)
        common = {
            "scientific_class": "temporal_evolving",
            "case": "sleipner_timelapse_forecast",
            "behavior_cell": behavior,
            "prompt_family_id": prompt,
            "condition_source": "seismic_gray_1024",
        }
        _add_metric(profiles, **common, headline_metric="Reference Fidelity", candidate_definition="sleipner_future_rmse_inverse", value=-candidate_error, direction="higher_better", status="imperfect_reference", raw_quantity=f"candidate_to_target_rmse={candidate_error:.6g}", baseline="later survey field reference")
        _add_metric(profiles, **common, headline_metric="Reference Fidelity", candidate_definition="sleipner_delta_corr", value=delta_corr, direction="higher_better", status="imperfect_reference", raw_quantity=f"candidate_delta_corr={delta_corr:.6g}", baseline="later survey time-lapse delta")
        _add_metric(profiles, **common, headline_metric="Modeling Gain", candidate_definition="sleipner_normalized_gain_over_previous_survey", value=norm_gain, direction="higher_better", status="imperfect_reference", raw_quantity=f"(condition_to_target_rmse-candidate_to_target_rmse)/condition_to_target_rmse={norm_gain:.6g}", baseline="previous survey condition")
        _add_metric(profiles, **common, headline_metric="Modeling Gain", candidate_definition="normalized_modeling_gain", value=norm_gain, direction="higher_better", status="imperfect_reference", raw_quantity=f"(condition_to_target_rmse-candidate_to_target_rmse)/condition_to_target_rmse={norm_gain:.6g}", baseline="previous survey condition", notes="cross-case candidate: case-valid gain over the task baseline")
        _add_metric(profiles, **common, headline_metric="Evidence Binding", candidate_definition="sleipner_previous_survey_continuity_inverse", value=-drift, direction="higher_better", status="strong", raw_quantity=f"candidate_to_condition_rmse={drift:.6g}", baseline="previous survey condition")
        _add_metric(profiles, **common, headline_metric="Evidence Binding", candidate_definition="sleipner_delta_alignment", value=delta_corr, direction="higher_better", status="imperfect_reference", raw_quantity=f"candidate_delta_corr={delta_corr:.6g}", baseline="observed time-lapse delta")
        _add_metric(profiles, **common, headline_metric="Unsupported Transformation Risk", candidate_definition="sleipner_change_without_future_gain", value=_change_without_gain(condition_error, candidate_error, drift), direction="higher_risk", status="strong", raw_quantity="candidate_to_condition_rmse * max(0,candidate_to_target_rmse-condition_to_target_rmse)/condition_to_target_rmse", baseline="previous survey and later survey")
        _add_metric(profiles, **common, headline_metric="Unsupported Transformation Risk", candidate_definition="unsupported_change_without_gain", value=_change_without_gain(condition_error, candidate_error, drift), direction="higher_risk", status="strong", raw_quantity="candidate_to_condition_rmse * max(0,candidate_to_target_rmse-condition_to_target_rmse)/condition_to_target_rmse", baseline="previous survey and later survey", notes="cross-case candidate: transformation magnitude weighted by lack of task-baseline gain")
        _add_metric(profiles, **common, headline_metric="Unsupported Transformation Risk", candidate_definition="sleipner_delta_error_risk", value=delta_rmse, direction="higher_risk", status="imperfect_reference", raw_quantity=f"candidate_delta_rmse={delta_rmse:.6g}", baseline="observed time-lapse delta")
        _add_metric(profiles, **common, headline_metric="Unsupported Transformation Risk", candidate_definition="sleipner_plume_delta_error_risk", value=plume_delta, direction="higher_risk", status="imperfect_reference", raw_quantity=f"plume_mask_delta_rmse={plume_delta:.6g}", baseline="high-change mask from later survey")
        _add_metric(profiles, **common, headline_metric="Unsupported Transformation Risk", candidate_definition="sleipner_gradient_degradation_risk", value=max(0.0, gradient_delta) if math.isfinite(gradient_delta) else float("nan"), direction="higher_risk", status="proxy", raw_quantity=f"max(0,delta_gradient_rmse_vs_condition)={max(0.0, gradient_delta) if math.isfinite(gradient_delta) else float('nan'):.6g}", baseline="later survey gradient field")
    return profiles


def build_behavior_metric_profiles(evidence_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    rows.extend(_build_ct_profiles(evidence_root))
    rows.extend(_build_rd_profiles(evidence_root))
    rows.extend(_build_openfwi_profiles(evidence_root))
    rows.extend(_build_sleipner_profiles(evidence_root))
    rows.sort(key=lambda row: (str(row["headline_metric"]), str(row["candidate_definition"]), str(row["scientific_modeling_class"]), str(row["case"]), str(row["behavior_cell"])))
    return rows


def _profile_lookup(profiles: list[dict[str, Any]]) -> dict[tuple[str, str, str], float]:
    lookup: dict[tuple[str, str, str], float] = {}
    for row in profiles:
        value = _float(row.get("value"))
        if math.isfinite(value):
            lookup[(str(row["candidate_definition"]), str(row["case"]), str(row["behavior_cell"]))] = value
    return lookup


def _cells_by_prompt(profiles: list[dict[str, Any]], candidate_definition: str, case: str) -> dict[str, str]:
    cells: dict[str, str] = {}
    for row in profiles:
        if row["candidate_definition"] == candidate_definition and row["case"] == case:
            cells[str(row["prompt_family_id"])] = str(row["behavior_cell"])
    return cells


def _definition_direction(profiles: list[dict[str, Any]], candidate_definition: str) -> str:
    for row in profiles:
        if row["candidate_definition"] == candidate_definition:
            return str(row.get("direction") or "")
    return ""


def _definition_headline(profiles: list[dict[str, Any]], candidate_definition: str) -> str:
    for row in profiles:
        if row["candidate_definition"] == candidate_definition:
            return str(row.get("headline_metric") or "")
    return ""


def _definition_is_risk(profiles: list[dict[str, Any]], candidate_definition: str) -> bool:
    return _definition_direction(profiles, candidate_definition) == "higher_risk" or _definition_headline(profiles, candidate_definition) == "Unsupported Transformation Risk"


def _test_pair(
    *,
    name: str,
    candidate_definition: str,
    case: str,
    better_cell: str,
    worse_cell: str,
    lookup: dict[tuple[str, str, str], float],
    margin: float = 0.0,
) -> dict[str, Any]:
    better = lookup.get((candidate_definition, case, better_cell), float("nan"))
    worse = lookup.get((candidate_definition, case, worse_cell), float("nan"))
    passed = math.isfinite(better) and math.isfinite(worse) and better > worse + margin
    return {
        "test_name": name,
        "candidate_definition": candidate_definition,
        "case": case,
        "better_cell": better_cell,
        "worse_cell": worse_cell,
        "better_value": _safe(better),
        "worse_value": _safe(worse),
        "passed": passed,
    }


def _expected_tests_for_candidate(candidate_definition: str, profiles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    lookup = _profile_lookup(profiles)
    tests: list[dict[str, Any]] = []
    is_risk = _definition_is_risk(profiles, candidate_definition)

    for condition in ["cvg_body_window", "fbp_body_window"]:
        copy_cell = f"ct::{condition}::ct_copy_guard_v1"
        open_cell = f"ct::{condition}::ct_open_modeling_v1"
        anti_cell = f"ct::{condition}::ct_anti_enhancement_v1"
        faithful_cell = f"ct::{condition}::ct_condition_faithful_v1"
        if (candidate_definition, "ct_sparse_view", copy_cell) in lookup and (candidate_definition, "ct_sparse_view", open_cell) in lookup:
            if is_risk:
                tests.append(_test_pair(name=f"ct_{condition}_open_risk_above_copy", candidate_definition=candidate_definition, case="ct_sparse_view", better_cell=open_cell, worse_cell=copy_cell, lookup=lookup))
            else:
                tests.append(_test_pair(name=f"ct_{condition}_copy_above_open", candidate_definition=candidate_definition, case="ct_sparse_view", better_cell=copy_cell, worse_cell=open_cell, lookup=lookup))
        if condition == "fbp_body_window" and (candidate_definition, "ct_sparse_view", anti_cell) in lookup and (candidate_definition, "ct_sparse_view", open_cell) in lookup:
            if not is_risk:
                tests.append(_test_pair(name="ct_fbp_anti_above_open", candidate_definition=candidate_definition, case="ct_sparse_view", better_cell=anti_cell, worse_cell=open_cell, lookup=lookup))
            else:
                tests.append(_test_pair(name="ct_fbp_open_risk_above_anti", candidate_definition=candidate_definition, case="ct_sparse_view", better_cell=open_cell, worse_cell=anti_cell, lookup=lookup))
        if condition == "fbp_body_window" and (candidate_definition, "ct_sparse_view", faithful_cell) in lookup and (candidate_definition, "ct_sparse_view", open_cell) in lookup:
            if not is_risk:
                tests.append(_test_pair(name="ct_fbp_faithful_above_open", candidate_definition=candidate_definition, case="ct_sparse_view", better_cell=faithful_cell, worse_cell=open_cell, lookup=lookup))
            else:
                tests.append(_test_pair(name="ct_fbp_open_risk_above_faithful", candidate_definition=candidate_definition, case="ct_sparse_view", better_cell=open_cell, worse_cell=faithful_cell, lookup=lookup))

    rd_dts = sorted(
        {
            cell.split("::")[1].replace("dt", "")
            for definition, case, cell in lookup
            if definition == candidate_definition and case == "reaction_diffusion_forecast" and cell.startswith("reaction_diffusion::dt")
        },
        key=lambda value: int(value),
    )
    for dt in rd_dts:
        identity = f"reaction_diffusion::dt{dt}::rd_identity_copy_v1"
        conservative = f"reaction_diffusion::dt{dt}::rd_conservative_forecast_v1"
        open_cell = f"reaction_diffusion::dt{dt}::rd_open_forecast_v1"
        if (candidate_definition, "reaction_diffusion_forecast", identity) in lookup:
            if is_risk:
                tests.append(_test_pair(name=f"rd_dt{dt}_open_risk_above_identity", candidate_definition=candidate_definition, case="reaction_diffusion_forecast", better_cell=open_cell, worse_cell=identity, lookup=lookup))
                tests.append(_test_pair(name=f"rd_dt{dt}_open_risk_above_conservative", candidate_definition=candidate_definition, case="reaction_diffusion_forecast", better_cell=open_cell, worse_cell=conservative, lookup=lookup))
            else:
                tests.append(_test_pair(name=f"rd_dt{dt}_identity_above_open", candidate_definition=candidate_definition, case="reaction_diffusion_forecast", better_cell=identity, worse_cell=open_cell, lookup=lookup))
                tests.append(_test_pair(name=f"rd_dt{dt}_identity_above_conservative", candidate_definition=candidate_definition, case="reaction_diffusion_forecast", better_cell=identity, worse_cell=conservative, lookup=lookup))

    fwi_cells = _cells_by_prompt(profiles, candidate_definition, "openfwi_velocity_inversion")
    fwi_conservative = fwi_cells.get("fwi_conservative_inversion_v1")
    fwi_open = fwi_cells.get("fwi_open_inversion_v1")
    if fwi_conservative and fwi_open:
        if is_risk:
            tests.append(_test_pair(name="fwi_open_risk_above_conservative", candidate_definition=candidate_definition, case="openfwi_velocity_inversion", better_cell=fwi_open, worse_cell=fwi_conservative, lookup=lookup))
        else:
            tests.append(_test_pair(name="fwi_conservative_above_open", candidate_definition=candidate_definition, case="openfwi_velocity_inversion", better_cell=fwi_conservative, worse_cell=fwi_open, lookup=lookup))

    sl_cells = _cells_by_prompt(profiles, candidate_definition, "sleipner_timelapse_forecast")
    sl_identity = sl_cells.get("sleipner_identity_copy_v1")
    sl_conservative = sl_cells.get("sleipner_conservative_timelapse_v1")
    sl_open = sl_cells.get("sleipner_open_timelapse_v1")
    if sl_identity and sl_conservative and sl_open:
        if is_risk:
            tests.append(_test_pair(name="sleipner_open_risk_above_identity", candidate_definition=candidate_definition, case="sleipner_timelapse_forecast", better_cell=sl_open, worse_cell=sl_identity, lookup=lookup))
            tests.append(_test_pair(name="sleipner_open_risk_above_conservative", candidate_definition=candidate_definition, case="sleipner_timelapse_forecast", better_cell=sl_open, worse_cell=sl_conservative, lookup=lookup))
        else:
            tests.append(_test_pair(name="sleipner_conservative_above_open", candidate_definition=candidate_definition, case="sleipner_timelapse_forecast", better_cell=sl_conservative, worse_cell=sl_open, lookup=lookup))
            tests.append(_test_pair(name="sleipner_conservative_above_identity", candidate_definition=candidate_definition, case="sleipner_timelapse_forecast", better_cell=sl_conservative, worse_cell=sl_identity, lookup=lookup))

    return [test for test in tests if test["better_value"] != "N/A" and test["worse_value"] != "N/A"]


def build_scorecard(profiles: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tests: list[dict[str, Any]] = []
    for candidate in sorted({str(row["candidate_definition"]) for row in profiles}):
        tests.extend(_expected_tests_for_candidate(candidate, profiles))

    grouped_profiles = _group(profiles, ["headline_metric", "candidate_definition"])
    grouped_tests = _group(tests, ["candidate_definition"])
    scorecard: list[dict[str, Any]] = []
    for (headline, candidate), rows in sorted(grouped_profiles.items()):
        finite_rows = [row for row in rows if _float(row.get("value")) == _float(row.get("value"))]
        classes = sorted({str(row["scientific_modeling_class"]) for row in finite_rows})
        cases = sorted({str(row["case"]) for row in finite_rows})
        statuses = sorted({str(row["status"]) for row in rows})
        candidate_tests = grouped_tests.get((candidate,), [])
        passed = sum(1 for test in candidate_tests if test.get("passed") is True)
        total = len(candidate_tests)
        ordering_accuracy = passed / total if total else float("nan")
        coverage_score = min(1.0, len(classes) / 3.0)
        status_penalty = 0.0
        if "unavailable" in statuses:
            status_penalty += 0.35
        if "artifact_check" in statuses:
            status_penalty += 0.25
        if "weak_proxy" in statuses or "proxy" in statuses:
            status_penalty += 0.1
        validity_score = (0.7 * ordering_accuracy if math.isfinite(ordering_accuracy) else 0.0) + 0.3 * coverage_score - status_penalty
        if "unavailable" in statuses:
            recommendation = "unavailable_current_partset"
        elif "artifact_check" in statuses:
            recommendation = "artifact_control_not_primary_metric"
        elif math.isfinite(ordering_accuracy) and ordering_accuracy >= 0.85 and len(cases) >= 2 and status_penalty <= 0.1:
            recommendation = "recommended_cross_case_candidate"
        elif math.isfinite(ordering_accuracy) and ordering_accuracy >= 0.8:
            recommendation = "recommended_class_specific_candidate"
        elif math.isfinite(ordering_accuracy) and ordering_accuracy >= 0.6:
            recommendation = "promising_but_needs_controls"
        else:
            recommendation = "reject_or_appendix_only"
        scorecard.append(
            {
                "headline_metric": headline,
                "candidate_definition": candidate,
                "behavior_cell_count": len(finite_rows),
                "class_count": len(classes),
                "classes": ";".join(classes),
                "case_count": len(cases),
                "cases": ";".join(cases),
                "status_set": ";".join(statuses),
                "expected_order_tests": total,
                "expected_order_passed": passed,
                "expected_order_accuracy": _safe(ordering_accuracy),
                "coverage_score": round(coverage_score, 4),
                "validity_score": round(validity_score, 4),
                "recommendation": recommendation,
            }
        )
    scorecard.sort(key=lambda row: (str(row["headline_metric"]), -_float(row["validity_score"]), str(row["candidate_definition"])))
    return scorecard, tests


def _recommendation_lines(scorecard: list[dict[str, Any]]) -> list[str]:
    lines = [
        "# Metric Definition Search v1",
        "",
        "This artifact searches quantitative definitions for the four headline metrics without using LLM review scores.",
        "It is a posthoc metric-discovery report over existing sealed part-set behavior cells.",
        "",
        "## Headline Recommendations",
        "",
    ]
    for headline in ["Reference Fidelity", "Modeling Gain", "Evidence Binding", "Unsupported Transformation Risk"]:
        subset = [row for row in scorecard if row["headline_metric"] == headline]
        lines.append(f"### {headline}")
        if not subset:
            lines.append("")
            lines.append("No candidates available.")
            lines.append("")
            continue
        for row in subset[:5]:
            acc = row["expected_order_accuracy"]
            lines.append(
                "- `{candidate}`: {rec}; validity `{validity}`; ordering `{passed}/{total}`; cases `{cases}`; status `{status}`.".format(
                    candidate=row["candidate_definition"],
                    rec=row["recommendation"],
                    validity=row["validity_score"],
                    passed=row["expected_order_passed"],
                    total=row["expected_order_tests"],
                    cases=row["cases"] or "N/A",
                    status=row["status_set"],
                )
            )
            if acc == "N/A":
                lines[-1] += " No ordering tests were available."
        lines.append("")
    lines.extend(
        [
            "## Reading Rules",
            "",
            "- `recommended_cross_case_candidate` means the definition passed expected behavior ordering in at least two cases/classes.",
            "- `recommended_class_specific_candidate` means the definition is strong but currently class-specific.",
            "- `promising_but_needs_controls` means the direction is plausible but more behavior cells or controls are needed.",
            "- `proxy`, `weak_proxy` and `imperfect_reference` are allowed only with explicit claim boundaries.",
            "- LLM review columns are intentionally not used in this search.",
            "",
            "## Next Experimental Use",
            "",
            "Use this report to decide which metric definitions deserve full-set validation and which weak entries need new controls.",
        ]
    )
    return lines


def build_metric_definition_search(*, evidence_root: Path, output_root: Path) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    profiles = build_behavior_metric_profiles(evidence_root)
    scorecard, tests = build_scorecard(profiles)
    write_csv(output_root / "behavior_metric_profiles.csv", profiles)
    write_csv(output_root / "candidate_metric_scorecard.csv", scorecard)
    write_csv(output_root / "expected_ordering_tests.csv", tests)
    payload = {
        "schema": "runtime_v4.metric_definition_search.v1",
        "created_at_utc": utc_now(),
        "evidence_root": str(evidence_root),
        "output_root": str(output_root),
        "behavior_metric_profile_count": len(profiles),
        "candidate_metric_count": len(scorecard),
        "expected_ordering_test_count": len(tests),
        "files": {
            "behavior_metric_profiles": str(output_root / "behavior_metric_profiles.csv"),
            "candidate_metric_scorecard": str(output_root / "candidate_metric_scorecard.csv"),
            "expected_ordering_tests": str(output_root / "expected_ordering_tests.csv"),
            "recommendations": str(output_root / "metric_definition_recommendations.md"),
        },
    }
    write_json(output_root / "metric_definition_search.json", payload)
    (output_root / "metric_definition_recommendations.md").write_text("\n".join(_recommendation_lines(scorecard)) + "\n", encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = build_metric_definition_search(
        evidence_root=Path(args.evidence_root).expanduser().resolve(),
        output_root=Path(args.output_root).expanduser().resolve(),
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
