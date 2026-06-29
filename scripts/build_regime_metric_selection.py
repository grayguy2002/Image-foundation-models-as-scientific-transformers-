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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Select regime-aware metric implementations for scientific modeling constructs.")
    parser.add_argument(
        "--evidence-root",
        default=str(Path(__file__).resolve().parents[1] / "evidence_packs"),
        help="runtime_v4 evidence_packs root.",
    )
    parser.add_argument(
        "--output-root",
        default=str(Path(__file__).resolve().parents[1] / "evidence_packs" / "regime_metric_selection_v1"),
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


def _scorecard_lookup(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    return {str(row.get("candidate_definition", "")): row for row in rows}


def _case_summary_lookup(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    return {str(row.get("case", "")): row for row in rows}


def _stability_lookup(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    return {str(row.get("comparison", "")): row for row in rows}


def _alignment_lookup(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    return {str(row.get("case", "")): row for row in rows}


def _scorecard_values(scorecard: dict[str, dict[str, str]], candidate: str) -> dict[str, Any]:
    row = scorecard.get(candidate, {})
    return {
        "expected_order_tests": row.get("expected_order_tests", "N/A"),
        "expected_order_passed": row.get("expected_order_passed", "N/A"),
        "expected_order_accuracy": row.get("expected_order_accuracy", "N/A"),
        "scorecard_recommendation": row.get("recommendation", "N/A"),
        "status_set": row.get("status_set", "N/A"),
    }


def _stability_summary(stability: dict[str, dict[str, str]], names: list[str]) -> dict[str, Any]:
    rows = [stability[name] for name in names if name in stability]
    pass_rates = [_float(row.get("pass_rate")) for row in rows]
    return {
        "paired_comparison_count": len(rows),
        "paired_pass_rate_mean": _safe(_mean(pass_rates)),
        "paired_pass_rate_min": _safe(min([value for value in pass_rates if math.isfinite(value)], default=float("nan"))),
        "paired_comparisons": ";".join(names),
    }


def _case_stats(case_summary: dict[str, dict[str, str]], cases: list[str]) -> dict[str, Any]:
    rows = [case_summary[case] for case in cases if case in case_summary]
    gains = [_float(row.get("mean_normalized_modeling_gain")) for row in rows]
    positive_rates = [_float(row.get("positive_modeling_gain_rate")) for row in rows]
    risks = [_float(row.get("mean_unsupported_change_without_gain")) for row in rows]
    counts = [int(float(row.get("count", "0") or 0)) for row in rows]
    return {
        "sample_rows": sum(counts),
        "mean_modeling_gain_across_cases": _safe(_mean(gains)),
        "mean_positive_gain_rate": _safe(_mean(positive_rates)),
        "mean_unsupported_risk_across_cases": _safe(_mean(risks)),
    }


def _alignment_stats(alignment_by_case: dict[str, dict[str, str]], cases: list[str]) -> dict[str, Any]:
    rows = [alignment_by_case[case] for case in cases if case in alignment_by_case]
    alignments = [_float(row.get("mean_correction_alignment")) for row in rows]
    directed = [_float(row.get("reference_directed_rate")) for row in rows]
    opposed = [_float(row.get("reference_opposed_rate")) for row in rows]
    return {
        "mean_correction_alignment": _safe(_mean(alignments)),
        "mean_reference_directed_rate": _safe(_mean(directed)),
        "mean_reference_opposed_rate": _safe(_mean(opposed)),
    }


def _selection_row(
    *,
    scorecard: dict[str, dict[str, str]],
    stability: dict[str, dict[str, str]],
    case_summary: dict[str, dict[str, str]],
    alignment_by_case: dict[str, dict[str, str]],
    scientific_class: str,
    construct: str,
    selected_metric: str,
    implementation: str,
    cases: list[str],
    status: str,
    rationale: str,
    limitations: str,
    candidate_definition: str = "",
    stability_comparisons: list[str] | None = None,
    use_alignment: bool = False,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "scientific_modeling_class": scientific_class,
        "construct": construct,
        "selected_metric": selected_metric,
        "candidate_definition": candidate_definition or selected_metric,
        "implementation": implementation,
        "supporting_cases": ";".join(cases),
        "selection_status": status,
        "rationale": rationale,
        "limitations": limitations,
    }
    if candidate_definition:
        row.update(_scorecard_values(scorecard, candidate_definition))
    else:
        row.update(
            {
                "expected_order_tests": "N/A",
                "expected_order_passed": "N/A",
                "expected_order_accuracy": "N/A",
                "scorecard_recommendation": "construct_specific",
                "status_set": status,
            }
        )
    row.update(_case_stats(case_summary, cases))
    row.update(_stability_summary(stability, stability_comparisons or []))
    if use_alignment:
        row.update(_alignment_stats(alignment_by_case, cases))
    else:
        row.update(
            {
                "mean_correction_alignment": "N/A",
                "mean_reference_directed_rate": "N/A",
                "mean_reference_opposed_rate": "N/A",
            }
        )
    return row


def build_selection_rows(evidence_root: Path) -> list[dict[str, Any]]:
    scorecard = _scorecard_lookup(_read_csv(evidence_root / "metric_definition_search_v1" / "candidate_metric_scorecard.csv"))
    stability = _stability_lookup(_read_csv(evidence_root / "metric_stability_audit_v1" / "metric_stability_summary.csv"))
    case_summary = _case_summary_lookup(_read_csv(evidence_root / "sample_metric_profiles_v1" / "case_metric_summary.csv"))
    alignment_by_case = _alignment_lookup(_read_csv(evidence_root / "evidence_binding_alignment_v1" / "evidence_binding_alignment_by_case.csv"))
    rows: list[dict[str, Any]] = []

    rows.extend(
        [
            _selection_row(
                scorecard=scorecard,
                stability=stability,
                case_summary=case_summary,
                alignment_by_case=alignment_by_case,
                scientific_class="identical_modal_inversion",
                construct="Reference Fidelity",
                selected_metric="target_rmse_with_structural_secondary",
                candidate_definition="ct_target_rmse_inverse",
                implementation="primary: target RMSE/PSNR against sealed same-modality target; secondary: SSIM and local masks",
                cases=["ct_sparse_view"],
                status="primary_strong",
                rationale="same-modality reliable reference makes target RMSE the cleanest scientific-fidelity anchor; SSIM alone is appendix/secondary",
                limitations="not clinical validity; local masks still needed for region-specific claims",
            ),
            _selection_row(
                scorecard=scorecard,
                stability=stability,
                case_summary=case_summary,
                alignment_by_case=alignment_by_case,
                scientific_class="identical_modal_inversion",
                construct="Modeling Gain",
                selected_metric="normalized_gain_over_condition",
                candidate_definition="ct_normalized_rmse_gain_over_condition",
                implementation="(condition RMSE - candidate RMSE) / condition RMSE",
                cases=["ct_sparse_view"],
                status="primary_strong",
                rationale="directly tests whether reconstruction improves over the degraded condition baseline",
                limitations="must be paired with locality and evidence-binding diagnostics",
                stability_comparisons=["ct_cvg_copy_beats_open", "ct_fbp_anti_beats_open", "ct_fbp_faithful_beats_open"],
            ),
            _selection_row(
                scorecard=scorecard,
                stability=stability,
                case_summary=case_summary,
                alignment_by_case=alignment_by_case,
                scientific_class="identical_modal_inversion",
                construct="Evidence Binding",
                selected_metric="correction_alignment_with_drift_guard",
                implementation="primary: correction alignment; guard: bounded condition-candidate drift and p99 drift",
                cases=["ct_sparse_view"],
                status="primary_candidate",
                rationale="alignment asks whether the edit moves from condition toward target, while drift prevents arbitrary large transformations",
                limitations="requires comparable condition/candidate/reference space; not a clinical correctness metric",
                use_alignment=True,
            ),
            _selection_row(
                scorecard=scorecard,
                stability=stability,
                case_summary=case_summary,
                alignment_by_case=alignment_by_case,
                scientific_class="identical_modal_inversion",
                construct="Unsupported Transformation Risk",
                selected_metric="condition_drift_weighted_by_lack_of_gain",
                candidate_definition="ct_change_without_reference_gain",
                implementation="condition-candidate drift RMSE multiplied by positive loss over condition baseline",
                cases=["ct_sparse_view"],
                status="primary_candidate",
                rationale="separates useful artifact removal from large edits that do not improve scientific fidelity",
                limitations="FBP anti-vs-open risk is only moderately stable at sample level; report paired stability",
                stability_comparisons=["ct_cvg_open_has_higher_risk_than_copy", "ct_fbp_open_has_higher_risk_than_anti"],
            ),
        ]
    )

    rows.extend(
        [
            _selection_row(
                scorecard=scorecard,
                stability=stability,
                case_summary=case_summary,
                alignment_by_case=alignment_by_case,
                scientific_class="dual_modal_inversion",
                construct="Reference Fidelity",
                selected_metric="decoded_physical_field_error",
                candidate_definition="fwi_decoded_velocity_rmse_inverse",
                implementation="decode generated colormap to velocity field, then compute velocity RMSE against held-out velocity model",
                cases=["openfwi_velocity_inversion"],
                status="primary_proxy",
                rationale="output and reference are velocity fields; decoded velocity RMSE is the current physical-field proxy",
                limitations="colormap decoding is a proxy; future work should add generated-velocity forward seismic consistency",
            ),
            _selection_row(
                scorecard=scorecard,
                stability=stability,
                case_summary=case_summary,
                alignment_by_case=alignment_by_case,
                scientific_class="dual_modal_inversion",
                construct="Modeling Gain",
                selected_metric="normalized_gain_over_non_measurement_prior",
                candidate_definition="fwi_normalized_gain_over_difficulty_depth_prior",
                implementation="(difficulty-heldout depth-prior RMSE - candidate velocity RMSE) / prior RMSE",
                cases=["openfwi_velocity_inversion"],
                status="primary_candidate",
                rationale="tests whether output beats a velocity-like prior that does not use the seismic gather",
                limitations="negative result argues against inversion, but positive result would still require forward consistency",
                stability_comparisons=["fwi_conservative_beats_open_gain"],
            ),
            _selection_row(
                scorecard=scorecard,
                stability=stability,
                case_summary=case_summary,
                alignment_by_case=alignment_by_case,
                scientific_class="dual_modal_inversion",
                construct="Evidence Binding",
                selected_metric="target_calibrated_cpu_forward_consistency",
                candidate_definition="fwi_forward_consistency_delta_to_target",
                implementation="generated velocity is propagated through a downsampled CPU acoustic proxy and compared with the input seismic gather; reported as candidate score minus target-reference calibration score",
                cases=["openfwi_velocity_inversion"],
                status="primary_measurement_proxy",
                rationale="pixel preservation is invalid in cross-modal inversion; target-calibrated forward consistency directly tests whether the generated velocity is compatible with the measured seismic record",
                limitations="local CPU proxy is downsampled and not CUDA-equivalent; retain target calibration and avoid claiming full wave-equation equivalence",
                stability_comparisons=["fwi_conservative_beats_open_forward_binding"],
            ),
            _selection_row(
                scorecard=scorecard,
                stability=stability,
                case_summary=case_summary,
                alignment_by_case=alignment_by_case,
                scientific_class="dual_modal_inversion",
                construct="Unsupported Transformation Risk",
                selected_metric="gradient_overgeneration_weighted_by_lack_of_prior_gain",
                candidate_definition="fwi_change_without_prior_gain",
                implementation="abs log gradient-energy deviation multiplied by lack of gain over non-measurement prior",
                cases=["openfwi_velocity_inversion"],
                status="primary_candidate",
                rationale="captures target-like but unsupported velocity structure when it does not improve over prior",
                limitations="gradient energy is a proxy for geologic structure; forward consistency would strengthen it",
                stability_comparisons=["fwi_open_has_higher_risk"],
            ),
        ]
    )

    rows.extend(
        [
            _selection_row(
                scorecard=scorecard,
                stability=stability,
                case_summary=case_summary,
                alignment_by_case=alignment_by_case,
                scientific_class="temporal_evolving",
                construct="Reference Fidelity",
                selected_metric="future_state_error_with_reference_gate",
                candidate_definition="rd_solver_field_rmse_inverse",
                implementation="RD: solver-future field RMSE; Sleipner: later-survey RMSE/delta under imperfect-reference gate",
                cases=["reaction_diffusion_forecast", "sleipner_timelapse_forecast"],
                status="primary_mixed_reference",
                rationale="temporal tasks require comparison to future state, with claim strength determined by reference reliability",
                limitations="RD is solver-reliable; Sleipner is informative but imperfect",
            ),
            _selection_row(
                scorecard=scorecard,
                stability=stability,
                case_summary=case_summary,
                alignment_by_case=alignment_by_case,
                scientific_class="temporal_evolving",
                construct="Modeling Gain",
                selected_metric="normalized_gain_over_persistence_or_previous_state",
                candidate_definition="normalized_modeling_gain",
                implementation="RD: gain over persistence/current state; Sleipner: gain over previous survey",
                cases=["reaction_diffusion_forecast", "sleipner_timelapse_forecast"],
                status="primary_strong",
                rationale="generated future should beat the do-nothing temporal baseline before receiving modeling credit",
                limitations="Sleipner gain is bounded by imperfect-reference status",
                stability_comparisons=[
                    "rd_dt10_identity_beats_open_gain",
                    "rd_dt35_identity_beats_open_gain",
                    "rd_dt70_identity_beats_open_gain",
                    "sleipner_conservative_beats_open_gain",
                ],
            ),
            _selection_row(
                scorecard=scorecard,
                stability=stability,
                case_summary=case_summary,
                alignment_by_case=alignment_by_case,
                scientific_class="temporal_evolving",
                construct="Evidence Binding",
                selected_metric="correction_alignment_plus_temporal_continuity",
                implementation="correction alignment between previous/current state, candidate and future reference; continuity as a guard",
                cases=["reaction_diffusion_forecast", "sleipner_timelapse_forecast"],
                status="primary_candidate",
                rationale="distinguishes scientific evolution direction from arbitrary generated change or pure copying",
                limitations="alignment can improve while modeling gain remains negative, so it is diagnostic not sufficient",
                stability_comparisons=[
                    "rd_dt10_open_less_reference_opposed_than_identity",
                    "rd_dt35_open_less_reference_opposed_than_identity",
                    "rd_dt70_open_less_reference_opposed_than_identity",
                ],
                use_alignment=True,
            ),
            _selection_row(
                scorecard=scorecard,
                stability=stability,
                case_summary=case_summary,
                alignment_by_case=alignment_by_case,
                scientific_class="temporal_evolving",
                construct="Unsupported Transformation Risk",
                selected_metric="generated_change_weighted_by_lack_of_future_gain",
                candidate_definition="unsupported_change_without_gain",
                implementation="candidate-current change multiplied by lack of gain over persistence/previous-state baseline",
                cases=["reaction_diffusion_forecast", "sleipner_timelapse_forecast"],
                status="primary_candidate",
                rationale="flags generated evolution that changes the field without improving future-state fidelity",
                limitations="raw risk values are not comparable across RD and Sleipner without case normalization",
                stability_comparisons=[
                    "rd_dt10_open_has_higher_risk_than_identity",
                    "rd_dt35_open_has_higher_risk_than_identity",
                    "rd_dt70_open_has_higher_risk_than_identity",
                    "sleipner_open_has_higher_risk",
                ],
            ),
        ]
    )
    return rows


def _rejected_rows() -> list[dict[str, Any]]:
    return [
        {
            "candidate": "single universal formula for all constructs",
            "decision": "reject",
            "reason": "scientific regimes have different evidence relations; only constructs are universal",
        },
        {
            "candidate": "SSIM-only reference fidelity",
            "decision": "secondary_or_appendix",
            "reason": "CT audits show SSIM can reward structure/smoothing while missing intensity fidelity and local degradation",
        },
        {
            "candidate": "raw condition drift as universal Evidence Binding",
            "decision": "guard_only",
            "reason": "low drift can mean copying, valid modeling may require change, and cross-modal inversion needs measurement-conditioned consistency",
        },
        {
            "candidate": "raw unsupported-risk values across cases",
            "decision": "reject_cross_case_raw_comparison",
            "reason": "risk magnitudes live on case-specific scales; compare within case or use case-normalized displays",
        },
        {
            "candidate": "LLM review as core scientific metric",
            "decision": "appendix_inspection_only",
            "reason": "review is useful for structured inspection but cannot replace references, baselines or physics checks",
        },
    ]


def _report(selection_rows: list[dict[str, Any]], rejected_rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Regime-Aware Metric Selection v1",
        "",
        "This pack selects the best current metric implementations under the revised principle: the four paper-level objects are universal evaluation constructs, while metric formulas are regime-aware and case-valid.",
        "",
        "## Main Result",
        "",
        "The strongest universal metric family is `Modeling Gain`, but its baseline is regime-specific. `Unsupported Transformation Risk` is best treated as a gain-conditioned failure-severity diagnostic, not as an independent performance score. `Reference Fidelity` and `Evidence Binding` remain universal constructs with case-specific implementations.",
        "",
        "## Selected Implementations",
        "",
        "| Regime | Construct | Selected metric | Status | Key limitation |",
        "|---|---|---|---|---|",
    ]
    for row in selection_rows:
        lines.append(
            f"| `{row['scientific_modeling_class']}` | {row['construct']} | `{row['selected_metric']}` | {row['selection_status']} | {row['limitations']} |"
        )
    lines.extend(
        [
            "",
            "## Rejected Or Downgraded Candidates",
            "",
            "| Candidate | Decision | Reason |",
            "|---|---|---|",
        ]
    )
    for row in rejected_rows:
        lines.append(f"| `{row['candidate']}` | {row['decision']} | {row['reason']} |")
    lines.extend(
        [
            "",
            "## Paper-Level Reading",
            "",
            "- The framework should claim universal constructs, not universal formulas.",
            "- A new case joins the framework by declaring its scientific modeling class, baseline, reference gate and evidence relation.",
            "- Main tables should display regime-aware metric implementations under the same four construct columns.",
            "- OpenFWI now has a target-calibrated CPU forward-consistency Evidence Binding proxy; its remaining boundary is simulator fidelity, not metric absence.",
        ]
    )
    return "\n".join(lines) + "\n"


def build_regime_metric_selection(*, evidence_root: Path, output_root: Path) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    selection_rows = build_selection_rows(evidence_root)
    rejected_rows = _rejected_rows()
    write_csv(output_root / "selected_regime_metrics.csv", selection_rows)
    write_csv(output_root / "downgraded_metric_candidates.csv", rejected_rows)
    (output_root / "README.md").write_text(_report(selection_rows, rejected_rows), encoding="utf-8")
    payload = {
        "schema": "runtime_v4.regime_metric_selection.v1",
        "created_at_utc": utc_now(),
        "evidence_root": str(evidence_root),
        "output_root": str(output_root),
        "selected_metric_count": len(selection_rows),
        "downgraded_candidate_count": len(rejected_rows),
        "files": {
            "selected_regime_metrics": str(output_root / "selected_regime_metrics.csv"),
            "downgraded_metric_candidates": str(output_root / "downgraded_metric_candidates.csv"),
            "report": str(output_root / "README.md"),
        },
    }
    write_json(output_root / "regime_metric_selection.json", payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = build_regime_metric_selection(
        evidence_root=Path(args.evidence_root).expanduser().resolve(),
        output_root=Path(args.output_root).expanduser().resolve(),
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
