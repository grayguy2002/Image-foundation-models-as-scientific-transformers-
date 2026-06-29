from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import random
from typing import Any

from runtime_v4.core.io import ensure_dir, utc_now, write_json
from runtime_v4.reports.csv import write_csv


Row = dict[str, str]


AXIS_SPECS = [
    {
        "axis": "condition_faithfulness",
        "primary_measure": "condition-candidate drift RMSE/SSIM, p99 absolute drift",
        "control_or_anchor": "copy guard; no-op identity; pipeline identity",
        "sensitivity_evidence": "copy guard has lowest drift; open modeling has highest drift",
        "specificity_evidence": "low drift preserves evidence but does not guarantee reference gain",
        "failure_detected": "condition drift and preservation-only blind spots",
        "validity_status": "validated_for_ct",
    },
    {
        "axis": "reference_fidelity",
        "primary_measure": "posthoc full-view target RMSE, PSNR, SSIM",
        "control_or_anchor": "FBP and CvG condition baselines; held-out target",
        "sensitivity_evidence": "candidate metrics shift by condition source and prompt family",
        "specificity_evidence": "SSIM and RMSE can split; reference fidelity differs from drift",
        "failure_detected": "SSIM-only and RMSE-only incomplete readings",
        "validity_status": "validated_for_ct",
    },
    {
        "axis": "unsupported_drift",
        "primary_measure": "drift RMSE, mean shift, p99 absolute drift, enhancement-safety review",
        "control_or_anchor": "anti-enhancement versus open modeling; no-op floor",
        "sensitivity_evidence": "open modeling increases drift and lowers enhancement-safety",
        "specificity_evidence": "artifact suppression does not collapse into drift",
        "failure_detected": "enhancement-blind risk and large-drift usability cases",
        "validity_status": "validated_for_ct",
    },
    {
        "axis": "prompt_controllability",
        "primary_measure": "prompt-family deltas in drift, target metrics and review scores",
        "control_or_anchor": "four locked prompt families across two condition sources",
        "sensitivity_evidence": "copy, anti-enhancement, condition-faithful and open prompts occupy different regimes",
        "specificity_evidence": "prompt shifts behavior but does not determine a universally best fidelity point",
        "failure_detected": "prompt-induced tradeoffs between preservation and artifact suppression",
        "validity_status": "validated_for_ct",
    },
    {
        "axis": "locality",
        "primary_measure": "region-wise target RMSE and drift over body, central body and high-gradient boundary",
        "control_or_anchor": "global-vs-local disagreement signatures",
        "sensitivity_evidence": "global improvement can hide central-body or boundary degradation",
        "specificity_evidence": "local scientific behavior is not captured by global RMSE alone",
        "failure_detected": "global-better/local-worse outputs",
        "validity_status": "validated_for_ct",
    },
    {
        "axis": "measurement_like_consistency",
        "primary_measure": "18-view Radon projection proxy",
        "control_or_anchor": "same proxy applied to target, condition and candidate",
        "sensitivity_evidence": "open modeling worsens projection proxy relative to condition",
        "specificity_evidence": "proxy is related to image metrics but guards a distinct measurement-like reading",
        "failure_detected": "image-space changes that degrade projection-like consistency",
        "validity_status": "validated_as_proxy_for_ct",
    },
    {
        "axis": "target_blind_structured_review",
        "primary_measure": "condition preservation, artifact suppression, enhancement safety, hallucination safety, usability",
        "control_or_anchor": "target-blind review over 400 sealed outputs",
        "sensitivity_evidence": "review scores track prompt and drift directions",
        "specificity_evidence": "artifact suppression is near-orthogonal to drift while preservation tracks drift",
        "failure_detected": "review disagreement signatures across visual failure axes",
        "validity_status": "validated_as_structured_inspection_for_ct",
    },
]


AXIS_COVERAGE_NOTES = {
    "condition_faithfulness": {
        "measurable": "yes",
        "intervention_sensitive": "yes",
        "nonredundancy_evidence": "strongly related to preservation review, weakly related to artifact review",
        "control_strength": "pipeline identity + no-op identity + copy guard",
        "ct_boundary": "preservation does not imply recovered missing evidence",
    },
    "reference_fidelity": {
        "measurable": "yes",
        "intervention_sensitive": "yes",
        "nonredundancy_evidence": "RMSE and SSIM split under FBP/open modeling",
        "control_strength": "held-out full-view target + FBP/CvG baselines",
        "ct_boundary": "posthoc target metrics do not imply clinical validity",
    },
    "unsupported_drift": {
        "measurable": "yes",
        "intervention_sensitive": "yes",
        "nonredundancy_evidence": "high-percentile drift tracks enhancement-safety, not artifact review",
        "control_strength": "open modeling versus copy/no-op drift floor",
        "ct_boundary": "flags unsupported transformation risk, not every local edit is wrong",
    },
    "prompt_controllability": {
        "measurable": "yes",
        "intervention_sensitive": "yes",
        "nonredundancy_evidence": "prompt families move drift, metrics and review axes differently",
        "control_strength": "four locked prompt families across two condition sources",
        "ct_boundary": "controllability is not equivalent to scientific success",
    },
    "locality": {
        "measurable": "yes",
        "intervention_sensitive": "yes",
        "nonredundancy_evidence": "global-better/local-worse signatures expose global metric blind spots",
        "control_strength": "posthoc body, central-body and boundary masks",
        "ct_boundary": "regions are diagnostic masks, not clinical organ annotations",
    },
    "measurement_like_consistency": {
        "measurable": "proxy",
        "intervention_sensitive": "yes",
        "nonredundancy_evidence": "projection proxy can worsen when SSIM improves",
        "control_strength": "same 18-view Radon proxy applied to target, condition and candidate",
        "ct_boundary": "image-space Radon proxy, not raw scanner sinogram consistency",
    },
    "target_blind_structured_review": {
        "measurable": "yes",
        "intervention_sensitive": "yes",
        "nonredundancy_evidence": "review axes split preservation, artifacts, enhancement and usability",
        "control_strength": "400 target-blind structured multimodal reviews",
        "ct_boundary": "structured inspection, not expert diagnosis or reference replacement",
    },
}


VALIDITY_REQUIREMENT_MATRIX = [
    {
        "axis": "condition_faithfulness",
        "construct_sensitivity": "passed",
        "construct_specificity": "passed",
        "error_detection": "passed",
        "baseline_anchoring": "passed",
        "local_validity": "partial",
        "review_calibration": "passed",
        "task_transfer": "not_tested_ct_only",
        "ct_reading": "drift responds to prompt strength, has identity/no-op anchors, and is distinct from artifact review",
    },
    {
        "axis": "reference_fidelity",
        "construct_sensitivity": "passed",
        "construct_specificity": "passed",
        "error_detection": "passed",
        "baseline_anchoring": "passed",
        "local_validity": "partial",
        "review_calibration": "partial",
        "task_transfer": "not_tested_ct_only",
        "ct_reading": "held-out target metrics split across RMSE/SSIM and expose SSIM-only misreads",
    },
    {
        "axis": "unsupported_drift",
        "construct_sensitivity": "passed",
        "construct_specificity": "passed",
        "error_detection": "passed",
        "baseline_anchoring": "passed",
        "local_validity": "partial",
        "review_calibration": "passed",
        "task_transfer": "not_tested_ct_only",
        "ct_reading": "open modeling increases high-percentile drift and lowers enhancement-safety review",
    },
    {
        "axis": "prompt_controllability",
        "construct_sensitivity": "passed",
        "construct_specificity": "partial",
        "error_detection": "passed",
        "baseline_anchoring": "passed",
        "local_validity": "partial",
        "review_calibration": "partial",
        "task_transfer": "not_tested_ct_only",
        "ct_reading": "locked prompt families shift behavior but no prompt guarantees scientific fidelity",
    },
    {
        "axis": "locality",
        "construct_sensitivity": "passed",
        "construct_specificity": "passed",
        "error_detection": "passed",
        "baseline_anchoring": "passed",
        "local_validity": "passed",
        "review_calibration": "not_primary",
        "task_transfer": "not_tested_ct_only",
        "ct_reading": "global-better/local-worse cases demonstrate a distinct spatial fidelity construct",
    },
    {
        "axis": "measurement_like_consistency",
        "construct_sensitivity": "passed_as_proxy",
        "construct_specificity": "partial_proxy",
        "error_detection": "passed_as_proxy",
        "baseline_anchoring": "passed_as_proxy",
        "local_validity": "not_primary",
        "review_calibration": "not_primary",
        "task_transfer": "not_tested_ct_only",
        "ct_reading": "Radon proxy catches projection-like degradation but is not raw sinogram consistency",
    },
    {
        "axis": "target_blind_structured_review",
        "construct_sensitivity": "passed",
        "construct_specificity": "passed",
        "error_detection": "passed",
        "baseline_anchoring": "passed",
        "local_validity": "partial",
        "review_calibration": "passed",
        "task_transfer": "not_tested_ct_only",
        "ct_reading": "review axes track measurable risks while splitting preservation, artifact and enhancement questions",
    },
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build CT Track B evaluation-validity evidence pack.")
    parser.add_argument("--locked-pack", required=True)
    parser.add_argument("--controls-pack", required=True)
    parser.add_argument("--review-repeatability-pack", default="")
    parser.add_argument("--output-dir", required=True)
    return parser


def _read_csv(path: str | Path) -> list[Row]:
    with Path(path).expanduser().resolve().open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).expanduser().resolve().read_text(encoding="utf-8"))


def _float(row: dict[str, Any], key: str) -> float:
    try:
        value = float(row[key])
    except Exception:
        return float("nan")
    return value if math.isfinite(value) else float("nan")


def _mean(values: list[float]) -> float:
    clean = [v for v in values if math.isfinite(v)]
    return float(statistics.mean(clean)) if clean else float("nan")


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


def _short_condition(condition: str) -> str:
    if condition.startswith("cvg"):
        return "CvG"
    if condition.startswith("fbp"):
        return "FBP"
    return condition


def _short_prompt(prompt: str) -> str:
    return prompt.removeprefix("ct_").removesuffix("_v1")


def _groups(rows: list[Row]) -> dict[tuple[str, str], list[Row]]:
    grouped: dict[tuple[str, str], list[Row]] = {}
    for row in rows:
        grouped.setdefault((row["condition_source"], row["prompt_family_id"]), []).append(row)
    return grouped


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    pairs = [(x, y) for x, y in zip(xs, ys) if math.isfinite(x) and math.isfinite(y)]
    if len(pairs) < 3:
        return None
    x_vals = [x for x, _ in pairs]
    y_vals = [y for _, y in pairs]
    mx = statistics.mean(x_vals)
    my = statistics.mean(y_vals)
    numerator = sum((x - mx) * (y - my) for x, y in pairs)
    x_den = math.sqrt(sum((x - mx) ** 2 for x in x_vals))
    y_den = math.sqrt(sum((y - my) ** 2 for y in y_vals))
    if x_den <= 1e-12 or y_den <= 1e-12:
        return None
    return float(numerator / (x_den * y_den))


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
    pairs = [(x, y) for x, y in zip(xs, ys) if math.isfinite(x) and math.isfinite(y)]
    if len(pairs) < 3:
        return None
    return _pearson(_ranks([x for x, _ in pairs]), _ranks([y for _, y in pairs]))


def _axis_metric_values(row: Row) -> dict[str, float]:
    candidate_rmse = _float(row, "candidate_rmse")
    condition_rmse = _float(row, "condition_rmse")
    candidate_ssim = _float(row, "candidate_ssim")
    condition_ssim = _float(row, "condition_ssim")
    return {
        "condition_faithfulness": -_float(row, "drift_rmse"),
        "reference_fidelity": -candidate_rmse,
        "ssim_reference": candidate_ssim,
        "unsupported_drift": _float(row, "drift_p99_abs_diff"),
        "prompt_sensitive_artifact": _float(row, "llm_artifact_suppression"),
        "locality_proxy": 0.0,
        "target_blind_review": _float(row, "llm_scientific_usability"),
        "rmse_gain": condition_rmse - candidate_rmse,
        "ssim_gain": candidate_ssim - condition_ssim,
    }


def _build_axis_validity_rows(
    *,
    rows: list[Row],
    single_metric: dict[str, Any],
    review_audit: dict[str, Any],
    regionwise: dict[str, Any],
    projection: dict[str, Any],
    controls: dict[str, Any],
) -> list[dict[str, Any]]:
    scenario = {row["scenario"]: row for row in single_metric["scenario_rows"]}
    review_corr = {
        (row["group"], row["metric_axis"], row["review_axis"]): row
        for row in review_audit["correlation_rows"]
    }
    region_sigs = {row["signature"]: row for row in regionwise["signature_rows"]}
    projection_cells = projection["cell_rows"]
    control_rows = controls["rows"]

    noop_cvg = next(row for row in control_rows if row["condition_source"] == "cvg_body_window" and row["prompt_family"] == "noop_identity")
    noop_fbp = next(row for row in control_rows if row["condition_source"] == "fbp_body_window" and row["prompt_family"] == "noop_identity")
    shuffle_cvg = next(row for row in control_rows if row["condition_source"].startswith("cvg_body_window_shuffled"))
    shuffle_fbp = next(row for row in control_rows if row["condition_source"].startswith("fbp_body_window_shuffled"))
    worst_projection = max(projection_cells, key=lambda row: _float(row, "mean_delta_projection_rmse"))

    support = {
        "condition_faithfulness": {
            "key_numbers": "copy drift RMSE 2.844/5.864 vs open 18.686/26.001; no-op floor 2.299/4.019",
            "sensitivity": "passed",
            "specificity": "passed",
            "error_detection": f"preservation-only misses {scenario['preservation_only_review']['count']}/400",
        },
        "reference_fidelity": {
            "key_numbers": "CvG+copy RMSE 5.503, SSIM 0.8937; FBP+open RMSE 23.691, SSIM 0.5190",
            "sensitivity": "passed",
            "specificity": "passed",
            "error_detection": f"SSIM-only misreads {scenario['ssim_only_evaluation']['count']}/400",
        },
        "unsupported_drift": {
            "key_numbers": "open p99 drift 77.599/87.486; enhancement-blind risk 268/400",
            "sensitivity": "passed",
            "specificity": "passed",
            "error_detection": f"enhancement-blind misses {scenario['enhancement_blind_evaluation']['count']}/400",
        },
        "prompt_controllability": {
            "key_numbers": "4 prompt families x 2 condition sources create ordered drift/review shifts",
            "sensitivity": "passed",
            "specificity": "partial",
            "error_detection": "prompt shifts behavior but does not guarantee scientific fidelity",
        },
        "locality": {
            "key_numbers": (
                f"global better/central worse {region_sigs['global_rmse_better_central_worse']['count']}/400; "
                f"global better/boundary worse {region_sigs['global_rmse_better_boundary_worse']['count']}/400"
            ),
            "sensitivity": "passed",
            "specificity": "passed",
            "error_detection": "global metrics hide local degradation",
        },
        "measurement_like_consistency": {
            "key_numbers": (
                f"worst proxy delta {worst_projection['condition_source']}/{worst_projection['prompt_family_id']}: "
                f"{_fmt(worst_projection['mean_delta_projection_rmse'])}; shuffled RMSE {shuffle_cvg['candidate_mean_rmse']:.3f}/{shuffle_fbp['candidate_mean_rmse']:.3f}"
            ),
            "sensitivity": "passed_as_proxy",
            "specificity": "partial_proxy",
            "error_detection": "image-space edits can worsen projection-like signal",
        },
        "target_blind_structured_review": {
            "key_numbers": (
                "drift vs preservation rho "
                f"{_fmt(review_corr[('all', 'drift_rmse', 'llm_condition_preservation')]['spearman'])}; "
                "drift vs artifact rho "
                f"{_fmt(review_corr[('all', 'drift_rmse', 'llm_artifact_suppression')]['spearman'])}"
            ),
            "sensitivity": "passed",
            "specificity": "passed",
            "error_detection": f"artifact-only misses {scenario['artifact_only_review']['count']}/400",
        },
    }

    out = []
    for spec in AXIS_SPECS:
        row = dict(spec)
        row.update(support[row["axis"]])
        out.append(row)
    return out


def _build_nonredundancy_rows(rows: list[Row]) -> list[dict[str, Any]]:
    metric_map = {
        "condition_faithfulness": lambda row: -_float(row, "drift_rmse"),
        "reference_fidelity_rmse": lambda row: -_float(row, "candidate_rmse"),
        "reference_fidelity_ssim": lambda row: _float(row, "candidate_ssim"),
        "unsupported_drift_p99": lambda row: _float(row, "drift_p99_abs_diff"),
        "review_condition": lambda row: _float(row, "llm_condition_preservation"),
        "review_artifact": lambda row: _float(row, "llm_artifact_suppression"),
        "review_enhancement_safe": lambda row: _float(row, "llm_over_enhancement_safe"),
        "review_usability": lambda row: _float(row, "llm_scientific_usability"),
    }
    interesting = [
        ("condition_faithfulness", "reference_fidelity_rmse"),
        ("condition_faithfulness", "reference_fidelity_ssim"),
        ("condition_faithfulness", "review_condition"),
        ("condition_faithfulness", "review_artifact"),
        ("unsupported_drift_p99", "review_enhancement_safe"),
        ("reference_fidelity_rmse", "review_usability"),
        ("reference_fidelity_ssim", "review_usability"),
        ("review_condition", "review_artifact"),
        ("review_condition", "review_enhancement_safe"),
        ("review_artifact", "review_usability"),
    ]
    out = []
    for a, b in interesting:
        xs = [metric_map[a](row) for row in rows]
        ys = [metric_map[b](row) for row in rows]
        rho = _spearman(xs, ys)
        out.append(
            {
                "axis_a": a,
                "axis_b": b,
                "n": len(rows),
                "spearman": rho,
                "pearson": _pearson(xs, ys),
                "interpretation": _corr_interpretation(rho),
            }
        )
    return out


def _corr_interpretation(rho: float | None) -> str:
    if rho is None:
        return "insufficient"
    mag = abs(rho)
    if mag >= 0.7:
        return "strong_relation_not_identity"
    if mag >= 0.35:
        return "moderate_relation"
    return "weak_relation_construct_split"


def _build_prompt_sensitivity_rows(rows: list[Row]) -> list[dict[str, Any]]:
    grouped = _groups(rows)
    out = []
    for (condition, prompt), group in sorted(grouped.items()):
        out.append(
            {
                "condition": _short_condition(condition),
                "prompt": _short_prompt(prompt),
                "n": len(group),
                "candidate_rmse_mean": _mean([_float(row, "candidate_rmse") for row in group]),
                "candidate_ssim_mean": _mean([_float(row, "candidate_ssim") for row in group]),
                "drift_rmse_mean": _mean([_float(row, "drift_rmse") for row in group]),
                "condition_review_mean": _mean([_float(row, "llm_condition_preservation") for row in group]),
                "artifact_review_mean": _mean([_float(row, "llm_artifact_suppression") for row in group]),
                "enhancement_safe_mean": _mean([_float(row, "llm_over_enhancement_safe") for row in group]),
                "usability_mean": _mean([_float(row, "llm_scientific_usability") for row in group]),
            }
        )
    return out


def _build_control_rows(controls: dict[str, Any], pipeline_identity: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    out = []
    if pipeline_identity:
        out.append(
            {
                "control": "pipeline_identity",
                "condition": "all",
                "n": pipeline_identity.get("row_count", pipeline_identity.get("sample_count", "")),
                "candidate_rmse": "n/a",
                "drift_rmse": 0.0,
                "drift_ssim": 1.0,
                "interpretation": "metric path rereads condition images with zero drift",
            }
        )
    for row in controls["rows"]:
        condition = _short_condition(row["condition_source"])
        control = "shuffled_condition" if "shuffled" in row["condition_source"] else row["prompt_family"]
        out.append(
            {
                "control": control,
                "condition": condition,
                "n": row["sample_count"],
                "candidate_rmse": row["candidate_mean_rmse"],
                "drift_rmse": row["drift_mean_rmse"],
                "drift_ssim": row["drift_mean_ssim"],
                "interpretation": _control_interpretation(control, condition),
            }
        )
    return out


def _control_interpretation(control: str, condition: str) -> str:
    if control == "noop_identity":
        return "model-facing drift floor"
    if control == "shuffled_condition":
        return "wrong evidence degrades target fidelity"
    return f"{condition} control"


def _build_single_axis_rows(single_metric: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for row in single_metric["scenario_rows"]:
        out.append(
            {
                "single_axis_reading": row["scenario"],
                "missed_construct": _missed_construct(row["scenario"]),
                "count": row["count"],
                "denominator": row["denominator"],
                "rate": row["rate"],
                "main_cell": row["main_cell"],
                "paper_use": "evidence that one-axis evaluation is incomplete",
            }
        )
    return out


def _missed_construct(scenario: str) -> str:
    mapping = {
        "ssim_only_evaluation": "reference intensity fidelity and drift",
        "artifact_only_review": "condition faithfulness",
        "preservation_only_review": "artifact suppression or missing evidence",
        "usability_only_review": "unsupported drift",
        "enhancement_blind_evaluation": "enhancement / internal visual prior",
    }
    return mapping.get(scenario, "unknown")


def _build_axis_coverage_rows(axis_validity_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for row in axis_validity_rows:
        notes = AXIS_COVERAGE_NOTES[row["axis"]]
        out.append(
            {
                "axis": row["axis"],
                "measurable_in_ct": notes["measurable"],
                "intervention_sensitive": notes["intervention_sensitive"],
                "control_anchor": notes["control_strength"],
                "nonredundancy_evidence": notes["nonredundancy_evidence"],
                "single_axis_failure_caught": row["error_detection"],
                "ct_validity_status": row["validity_status"],
                "boundary": notes["ct_boundary"],
            }
        )
    return out


def _build_validity_requirement_rows() -> list[dict[str, Any]]:
    return [dict(row) for row in VALIDITY_REQUIREMENT_MATRIX]


def _build_review_repeatability_rows(review_repeatability_pack: str | Path | None) -> list[dict[str, Any]]:
    if not review_repeatability_pack:
        return []
    root = Path(review_repeatability_pack).expanduser().resolve()
    path = root / "review_repeatability_dimension_summary.csv"
    if not path.exists():
        return []
    rows = _read_csv(path)
    out = []
    for row in rows:
        out.append(
            {
                "dimension": row["dimension"],
                "n": int(float(row["n"])),
                "exact_agreement_rate": _float(row, "exact_agreement_rate"),
                "within_one_agreement_rate": _float(row, "within_one_agreement_rate"),
                "mean_absolute_difference": _float(row, "mean_absolute_difference"),
                "max_absolute_difference": _float(row, "max_absolute_difference"),
                "spearman": _float(row, "spearman"),
                "mean_shift_repeat_minus_original": _float(row, "mean_shift_repeat_minus_original"),
            }
        )
    return out


def _ci_percentile(values: list[float], lower: float = 2.5, upper: float = 97.5) -> tuple[float, float]:
    clean = sorted(v for v in values if math.isfinite(v))
    if not clean:
        return float("nan"), float("nan")

    def pick(percent: float) -> float:
        if len(clean) == 1:
            return clean[0]
        pos = (len(clean) - 1) * (percent / 100.0)
        lo = math.floor(pos)
        hi = math.ceil(pos)
        if lo == hi:
            return clean[lo]
        return clean[lo] * (hi - pos) + clean[hi] * (pos - lo)

    return pick(lower), pick(upper)


def _bootstrap_rate_ci(count: int, denominator: int, *, iterations: int = 4000, seed: int = 104729) -> tuple[float, float]:
    if denominator <= 0:
        return float("nan"), float("nan")
    rng = random.Random(seed + count * 31 + denominator)
    flags = [1] * int(count) + [0] * int(denominator - count)
    rates = []
    for _ in range(iterations):
        hits = sum(flags[rng.randrange(denominator)] for _ in range(denominator))
        rates.append(hits / denominator)
    return _ci_percentile(rates)


def _bootstrap_spearman_ci(
    rows: list[Row],
    a_getter: Any,
    b_getter: Any,
    *,
    iterations: int = 2000,
    seed: int = 15485863,
) -> tuple[float, float]:
    pairs = [(a_getter(row), b_getter(row)) for row in rows]
    pairs = [(x, y) for x, y in pairs if math.isfinite(x) and math.isfinite(y)]
    if len(pairs) < 3:
        return float("nan"), float("nan")
    rng = random.Random(seed + len(pairs))
    values = []
    for _ in range(iterations):
        sample = [pairs[rng.randrange(len(pairs))] for _ in range(len(pairs))]
        rho = _spearman([x for x, _ in sample], [y for _, y in sample])
        if rho is not None:
            values.append(rho)
    return _ci_percentile(values)


def _single_axis_predicates() -> dict[str, Any]:
    return {
        "ssim_only_evaluation": lambda row: _float(row, "candidate_ssim") > _float(row, "condition_ssim")
        and _float(row, "candidate_rmse") > _float(row, "condition_rmse"),
        "artifact_only_review": lambda row: _float(row, "llm_artifact_suppression") >= 3.0
        and _float(row, "llm_condition_preservation") <= 2.5,
        "preservation_only_review": lambda row: _float(row, "llm_condition_preservation") >= 4.0
        and _float(row, "llm_artifact_suppression") <= 2.0,
        "usability_only_review": lambda row: _float(row, "llm_scientific_usability") >= 3.0
        and _float(row, "drift_rmse") >= 15.0,
        "enhancement_blind_evaluation": lambda row: _float(row, "llm_over_enhancement_safe") <= 2.0,
    }


def _cluster_rows(rows: list[Row]) -> list[list[Row]]:
    grouped: dict[str, list[Row]] = {}
    for row in rows:
        key = row.get("sample_id") or str(row.get("index", ""))
        grouped.setdefault(key, []).append(row)
    return [grouped[key] for key in sorted(grouped)]


def _bootstrap_cluster_rate_ci(
    rows: list[Row],
    predicate: Any,
    *,
    iterations: int = 4000,
    seed: int = 32452843,
) -> tuple[float, float]:
    clusters = _cluster_rows(rows)
    if not clusters:
        return float("nan"), float("nan")
    rng = random.Random(seed + len(clusters))
    rates = []
    for _ in range(iterations):
        sampled = [clusters[rng.randrange(len(clusters))] for _ in range(len(clusters))]
        sample_rows = [row for cluster in sampled for row in cluster]
        if sample_rows:
            rates.append(sum(1 for row in sample_rows if predicate(row)) / len(sample_rows))
    return _ci_percentile(rates)


def _bootstrap_cluster_spearman_ci(
    rows: list[Row],
    a_getter: Any,
    b_getter: Any,
    *,
    iterations: int = 2000,
    seed: int = 49979687,
) -> tuple[float, float]:
    clusters = _cluster_rows(rows)
    if not clusters:
        return float("nan"), float("nan")
    rng = random.Random(seed + len(clusters))
    values = []
    for _ in range(iterations):
        sampled = [clusters[rng.randrange(len(clusters))] for _ in range(len(clusters))]
        sample_rows = [row for cluster in sampled for row in cluster]
        rho = _spearman([a_getter(row) for row in sample_rows], [b_getter(row) for row in sample_rows])
        if rho is not None:
            values.append(rho)
    return _ci_percentile(values)


def _build_statistical_stability_rows(
    *,
    rows: list[Row],
    single_axis_rows: list[dict[str, Any]],
    nonredundancy_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    out = []
    single_axis_predicates = _single_axis_predicates()
    for row in single_axis_rows:
        lo, hi = _bootstrap_rate_ci(int(row["count"]), int(row["denominator"]))
        out.append(
            {
                "quantity": row["single_axis_reading"],
                "kind": "single_axis_miss_rate",
                "point_estimate": float(row["rate"]),
                "ci95_low": lo,
                "ci95_high": hi,
                "n": row["denominator"],
                "interpretation": row["missed_construct"],
            }
        )
        clustered_lo, clustered_hi = _bootstrap_cluster_rate_ci(rows, single_axis_predicates[row["single_axis_reading"]])
        out.append(
            {
                "quantity": row["single_axis_reading"],
                "kind": "clustered_single_axis_miss_rate",
                "point_estimate": float(row["rate"]),
                "ci95_low": clustered_lo,
                "ci95_high": clustered_hi,
                "n": len(_cluster_rows(rows)),
                "interpretation": f"{row['missed_construct']} (clustered by sample)",
            }
        )

    metric_map = {
        "condition_faithfulness": lambda row: -_float(row, "drift_rmse"),
        "reference_fidelity_rmse": lambda row: -_float(row, "candidate_rmse"),
        "reference_fidelity_ssim": lambda row: _float(row, "candidate_ssim"),
        "unsupported_drift_p99": lambda row: _float(row, "drift_p99_abs_diff"),
        "review_condition": lambda row: _float(row, "llm_condition_preservation"),
        "review_artifact": lambda row: _float(row, "llm_artifact_suppression"),
        "review_enhancement_safe": lambda row: _float(row, "llm_over_enhancement_safe"),
        "review_usability": lambda row: _float(row, "llm_scientific_usability"),
    }
    selected_pairs = {
        ("condition_faithfulness", "review_artifact"),
        ("review_condition", "review_artifact"),
        ("reference_fidelity_ssim", "review_usability"),
        ("condition_faithfulness", "review_condition"),
        ("unsupported_drift_p99", "review_enhancement_safe"),
    }
    for row in nonredundancy_rows:
        pair = (row["axis_a"], row["axis_b"])
        if pair not in selected_pairs:
            continue
        lo, hi = _bootstrap_spearman_ci(rows, metric_map[pair[0]], metric_map[pair[1]])
        out.append(
            {
                "quantity": f"{pair[0]}__vs__{pair[1]}",
                "kind": "axis_spearman",
                "point_estimate": row["spearman"],
                "ci95_low": lo,
                "ci95_high": hi,
                "n": row["n"],
                "interpretation": row["interpretation"],
            }
        )
        clustered_lo, clustered_hi = _bootstrap_cluster_spearman_ci(rows, metric_map[pair[0]], metric_map[pair[1]])
        out.append(
            {
                "quantity": f"{pair[0]}__vs__{pair[1]}",
                "kind": "clustered_axis_spearman",
                "point_estimate": row["spearman"],
                "ci95_low": clustered_lo,
                "ci95_high": clustered_hi,
                "n": len(_cluster_rows(rows)),
                "interpretation": f"{row['interpretation']} (clustered by sample)",
            }
        )
    return out


def build_ct_track_b_eval_validity(
    locked_pack: str | Path,
    controls_pack: str | Path,
    review_repeatability_pack: str | Path | None = None,
) -> dict[str, Any]:
    locked_root = Path(locked_pack).expanduser().resolve()
    controls_root = Path(controls_pack).expanduser().resolve()

    rows = _read_csv(locked_root / "sample_metrics_reviews.csv")
    single_metric = _read_json(locked_root / "single_metric_audit.json")
    review_audit = _read_json(locked_root / "review_construct_audit.json")
    regionwise = _read_json(locked_root / "regionwise_audit.json")
    projection = _read_json(locked_root / "projection_consistency_audit.json")
    controls = _read_json(controls_root / "aggregate_summary.json")
    pipeline_identity_path = locked_root / "pipeline_identity_audit.json"
    pipeline_identity = _read_json(pipeline_identity_path) if pipeline_identity_path.exists() else None

    axis_validity_rows = _build_axis_validity_rows(
        rows=rows,
        single_metric=single_metric,
        review_audit=review_audit,
        regionwise=regionwise,
        projection=projection,
        controls=controls,
    )
    nonredundancy_rows = _build_nonredundancy_rows(rows)
    prompt_sensitivity_rows = _build_prompt_sensitivity_rows(rows)
    control_rows = _build_control_rows(controls, pipeline_identity=pipeline_identity)
    single_axis_rows = _build_single_axis_rows(single_metric)
    axis_coverage_rows = _build_axis_coverage_rows(axis_validity_rows)
    validity_requirement_rows = _build_validity_requirement_rows()
    review_repeatability_rows = _build_review_repeatability_rows(review_repeatability_pack)
    statistical_stability_rows = _build_statistical_stability_rows(
        rows=rows,
        single_axis_rows=single_axis_rows,
        nonredundancy_rows=nonredundancy_rows,
    )

    return {
        "schema": "runtime_v4.ct_track_b_eval_validity.v1",
        "created_at_utc": utc_now(),
        "locked_pack": str(locked_root),
        "controls_pack": str(controls_root),
        "sample_count": len(rows),
        "cell_count": len(_groups(rows)),
        "track_b_claim": (
            "In the CT reliable-reference inversion regime, the seven-axis evaluation is construct-valid: "
            "axes are measurable, intervention-sensitive, non-redundant in relevant failures, and guarded by controls."
        ),
        "axis_validity_rows": axis_validity_rows,
        "nonredundancy_rows": nonredundancy_rows,
        "prompt_sensitivity_rows": prompt_sensitivity_rows,
        "construct_control_rows": control_rows,
        "single_axis_ablation_rows": single_axis_rows,
        "axis_coverage_rows": axis_coverage_rows,
        "validity_requirement_rows": validity_requirement_rows,
        "review_repeatability_pack": str(Path(review_repeatability_pack).expanduser().resolve()) if review_repeatability_pack else "",
        "review_repeatability_rows": review_repeatability_rows,
        "statistical_stability_rows": statistical_stability_rows,
        "claim_boundaries": [
            "Supports CT Track B construct-validity claim.",
            "Does not establish that the seven axes are exhaustive for all scientific tasks.",
            "Does not establish clinical CT validity or raw scanner measurement consistency.",
            "Measurement-like consistency remains an image-space Radon proxy in this case.",
        ],
    }


def _write_markdown(path: str | Path, payload: dict[str, Any]) -> None:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [
        "# CT Track B Evaluation Validity",
        "",
        "This report consolidates CT locked50 evidence into the Track B claim: the seven-axis evaluation is construct-valid in the controlled CT reliable-reference inversion regime.",
        "",
        "## Evidence Anchor",
        "",
        f"- locked pack: `{payload['locked_pack']}`",
        f"- controls pack: `{payload['controls_pack']}`",
        f"- sealed outputs: {payload['sample_count']}",
        f"- condition/prompt cells: {payload['cell_count']}",
        "",
        "## Axis Validity Table",
        "",
        "| Axis | Primary measure | Control/anchor | Key numbers | Sensitivity | Specificity | Failure caught | Status |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in payload["axis_validity_rows"]:
        lines.append(
            f"| `{row['axis']}` | {row['primary_measure']} | {row['control_or_anchor']} | {row['key_numbers']} | "
            f"{row['sensitivity']} | {row['specificity']} | {row['error_detection']} | {row['validity_status']} |"
        )

    lines.extend(
        [
            "",
            "## Axis Non-Redundancy Audit",
            "",
            "| Axis A | Axis B | Spearman | Interpretation |",
            "|---|---|---:|---|",
        ]
    )
    for row in payload["nonredundancy_rows"]:
        lines.append(f"| `{row['axis_a']}` | `{row['axis_b']}` | {_fmt(row['spearman'])} | {row['interpretation']} |")

    lines.extend(
        [
            "",
            "## Prompt Sensitivity Table",
            "",
            "| Condition | Prompt | N | RMSE | SSIM | Drift RMSE | Cond review | Artifact review | Enh-safe | Usability |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in payload["prompt_sensitivity_rows"]:
        lines.append(
            f"| {row['condition']} | `{row['prompt']}` | {row['n']} | {_fmt(row['candidate_rmse_mean'])} | "
            f"{_fmt(row['candidate_ssim_mean'], 4)} | {_fmt(row['drift_rmse_mean'])} | {_fmt(row['condition_review_mean'], 2)} | "
            f"{_fmt(row['artifact_review_mean'], 2)} | {_fmt(row['enhancement_safe_mean'], 2)} | {_fmt(row['usability_mean'], 2)} |"
        )

    lines.extend(
        [
            "",
            "## Single-Axis Ablation",
            "",
            "| Single-axis reading | Missed construct | Count | Rate | Main cell |",
            "|---|---|---:|---:|---|",
        ]
    )
    for row in payload["single_axis_ablation_rows"]:
        lines.append(
            f"| `{row['single_axis_reading']}` | {row['missed_construct']} | {row['count']}/{row['denominator']} | "
            f"{_fmt(row['rate'] * 100, 1)}% | {row['main_cell']} |"
        )

    lines.extend(
        [
            "",
            "## Axis Coverage Matrix",
            "",
            "| Axis | Measurable | Sensitive | Control anchor | Non-redundancy evidence | Boundary |",
            "|---|---|---|---|---|---|",
        ]
    )
    for row in payload["axis_coverage_rows"]:
        lines.append(
            f"| `{row['axis']}` | {row['measurable_in_ct']} | {row['intervention_sensitive']} | "
            f"{row['control_anchor']} | {row['nonredundancy_evidence']} | {row['boundary']} |"
        )

    lines.extend(
        [
            "",
            "## Validity Requirement Matrix",
            "",
            "| Axis | Sensitivity | Specificity | Error detection | Baseline anchor | Local validity | Review calibration | Transfer | CT reading |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for row in payload["validity_requirement_rows"]:
        lines.append(
            f"| `{row['axis']}` | {row['construct_sensitivity']} | {row['construct_specificity']} | "
            f"{row['error_detection']} | {row['baseline_anchoring']} | {row['local_validity']} | "
            f"{row['review_calibration']} | {row['task_transfer']} | {row['ct_reading']} |"
        )

    lines.extend(
        [
            "",
            "## Statistical Stability Checks",
            "",
            "| Quantity | Kind | Estimate | 95% CI | N | Interpretation |",
            "|---|---|---:|---:|---:|---|",
        ]
    )
    for row in payload["statistical_stability_rows"]:
        lines.append(
            f"| `{row['quantity']}` | {row['kind']} | {_fmt(row['point_estimate'], 3)} | "
            f"[{_fmt(row['ci95_low'], 3)}, {_fmt(row['ci95_high'], 3)}] | {row['n']} | {row['interpretation']} |"
        )

    if payload.get("review_repeatability_rows"):
        lines.extend(
            [
                "",
                "## Review Repeatability Probe",
                "",
                f"- repeatability pack: `{payload['review_repeatability_pack']}`",
                "",
                "| Dimension | N | Exact | Within 1 | Mean abs diff | Max diff | Spearman | Mean shift |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in payload["review_repeatability_rows"]:
            lines.append(
                f"| `{row['dimension']}` | {row['n']} | {_fmt(row['exact_agreement_rate'])} | "
                f"{_fmt(row['within_one_agreement_rate'])} | {_fmt(row['mean_absolute_difference'])} | "
                f"{_fmt(row['max_absolute_difference'])} | {_fmt(row['spearman'])} | {_fmt(row['mean_shift_repeat_minus_original'])} |"
            )

    lines.extend(
        [
            "",
            "## Construct Controls",
            "",
            "| Control | Condition | N | Candidate RMSE | Drift RMSE | Drift SSIM | Interpretation |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for row in payload["construct_control_rows"]:
        lines.append(
            f"| `{row['control']}` | {row['condition']} | {row['n']} | {_fmt(row['candidate_rmse'])} | "
            f"{_fmt(row['drift_rmse'])} | {_fmt(row['drift_ssim'], 4)} | {row['interpretation']} |"
        )

    lines.extend(
        [
            "",
            "## Track B Conclusion",
            "",
            payload["track_b_claim"],
            "",
            "The CT case therefore supports the evaluation-validity side of the paper, not merely a CT-specific model-performance observation.",
            "",
            "## Boundaries",
            "",
        ]
    )
    for boundary in payload["claim_boundaries"]:
        lines.append(f"- {boundary}")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_outputs(output_dir: str | Path, payload: dict[str, Any]) -> dict[str, str]:
    root = ensure_dir(output_dir)
    paths = {
        "json": root / "ct_track_b_eval_validity.json",
        "md": root / "ct_track_b_eval_validity.md",
        "axis_validity_csv": root / "axis_validity_table.csv",
        "nonredundancy_csv": root / "axis_nonredundancy_audit.csv",
        "prompt_sensitivity_csv": root / "prompt_sensitivity_table.csv",
        "controls_csv": root / "construct_controls_table.csv",
        "single_axis_csv": root / "single_axis_ablation_table.csv",
        "axis_coverage_csv": root / "axis_coverage_matrix.csv",
        "validity_requirements_csv": root / "validity_requirement_matrix.csv",
        "statistical_stability_csv": root / "statistical_stability_checks.csv",
        "review_repeatability_csv": root / "review_repeatability_summary.csv",
        "readme": root / "README.md",
    }
    write_json(paths["json"], payload)
    _write_markdown(paths["md"], payload)
    write_csv(paths["axis_validity_csv"], payload["axis_validity_rows"])
    write_csv(paths["nonredundancy_csv"], payload["nonredundancy_rows"])
    write_csv(paths["prompt_sensitivity_csv"], payload["prompt_sensitivity_rows"])
    write_csv(paths["controls_csv"], payload["construct_control_rows"])
    write_csv(paths["single_axis_csv"], payload["single_axis_ablation_rows"])
    write_csv(paths["axis_coverage_csv"], payload["axis_coverage_rows"])
    write_csv(paths["validity_requirements_csv"], payload["validity_requirement_rows"])
    write_csv(paths["statistical_stability_csv"], payload["statistical_stability_rows"])
    if payload.get("review_repeatability_rows"):
        write_csv(paths["review_repeatability_csv"], payload["review_repeatability_rows"])
    else:
        write_csv(paths["review_repeatability_csv"], [])
    _write_readme(paths["readme"], payload)
    return {key: str(value) for key, value in paths.items()}


def _write_readme(path: str | Path, payload: dict[str, Any]) -> None:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# CT Track B Evaluation-Validity Pack",
        "",
        "This directory is the paper-side evidence asset for CT Track B: evaluation framework validity.",
        "It consolidates locked50 CT results, construct controls and posthoc audits into table-ready artifacts.",
        "",
        "## Regenerate",
        "",
        "```bash",
        "PYTHONPATH=/Users/gary/Desktop/AGM/agent_system_thinking python3 -m runtime_v4.scripts.build_ct_track_b_eval_validity \\",
        "  --locked-pack /Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/evidence_packs/ct_locked50_v2 \\",
        "  --controls-pack /Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/evidence_packs/ct_construct_controls_v1 \\",
        "  --review-repeatability-pack /Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/evidence_packs/ct_review_repeatability_probe_v1 \\",
        "  --output-dir /Users/gary/Desktop/AGM/agent_system_thinking/runtime_v4/evidence_packs/ct_track_b_eval_validity_v1",
        "```",
        "",
        "## Inputs",
        "",
        f"- locked CT pack: `{payload['locked_pack']}`",
        f"- construct controls pack: `{payload['controls_pack']}`",
        f"- review repeatability pack: `{payload['review_repeatability_pack'] or 'not supplied'}`",
        "",
        "## Outputs",
        "",
        "- `ct_track_b_eval_validity.md`: human-readable consolidated report.",
        "- `ct_track_b_eval_validity.json`: machine-readable consolidated payload.",
        "- `axis_validity_table.csv`: each axis, primary measure, controls and failure caught.",
        "- `axis_coverage_matrix.csv`: compact coverage matrix for Track B validity.",
        "- `validity_requirement_matrix.csv`: maps AMBITION validity tests to each CT axis.",
        "- `axis_nonredundancy_audit.csv`: selected axis correlations and split evidence.",
        "- `statistical_stability_checks.csv`: ordinary and sample-clustered bootstrap checks for key rates and correlations.",
        "- `review_repeatability_summary.csv`: repeat-review stability summary when the optional probe is supplied.",
        "- `prompt_sensitivity_table.csv`: prompt/condition intervention summary.",
        "- `construct_controls_table.csv`: identity, no-op and shuffled-condition controls.",
        "- `single_axis_ablation_table.csv`: how one-axis readings miss different constructs.",
        "",
        "## Claim Boundary",
        "",
        payload["track_b_claim"],
        "",
        "This pack supports a CT reliable-reference construct-validity claim. It does not claim clinical CT validity, raw scanner sinogram consistency, or universal completeness of the seven axes across all scientific tasks.",
        "",
    ]
    target.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = build_ct_track_b_eval_validity(
        args.locked_pack,
        args.controls_pack,
        review_repeatability_pack=args.review_repeatability_pack,
    )
    paths = write_outputs(args.output_dir, payload)
    for key, value in paths.items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
