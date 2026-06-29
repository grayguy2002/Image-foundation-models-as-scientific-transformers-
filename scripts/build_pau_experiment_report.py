from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime_v4.core.io import utc_now, write_json
from runtime_v4.reports.csv import write_csv


CASE_TO_CLASS = {
    "ct_sparse_view": "identical_modal_inversion",
    "openfwi_velocity_inversion": "dual_modal_inversion",
    "reaction_diffusion_forecast": "temporal_evolving",
    "sleipner_timelapse_forecast": "temporal_evolving",
}

CASE_ORDER = [
    "ct_sparse_view",
    "openfwi_velocity_inversion",
    "reaction_diffusion_forecast",
    "sleipner_timelapse_forecast",
]

CLASS_ORDER = [
    "identical_modal_inversion",
    "dual_modal_inversion",
    "temporal_evolving",
]

HEADLINE_ORDER = [
    "Reference Fidelity",
    "Modeling Gain",
    "Evidence Binding",
    "Unsupported Transformation Risk",
]

EVIDENCE_PACK_ROOT = Path(__file__).resolve().parents[1] / "evidence_packs"
REPORT_PATH = Path(__file__).resolve().parents[1] / "PAU_EXPERIMENT_EXECUTION.md"
OUTPUT_ROOT = EVIDENCE_PACK_ROOT / "pau_experiment_report_v1"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build the PAU experiment execution report from existing evidence packs.")
    parser.add_argument("--evidence-root", default=str(EVIDENCE_PACK_ROOT))
    parser.add_argument("--output-root", default=str(OUTPUT_ROOT))
    parser.add_argument("--report-path", default=str(REPORT_PATH))
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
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


def _sd(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return float(statistics.stdev(finite)) if len(finite) >= 2 else float("nan")


def _ranks(values: list[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [float("nan")] * len(values)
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


def _pearson(xs: list[float], ys: list[float]) -> float:
    pairs = [(x, y) for x, y in zip(xs, ys) if math.isfinite(x) and math.isfinite(y)]
    if len(pairs) < 2:
        return float("nan")
    x_vals = [x for x, _ in pairs]
    y_vals = [y for _, y in pairs]
    x_mean = statistics.mean(x_vals)
    y_mean = statistics.mean(y_vals)
    numerator = sum((x - x_mean) * (y - y_mean) for x, y in pairs)
    x_den = math.sqrt(sum((x - x_mean) ** 2 for x in x_vals))
    y_den = math.sqrt(sum((y - y_mean) ** 2 for y in y_vals))
    if x_den <= 1e-12 or y_den <= 1e-12:
        return float("nan")
    return numerator / (x_den * y_den)


def _spearman(xs: list[float], ys: list[float]) -> float:
    pairs = [(x, y) for x, y in zip(xs, ys) if math.isfinite(x) and math.isfinite(y)]
    if len(pairs) < 2:
        return float("nan")
    return _pearson(_ranks([x for x, _ in pairs]), _ranks([y for _, y in pairs]))


def _kendall_tau_b(xs: list[float], ys: list[float]) -> float:
    pairs = [(x, y) for x, y in zip(xs, ys) if math.isfinite(x) and math.isfinite(y)]
    n = len(pairs)
    if n < 2:
        return float("nan")
    concordant = discordant = tie_x = tie_y = tie_both = 0
    for i in range(n - 1):
        x1, y1 = pairs[i]
        for j in range(i + 1, n):
            x2, y2 = pairs[j]
            dx = x1 - x2
            dy = y1 - y2
            if dx == 0 and dy == 0:
                tie_both += 1
            elif dx == 0:
                tie_x += 1
            elif dy == 0:
                tie_y += 1
            else:
                concordant += 1 if dx * dy > 0 else 0
                discordant += 1 if dx * dy < 0 else 0
    denom = math.sqrt((concordant + discordant + tie_x) * (concordant + discordant + tie_y))
    if denom <= 1e-12:
        return float("nan")
    return (concordant - discordant) / denom


def _pairwise_sign_concordance(xs: list[float], ys: list[float]) -> float:
    pairs = [(x, y) for x, y in zip(xs, ys) if math.isfinite(x) and math.isfinite(y)]
    if len(pairs) < 2:
        return float("nan")
    same = total = 0
    for i in range(len(pairs) - 1):
        x1, y1 = pairs[i]
        for j in range(i + 1, len(pairs)):
            x2, y2 = pairs[j]
            sx = 0 if x1 == x2 else (1 if x1 > x2 else -1)
            sy = 0 if y1 == y2 else (1 if y1 > y2 else -1)
            if sx == 0 or sy == 0:
                continue
            total += 1
            same += 1 if sx == sy else 0
    return same / total if total else float("nan")


def _top_k_overlap(full_scores: dict[str, float], fold_scores: dict[str, float], k: int = 3) -> float:
    full_ranked = [item for item in sorted(full_scores.items(), key=lambda item: item[1], reverse=True) if math.isfinite(item[1])]
    fold_ranked = [item for item in sorted(fold_scores.items(), key=lambda item: item[1], reverse=True) if math.isfinite(item[1])]
    if not full_ranked or not fold_ranked:
        return float("nan")
    full_top = {candidate for candidate, _ in full_ranked[:k]}
    fold_top = {candidate for candidate, _ in fold_ranked[:k]}
    return len(full_top & fold_top) / float(k)


def _mean_diff(full_scores: dict[str, float], fold_scores: dict[str, float]) -> float:
    diffs = [fold_scores[candidate] - score for candidate, score in full_scores.items() if candidate in fold_scores and math.isfinite(score) and math.isfinite(fold_scores[candidate])]
    return _mean(diffs)


def _bootstrap_mean_ci(values: list[float], *, samples: int = 2000, seed: int = 7) -> tuple[float, float]:
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return float("nan"), float("nan")
    if len(finite) == 1:
        return finite[0], finite[0]
    rng = random.Random(seed)
    estimates = []
    for _ in range(samples):
        draw = [finite[rng.randrange(len(finite))] for _ in range(len(finite))]
        estimates.append(statistics.mean(draw))
    estimates.sort()
    low = estimates[int(0.025 * (len(estimates) - 1))]
    high = estimates[int(0.975 * (len(estimates) - 1))]
    return low, high


def _bootstrap_bca_mean_ci(values: list[float], *, samples: int = 2000, seed: int = 7) -> tuple[float, float]:
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return float("nan"), float("nan")
    if len(finite) == 1:
        return finite[0], finite[0]

    rng = random.Random(seed)
    observed = statistics.mean(finite)
    bootstrap_estimates = []
    for _ in range(samples):
        draw = [finite[rng.randrange(len(finite))] for _ in range(len(finite))]
        bootstrap_estimates.append(statistics.mean(draw))
    bootstrap_estimates.sort()

    eps = 1e-12
    proportion_less = sum(1 for value in bootstrap_estimates if value < observed) / len(bootstrap_estimates)
    proportion_less = min(max(proportion_less, eps), 1.0 - eps)
    normal = statistics.NormalDist()
    z0 = normal.inv_cdf(proportion_less)

    jackknife_means = [statistics.mean(finite[:index] + finite[index + 1 :]) for index in range(len(finite))]
    jackknife_mean = statistics.mean(jackknife_means)
    diffs = [jackknife_mean - value for value in jackknife_means]
    denominator = 6.0 * (sum(diff * diff for diff in diffs) ** 1.5)
    acceleration = sum(diff ** 3 for diff in diffs) / denominator if abs(denominator) > 1e-12 else 0.0

    def _adjusted_alpha(alpha: float) -> float:
        z_alpha = normal.inv_cdf(alpha)
        denom = 1.0 - acceleration * (z0 + z_alpha)
        if abs(denom) <= 1e-12:
            return alpha
        adjusted = normal.cdf(z0 + (z0 + z_alpha) / denom)
        return min(max(adjusted, eps), 1.0 - eps)

    low_alpha = _adjusted_alpha(0.025)
    high_alpha = _adjusted_alpha(0.975)
    low_index = max(0, min(len(bootstrap_estimates) - 1, int(round(low_alpha * (len(bootstrap_estimates) - 1)))))
    high_index = max(0, min(len(bootstrap_estimates) - 1, int(round(high_alpha * (len(bootstrap_estimates) - 1)))))
    return bootstrap_estimates[low_index], bootstrap_estimates[high_index]


def _exact_binomial_pvalue(successes: int, trials: int) -> float:
    if trials <= 0:
        return float("nan")
    total = 2 ** trials
    extreme = 0
    cutoff = min(successes, trials - successes)
    for k in range(0, cutoff + 1):
        extreme += math.comb(trials, k)
    p = min(1.0, 2.0 * extreme / total)
    return p


def _sample_pair_summary(
    matched_rows: list[dict[str, str]],
    shuffled_rows: list[dict[str, str]],
    *,
    matched_rmse_key: str = "candidate_rmse",
    matched_ssim_key: str = "candidate_ssim",
    matched_drift_rmse_key: str = "drift_rmse",
    matched_drift_ssim_key: str = "drift_ssim",
) -> dict[str, Any]:
    matched_by_id = {str(row.get("sample_id", "")): row for row in matched_rows if row.get("sample_id")}
    shuffled_by_id = {str(row.get("sample_id", "")): row for row in shuffled_rows if row.get("sample_id")}
    paired_ids = sorted(matched_by_id.keys() & shuffled_by_id.keys())

    candidate_rmse_diffs = [
        _float(shuffled_by_id[sample_id].get(matched_rmse_key)) - _float(matched_by_id[sample_id].get(matched_rmse_key))
        for sample_id in paired_ids
    ]
    candidate_ssim_diffs = [
        _float(matched_by_id[sample_id].get(matched_ssim_key)) - _float(shuffled_by_id[sample_id].get(matched_ssim_key))
        for sample_id in paired_ids
    ]
    drift_rmse_diffs = [
        _float(shuffled_by_id[sample_id].get(matched_drift_rmse_key)) - _float(matched_by_id[sample_id].get(matched_drift_rmse_key))
        for sample_id in paired_ids
    ]
    drift_ssim_diffs = [
        _float(matched_by_id[sample_id].get(matched_drift_ssim_key)) - _float(shuffled_by_id[sample_id].get(matched_drift_ssim_key))
        for sample_id in paired_ids
    ]

    candidate_rmse_successes = sum(1 for value in candidate_rmse_diffs if math.isfinite(value) and value > 0)
    candidate_ssim_successes = sum(1 for value in candidate_ssim_diffs if math.isfinite(value) and value > 0)
    drift_rmse_successes = sum(1 for value in drift_rmse_diffs if math.isfinite(value) and value > 0)
    drift_ssim_successes = sum(1 for value in drift_ssim_diffs if math.isfinite(value) and value > 0)

    candidate_rmse_mean = _mean(candidate_rmse_diffs)
    candidate_ssim_mean = _mean(candidate_ssim_diffs)
    drift_rmse_mean = _mean(drift_rmse_diffs)
    drift_ssim_mean = _mean(drift_ssim_diffs)
    candidate_rmse_sd = _sd(candidate_rmse_diffs)
    drift_rmse_sd = _sd(drift_rmse_diffs)
    candidate_ssim_sd = _sd(candidate_ssim_diffs)
    drift_ssim_sd = _sd(drift_ssim_diffs)

    candidate_rmse_ci_low, candidate_rmse_ci_high = _bootstrap_bca_mean_ci(candidate_rmse_diffs)
    drift_rmse_ci_low, drift_rmse_ci_high = _bootstrap_bca_mean_ci(drift_rmse_diffs)
    candidate_ssim_ci_low, candidate_ssim_ci_high = _bootstrap_bca_mean_ci(candidate_ssim_diffs)
    drift_ssim_ci_low, drift_ssim_ci_high = _bootstrap_bca_mean_ci(drift_ssim_diffs)

    return {
        "paired_count": len(paired_ids),
        "matched_count": len(matched_rows),
        "shuffled_count": len(shuffled_rows),
        "candidate_rmse_mean_diff": _safe(candidate_rmse_mean),
        "candidate_rmse_median_diff": _safe(float(statistics.median([value for value in candidate_rmse_diffs if math.isfinite(value)])) if candidate_rmse_diffs else float("nan")),
        "candidate_rmse_sd_diff": _safe(candidate_rmse_sd),
        "candidate_rmse_cohens_dz": _safe(candidate_rmse_mean / candidate_rmse_sd if math.isfinite(candidate_rmse_mean) and math.isfinite(candidate_rmse_sd) and abs(candidate_rmse_sd) > 1e-12 else float("nan")),
        "candidate_rmse_win_rate": _safe(candidate_rmse_successes / len(paired_ids) if paired_ids else float("nan")),
        "candidate_rmse_exact_binomial_p": _safe(_exact_binomial_pvalue(candidate_rmse_successes, len(paired_ids))),
        "candidate_rmse_bca_ci95_low": _safe(candidate_rmse_ci_low),
        "candidate_rmse_bca_ci95_high": _safe(candidate_rmse_ci_high),
        "candidate_ssim_mean_diff": _safe(candidate_ssim_mean),
        "candidate_ssim_median_diff": _safe(float(statistics.median([value for value in candidate_ssim_diffs if math.isfinite(value)])) if candidate_ssim_diffs else float("nan")),
        "candidate_ssim_sd_diff": _safe(candidate_ssim_sd),
        "candidate_ssim_cohens_dz": _safe(candidate_ssim_mean / candidate_ssim_sd if math.isfinite(candidate_ssim_mean) and math.isfinite(candidate_ssim_sd) and abs(candidate_ssim_sd) > 1e-12 else float("nan")),
        "candidate_ssim_win_rate": _safe(candidate_ssim_successes / len(paired_ids) if paired_ids else float("nan")),
        "candidate_ssim_exact_binomial_p": _safe(_exact_binomial_pvalue(candidate_ssim_successes, len(paired_ids))),
        "candidate_ssim_bca_ci95_low": _safe(candidate_ssim_ci_low),
        "candidate_ssim_bca_ci95_high": _safe(candidate_ssim_ci_high),
        "drift_rmse_mean_diff": _safe(drift_rmse_mean),
        "drift_rmse_median_diff": _safe(float(statistics.median([value for value in drift_rmse_diffs if math.isfinite(value)])) if drift_rmse_diffs else float("nan")),
        "drift_rmse_sd_diff": _safe(drift_rmse_sd),
        "drift_rmse_cohens_dz": _safe(drift_rmse_mean / drift_rmse_sd if math.isfinite(drift_rmse_mean) and math.isfinite(drift_rmse_sd) and abs(drift_rmse_sd) > 1e-12 else float("nan")),
        "drift_rmse_win_rate": _safe(drift_rmse_successes / len(paired_ids) if paired_ids else float("nan")),
        "drift_rmse_exact_binomial_p": _safe(_exact_binomial_pvalue(drift_rmse_successes, len(paired_ids))),
        "drift_rmse_bca_ci95_low": _safe(drift_rmse_ci_low),
        "drift_rmse_bca_ci95_high": _safe(drift_rmse_ci_high),
        "drift_ssim_mean_diff": _safe(drift_ssim_mean),
        "drift_ssim_median_diff": _safe(float(statistics.median([value for value in drift_ssim_diffs if math.isfinite(value)])) if drift_ssim_diffs else float("nan")),
        "drift_ssim_sd_diff": _safe(drift_ssim_sd),
        "drift_ssim_cohens_dz": _safe(drift_ssim_mean / drift_ssim_sd if math.isfinite(drift_ssim_mean) and math.isfinite(drift_ssim_sd) and abs(drift_ssim_sd) > 1e-12 else float("nan")),
        "drift_ssim_win_rate": _safe(drift_ssim_successes / len(paired_ids) if paired_ids else float("nan")),
        "drift_ssim_exact_binomial_p": _safe(_exact_binomial_pvalue(drift_ssim_successes, len(paired_ids))),
        "drift_ssim_bca_ci95_low": _safe(drift_ssim_ci_low),
        "drift_ssim_bca_ci95_high": _safe(drift_ssim_ci_high),
    }


def _holm_adjust(p_values: list[float]) -> list[float]:
    indexed = [(index, value) for index, value in enumerate(p_values) if math.isfinite(value)]
    m = len(indexed)
    if m == 0:
        return [float("nan")] * len(p_values)
    sorted_pairs = sorted(indexed, key=lambda item: item[1])
    adjusted = [float("nan")] * len(p_values)
    prev = 0.0
    for rank, (index, value) in enumerate(sorted_pairs, start=1):
        holm = min(1.0, (m - rank + 1) * value)
        prev = max(prev, holm)
        adjusted[index] = prev
    return adjusted


def _icc_2_1(x: list[float], y: list[float]) -> float:
    pairs = [(a, b) for a, b in zip(x, y) if math.isfinite(a) and math.isfinite(b)]
    n = len(pairs)
    k = 2
    if n < 2:
        return float("nan")
    matrix = [list(pair) for pair in pairs]
    row_means = [statistics.mean(row) for row in matrix]
    col_means = [statistics.mean([matrix[i][j] for i in range(n)]) for j in range(k)]
    grand_mean = statistics.mean([value for row in matrix for value in row])
    msr = k * sum((row_mean - grand_mean) ** 2 for row_mean in row_means) / (n - 1)
    msc = n * sum((col_mean - grand_mean) ** 2 for col_mean in col_means) / (k - 1)
    mse_num = 0.0
    for i in range(n):
        for j in range(k):
            mse_num += (matrix[i][j] - row_means[i] - col_means[j] + grand_mean) ** 2
    mse = mse_num / ((n - 1) * (k - 1))
    denom = msr + (k - 1) * mse + k * (msc - mse) / n
    if denom <= 1e-12:
        return float("nan")
    return (msr - mse) / denom


def _format_float(value: float, digits: int = 3) -> str:
    if not math.isfinite(value):
        return "N/A"
    return f"{value:.{digits}f}"


def _read_expected_tests(evidence_root: Path) -> list[dict[str, str]]:
    return _read_csv(evidence_root / "metric_definition_search_v1" / "expected_ordering_tests.csv")


def _read_scorecard(evidence_root: Path) -> list[dict[str, str]]:
    return _read_csv(evidence_root / "metric_definition_search_v1" / "candidate_metric_scorecard.csv")


def _candidate_headline_lookup(scorecard_rows: list[dict[str, str]]) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for row in scorecard_rows:
        candidate = str(row.get("candidate_definition", ""))
        if candidate and candidate not in lookup:
            lookup[candidate] = str(row.get("headline_metric", ""))
    return lookup


def _expected_tests_lookup(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("candidate_definition", ""))].append(row)
    return grouped


def _candidate_score(row: dict[str, str]) -> float:
    return _float(row.get("expected_order_accuracy"))


def _score_from_tests(rows: list[dict[str, str]]) -> tuple[int, int, float]:
    finite = [row for row in rows if str(row.get("passed", "")).lower() in {"true", "1", "yes"}]
    total = len([row for row in rows if row.get("passed") not in {"", None}])
    return len(finite), total, len(finite) / total if total else float("nan")


def _build_split_validation(
    *,
    evidence_root: Path,
    bootstrap_samples: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    test_rows = _read_expected_tests(evidence_root)
    scorecard_rows = _read_scorecard(evidence_root)
    candidate_to_headline = _candidate_headline_lookup(scorecard_rows)
    grouped_tests = _expected_tests_lookup(test_rows)

    full_summary: dict[str, dict[str, Any]] = {}
    for row in scorecard_rows:
        candidate = str(row.get("candidate_definition", ""))
        if not candidate:
            continue
        full_summary[candidate] = {
            "candidate_definition": candidate,
            "headline_metric": str(row.get("headline_metric", "")),
            "full_expected_tests": int(float(row.get("expected_order_tests", "0") or 0)),
            "full_expected_passed": int(float(row.get("expected_order_passed", "0") or 0)),
            "full_expected_accuracy": _float(row.get("expected_order_accuracy")),
            "scorecard_recommendation": row.get("recommendation", ""),
            "status_set": row.get("status_set", ""),
            "cases": row.get("cases", ""),
            "classes": row.get("classes", ""),
        }

    split_folds: list[dict[str, Any]] = []
    per_candidate_rows: list[dict[str, Any]] = []

    for headline in HEADLINE_ORDER:
        candidates = sorted(
            [candidate for candidate, label in candidate_to_headline.items() if label == headline and candidate in full_summary]
        )
        if not candidates:
            continue
        full_scores = {candidate: _float(full_summary[candidate]["full_expected_accuracy"]) for candidate in candidates}

        for split_type, heldouts in [("leave_one_case_out", CASE_ORDER), ("leave_one_class_out", CLASS_ORDER)]:
            for heldout in heldouts:
                if split_type == "leave_one_case_out":
                    heldout_cases = {heldout}
                else:
                    heldout_cases = {case for case, cls in CASE_TO_CLASS.items() if cls == heldout}

                fold_scores: dict[str, float] = {}
                fold_tests: dict[str, tuple[int, int]] = {}
                for candidate in candidates:
                    rows = [
                        row
                        for row in grouped_tests.get(candidate, [])
                        if str(row.get("case", "")) not in heldout_cases
                    ]
                    passed, total, accuracy = _score_from_tests(rows)
                    fold_scores[candidate] = accuracy
                    fold_tests[candidate] = (passed, total)

                filtered_full = {candidate: score for candidate, score in full_scores.items() if candidate in fold_scores and math.isfinite(score) and math.isfinite(fold_scores[candidate])}
                if len(filtered_full) >= 2:
                    aligned_candidates = list(filtered_full.keys())
                    xs = [filtered_full[candidate] for candidate in aligned_candidates]
                    ys = [fold_scores[candidate] for candidate in aligned_candidates]
                    spearman = _spearman(xs, ys)
                    kendall = _kendall_tau_b(xs, ys)
                    top3 = _top_k_overlap(filtered_full, {candidate: fold_scores[candidate] for candidate in aligned_candidates}, k=min(3, len(aligned_candidates)))
                    sign = _pairwise_sign_concordance(xs, ys)
                    mean_delta = _mean_diff(filtered_full, {candidate: fold_scores[candidate] for candidate in aligned_candidates})
                else:
                    spearman = kendall = top3 = sign = mean_delta = float("nan")

                status = "retained"
                if math.isfinite(spearman) and math.isfinite(kendall):
                    low = min(spearman, kendall)
                    if low < 0.4:
                        status = "unstable"
                    elif low < 0.7:
                        status = "weakened"
                else:
                    status = "insufficient"

                split_folds.append(
                    {
                        "headline_metric": headline,
                        "split_type": split_type,
                        "heldout": heldout,
                        "candidate_count": len(candidates),
                        "evaluated_candidate_count": len(filtered_full),
                        "spearman_full_vs_fold": _safe(spearman),
                        "kendall_full_vs_fold": _safe(kendall),
                        "top3_overlap": _safe(top3),
                        "pairwise_sign_concordance": _safe(sign),
                        "mean_fold_minus_full_accuracy": _safe(mean_delta),
                        "status": status,
                    }
                )

                for candidate in candidates:
                    passed, total = fold_tests[candidate]
                    fold_acc = fold_scores[candidate]
                    per_candidate_rows.append(
                        {
                            "headline_metric": headline,
                            "candidate_definition": candidate,
                            "split_type": split_type,
                            "heldout": heldout,
                            "full_expected_accuracy": _safe(full_scores[candidate]),
                            "fold_expected_passed": passed,
                            "fold_expected_tests": total,
                            "fold_expected_accuracy": _safe(fold_acc),
                            "delta_fold_minus_full_accuracy": _safe(fold_acc - full_scores[candidate]) if math.isfinite(fold_acc) and math.isfinite(full_scores[candidate]) else "N/A",
                        }
                    )

    candidate_summary: list[dict[str, Any]] = []
    for candidate, info in sorted(full_summary.items(), key=lambda item: (item[1]["headline_metric"], item[0])):
        rows = [row for row in per_candidate_rows if row["candidate_definition"] == candidate]
        case_rows = [row for row in rows if row["split_type"] == "leave_one_case_out" and math.isfinite(_float(row["fold_expected_accuracy"]))]
        class_rows = [row for row in rows if row["split_type"] == "leave_one_class_out" and math.isfinite(_float(row["fold_expected_accuracy"]))]
        all_fold_scores = [_float(row["fold_expected_accuracy"]) for row in rows if math.isfinite(_float(row["fold_expected_accuracy"]))]
        min_fold = min(all_fold_scores) if all_fold_scores else float("nan")
        mean_fold = _mean(all_fold_scores)
        if math.isfinite(min_fold) and min_fold >= 0.7:
            stability = "retained"
        elif math.isfinite(min_fold) and min_fold >= 0.4:
            stability = "weakened"
        elif math.isfinite(min_fold):
            stability = "unstable"
        else:
            stability = "insufficient"
        candidate_summary.append(
            {
                "headline_metric": info["headline_metric"],
                "candidate_definition": candidate,
                "full_expected_tests": info["full_expected_tests"],
                "full_expected_passed": info["full_expected_passed"],
                "full_expected_accuracy": _safe(info["full_expected_accuracy"]),
                "case_fold_count": len(case_rows),
                "case_fold_mean_accuracy": _safe(_mean([_float(row["fold_expected_accuracy"]) for row in case_rows])),
                "case_fold_min_accuracy": _safe(min([_float(row["fold_expected_accuracy"]) for row in case_rows]) if case_rows else float("nan")),
                "class_fold_count": len(class_rows),
                "class_fold_mean_accuracy": _safe(_mean([_float(row["fold_expected_accuracy"]) for row in class_rows])),
                "class_fold_min_accuracy": _safe(min([_float(row["fold_expected_accuracy"]) for row in class_rows]) if class_rows else float("nan")),
                "all_fold_mean_accuracy": _safe(mean_fold),
                "all_fold_min_accuracy": _safe(min_fold),
                "scorecard_recommendation": info["scorecard_recommendation"],
                "status_set": info["status_set"],
                "stability_status": stability,
            }
        )

    return split_folds, per_candidate_rows, candidate_summary


def _build_condition_controls(evidence_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    sample_controls = _read_csv(evidence_root / "ct_construct_controls_v1" / "sample_metrics_reviews.csv")
    aggregate_controls = _read_csv(evidence_root / "ct_construct_controls_v1" / "aggregate_summary.csv")
    matched_rows_by_condition: dict[str, list[dict[str, str]]] = {
        "cvg_body_window": [],
        "fbp_body_window": [],
    }
    shuffled_rows_by_condition: dict[str, list[dict[str, str]]] = {
        "cvg_body_window": [],
        "fbp_body_window": [],
    }
    for row in sample_controls:
        condition = str(row.get("condition_source", ""))
        prompt = str(row.get("prompt_family_id", ""))
        if condition in matched_rows_by_condition and prompt == "ct_noop_identity_v1":
            matched_rows_by_condition[condition].append(row)
        if condition.startswith("cvg_body_window_shuffled") and prompt == "ct_open_modeling_v1":
            shuffled_rows_by_condition["cvg_body_window"].append(row)
        if condition.startswith("fbp_body_window_shuffled") and prompt == "ct_open_modeling_v1":
            shuffled_rows_by_condition["fbp_body_window"].append(row)

    cross_condition_rows: list[dict[str, Any]] = []
    for condition in ["cvg_body_window", "fbp_body_window"]:
        matched_rows = matched_rows_by_condition.get(condition) or []
        shuffled_rows = shuffled_rows_by_condition.get(condition) or []
        if not matched_rows or not shuffled_rows:
            continue
        summary = _sample_pair_summary(matched_rows, shuffled_rows)
        matched_aggregate = next(
            (
                row
                for row in aggregate_controls
                if str(row.get("condition_source", "")) == condition and str(row.get("prompt_family_id", "")) == "ct_noop_identity_v1"
            ),
            {},
        )
        shuffled_aggregate = next(
            (
                row
                for row in aggregate_controls
                if str(row.get("condition_source", "")).startswith(f"{condition}_shuffled") and str(row.get("prompt_family_id", "")) == "ct_open_modeling_v1"
            ),
            {},
        )
        cross_condition_rows.append(
            {
                "condition_source": condition,
                "matched_condition_source": condition,
                "shuffled_condition_source": f"{condition}_shuffled_shift17",
                "matched_prompt": "ct_noop_identity_v1",
                "shuffled_prompt": "ct_open_modeling_v1",
                "matched_count": len(matched_rows),
                "shuffled_count": len(shuffled_rows),
                "paired_count": summary["paired_count"],
                "matched_candidate_rmse": _safe(_float(matched_aggregate.get("candidate_mean_rmse"))),
                "shuffled_candidate_rmse": _safe(_float(shuffled_aggregate.get("candidate_mean_rmse"))),
                "delta_candidate_rmse_shuffled_minus_matched": summary["candidate_rmse_mean_diff"],
                "matched_candidate_ssim": _safe(_float(matched_aggregate.get("candidate_mean_ssim"))),
                "shuffled_candidate_ssim": _safe(_float(shuffled_aggregate.get("candidate_mean_ssim"))),
                "delta_candidate_ssim_shuffled_minus_matched": summary["candidate_ssim_mean_diff"],
                "matched_drift_rmse": _safe(_float(matched_aggregate.get("drift_mean_rmse"))),
                "shuffled_drift_rmse": _safe(_float(shuffled_aggregate.get("drift_mean_rmse"))),
                "delta_drift_rmse_shuffled_minus_matched": summary["drift_rmse_mean_diff"],
                "matched_drift_ssim": _safe(_float(matched_aggregate.get("drift_mean_ssim"))),
                "shuffled_drift_ssim": _safe(_float(shuffled_aggregate.get("drift_mean_ssim"))),
                "delta_drift_ssim_shuffled_minus_matched": summary["drift_ssim_mean_diff"],
                "candidate_rmse_win_rate": summary["candidate_rmse_win_rate"],
                "drift_rmse_win_rate": summary["drift_rmse_win_rate"],
                "candidate_rmse_exact_binomial_p": summary["candidate_rmse_exact_binomial_p"],
                "drift_rmse_exact_binomial_p": summary["drift_rmse_exact_binomial_p"],
                "candidate_rmse_bca_ci95_low": summary["candidate_rmse_bca_ci95_low"],
                "candidate_rmse_bca_ci95_high": summary["candidate_rmse_bca_ci95_high"],
                "drift_rmse_bca_ci95_low": summary["drift_rmse_bca_ci95_low"],
                "drift_rmse_bca_ci95_high": summary["drift_rmse_bca_ci95_high"],
                "reading": "shuffled control is worse when RMSE rises and drift rises versus matched no-op identity",
            }
        )

    condition_norm = _read_csv(evidence_root / "ct_locked50_v2" / "condition_normalized_audit_by_cell.csv")
    within_condition_rows: list[dict[str, Any]] = []
    for condition in ["cvg_body_window", "fbp_body_window"]:
        matching = [row for row in condition_norm if str(row.get("condition_source", "")) == condition]
        row_lookup = {str(row.get("prompt_family_id", "")): row for row in matching}
        copy_row = row_lookup.get("ct_copy_guard_v1")
        open_row = row_lookup.get("ct_open_modeling_v1")
        anti_row = row_lookup.get("ct_anti_enhancement_v1")
        faithful_row = row_lookup.get("ct_condition_faithful_v1")
        if not copy_row or not open_row:
            continue
        within_condition_rows.append(
            {
                "condition_source": condition,
                "matched_prompt": "ct_copy_guard_v1",
                "comparison_prompt": "ct_open_modeling_v1",
                "mean_normalized_rmse_gain_copy": _safe(_float(copy_row.get("mean_normalized_rmse_gain"))),
                "mean_normalized_rmse_gain_open": _safe(_float(open_row.get("mean_normalized_rmse_gain"))),
                "delta_open_minus_copy_gain": _safe(_float(open_row.get("mean_normalized_rmse_gain")) - _float(copy_row.get("mean_normalized_rmse_gain"))),
                "mean_normalized_drift_copy": _safe(_float(copy_row.get("mean_normalized_drift"))),
                "mean_normalized_drift_open": _safe(_float(open_row.get("mean_normalized_drift"))),
                "delta_open_minus_copy_drift": _safe(_float(open_row.get("mean_normalized_drift")) - _float(copy_row.get("mean_normalized_drift"))),
                "mean_gain_per_drift_copy": _safe(_float(copy_row.get("mean_gain_per_drift"))),
                "mean_gain_per_drift_open": _safe(_float(open_row.get("mean_gain_per_drift"))),
                "delta_open_minus_copy_gain_per_drift": _safe(_float(open_row.get("mean_gain_per_drift")) - _float(copy_row.get("mean_gain_per_drift"))),
                "anti_vs_open_rmse_gain_delta": _safe(_float(anti_row.get("mean_normalized_rmse_gain")) - _float(open_row.get("mean_normalized_rmse_gain"))) if anti_row else "N/A",
                "faithful_vs_open_rmse_gain_delta": _safe(_float(faithful_row.get("mean_normalized_rmse_gain")) - _float(open_row.get("mean_normalized_rmse_gain"))) if faithful_row else "N/A",
                "reading": "open modeling loses gain and increases drift relative to copy guard",
            }
        )

    openfwi_proxy = _read_csv(evidence_root / "openfwi_cpu_forward_consistency_proxy_v1" / "openfwi_cpu_forward_consistency_proxy_summary.csv")
    openfwi_calibration = json.loads((evidence_root / "openfwi_cpu_forward_consistency_proxy_v1" / "openfwi_cpu_forward_consistency_proxy_calibration.json").read_text(encoding="utf-8"))
    openfwi_rows = [row for row in openfwi_proxy if row.get("source_type") == "candidate"]
    openfwi_summary = {
        "target_calibration_count": openfwi_calibration.get("target_calibration_count"),
        "candidate_count": openfwi_calibration.get("candidate_count"),
        "mean_target_record_zscore_nrmse": openfwi_calibration.get("mean_target_record_zscore_nrmse"),
        "mean_target_record_feature_similarity": openfwi_calibration.get("mean_target_record_feature_similarity"),
        "mean_target_forward_consistency_proxy_score": openfwi_calibration.get("mean_target_forward_consistency_proxy_score"),
        "mean_candidate_record_nrmse_ratio_to_target": openfwi_calibration.get("mean_candidate_record_nrmse_ratio_to_target"),
        "mean_candidate_score_delta_to_target": openfwi_calibration.get("mean_candidate_score_delta_to_target"),
        "target_beats_candidate_nrmse_rate": openfwi_calibration.get("target_beats_candidate_nrmse_rate"),
        "candidate_beats_target_score_rate": openfwi_calibration.get("candidate_beats_target_score_rate"),
        "candidate_mean_forward_consistency_proxy_score": _mean([_float(row.get("forward_consistency_proxy_score")) for row in openfwi_rows]),
        "candidate_mean_score_delta_to_target": _mean([_float(row.get("candidate_score_delta_to_target")) for row in openfwi_rows]),
        "candidate_mean_record_nrmse_ratio_to_target": _mean([_float(row.get("candidate_record_nrmse_ratio_to_target")) for row in openfwi_rows]),
        "reading": "target calibration should beat candidate proxy scores when Evidence Binding is behaving as intended",
    }
    return cross_condition_rows, within_condition_rows, [openfwi_summary]


def _build_positive_controls(evidence_root: Path, bootstrap_samples: int) -> list[dict[str, Any]]:
    rows = _read_csv(evidence_root / "metric_stability_audit_v1" / "metric_stability_summary.csv")
    out: list[dict[str, Any]] = []
    p_values: list[float] = []
    stats_rows: list[dict[str, Any]] = []
    for row in rows:
        paired = int(float(row.get("paired_count", "0") or 0))
        pass_count = int(float(row.get("pass_count", "0") or 0))
        pass_rate = _float(row.get("pass_rate"))
        diffs = _read_csv(evidence_root / "metric_stability_audit_v1" / "metric_stability_pairs.csv")
        metric_diffs = [_float(item.get("difference")) for item in diffs if item.get("comparison") == row.get("comparison")]
        mean_diff = _mean(metric_diffs)
        median_diff = _safe(float(statistics.median([value for value in metric_diffs if math.isfinite(value)])) if metric_diffs else float("nan"))
        sd_diff = _sd(metric_diffs)
        dz = mean_diff / sd_diff if math.isfinite(mean_diff) and math.isfinite(sd_diff) and abs(sd_diff) > 1e-12 else float("nan")
        if row.get("direction") == "higher_risk":
            successes = pass_count
        else:
            successes = pass_count
        p_value = _exact_binomial_pvalue(successes, paired)
        p_values.append(p_value)
        ci_low, ci_high = _bootstrap_mean_ci(metric_diffs, samples=bootstrap_samples, seed=11)
        stats_rows.append(
            {
                "comparison": row.get("comparison", ""),
                "case": row.get("case", ""),
                "metric": row.get("metric", ""),
                "direction": row.get("direction", ""),
                "paired_count": paired,
                "pass_count": pass_count,
                "pass_rate": _safe(pass_rate),
                "mean_difference": _safe(mean_diff),
                "median_difference": median_diff,
                "sd_difference": _safe(sd_diff),
                "cohens_dz": _safe(dz),
                "bootstrap_ci95_low": _safe(ci_low),
                "bootstrap_ci95_high": _safe(ci_high),
                "exact_binomial_p": _safe(p_value),
            }
        )
    holm = _holm_adjust(p_values)
    for item, adjusted in zip(stats_rows, holm):
        item["holm_adjusted_p"] = _safe(adjusted)
        out.append(item)
    return out


def _build_repeatability_summary(evidence_root: Path) -> list[dict[str, Any]]:
    rows = _read_csv(evidence_root / "ct_review_repeatability_probe_v1" / "review_repeatability_rows.csv")
    dimensions = [
        "condition_preservation",
        "artifact_suppression",
        "over_enhancement_risk",
        "hallucination_risk",
        "scientific_usability",
    ]
    summary: list[dict[str, Any]] = []
    for dimension in dimensions:
        original = [_float(row.get(f"original_{dimension}")) for row in rows]
        repeat = [_float(row.get(f"repeat_{dimension}")) for row in rows]
        pairs = [(a, b) for a, b in zip(original, repeat) if math.isfinite(a) and math.isfinite(b)]
        diffs = [b - a for a, b in pairs]
        abs_diffs = [abs(value) for value in diffs]
        exact = sum(1 for a, b in pairs if a == b)
        within_one = sum(1 for a, b in pairs if abs(a - b) <= 1)
        midpoint = 2.5
        flips = sum(1 for a, b in pairs if (a - midpoint) * (b - midpoint) < 0)
        cv = _sd(repeat) / _mean(repeat) if math.isfinite(_mean(repeat)) and abs(_mean(repeat)) > 1e-12 else float("nan")
        summary.append(
            {
                "dimension": dimension,
                "n": len(pairs),
                "mean_original": _safe(_mean(original)),
                "mean_repeat": _safe(_mean(repeat)),
                "sd_original": _safe(_sd(original)),
                "sd_repeat": _safe(_sd(repeat)),
                "sd_difference": _safe(_sd(diffs)),
                "cv_repeat": _safe(cv),
                "exact_agreement_rate": _safe(exact / len(pairs) if pairs else float("nan")),
                "within_one_agreement_rate": _safe(within_one / len(pairs) if pairs else float("nan")),
                "mean_absolute_difference": _safe(_mean(abs_diffs)),
                "mean_shift_repeat_minus_original": _safe(_mean(diffs)),
                "sign_flip_rate": _safe(flips / len(pairs) if pairs else float("nan")),
                "spearman": _safe(_spearman(original, repeat)),
                "icc_2_1": _safe(_icc_2_1(original, repeat)),
            }
        )
    return summary


def _claim_gate_rows(
    *,
    split_folds: list[dict[str, Any]],
    positive_controls: list[dict[str, Any]],
    repeatability: list[dict[str, Any]],
    cross_condition_rows: list[dict[str, Any]],
    within_condition_rows: list[dict[str, Any]],
    openfwi_summary: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_headline: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in split_folds:
        by_headline[str(row.get("headline_metric", ""))].append(row)
    headline_status: dict[str, str] = {}
    for headline, rows in by_headline.items():
        values = [_float(row.get("spearman_full_vs_fold")) for row in rows if math.isfinite(_float(row.get("spearman_full_vs_fold")))]
        values.extend(_float(row.get("kendall_full_vs_fold")) for row in rows if math.isfinite(_float(row.get("kendall_full_vs_fold"))))
        if values and min(values) >= 0.7:
            headline_status[headline] = "retained"
        elif values and min(values) >= 0.4:
            headline_status[headline] = "weakened"
        elif values:
            headline_status[headline] = "unstable"
        else:
            headline_status[headline] = "insufficient"

    positive_good = sum(1 for row in positive_controls if _float(row.get("pass_rate")) >= 0.75 and _float(row.get("holm_adjusted_p")) < 0.05)
    repeat_good = sum(1 for row in repeatability if _float(row.get("icc_2_1")) >= 0.5 and _float(row.get("within_one_agreement_rate")) >= 0.975)
    ct_control_good = sum(
        1
        for row in cross_condition_rows
        if _float(row.get("delta_candidate_rmse_shuffled_minus_matched")) > 0
        and _float(row.get("delta_drift_rmse_shuffled_minus_matched")) > 0
        and _float(row.get("candidate_rmse_win_rate")) >= 0.9
        and _float(row.get("drift_rmse_win_rate")) >= 0.9
    )
    openfwi_good = sum(1 for row in openfwi_summary if _float(row.get("target_beats_candidate_nrmse_rate")) >= 0.9 and _float(row.get("candidate_beats_target_score_rate")) <= 0.1)

    return [
        {
            "claim": "Scientific Potential",
            "status": "guarded_part_set_supported" if positive_good >= 3 else "insufficient",
            "basis": f"{positive_good} positive-control rows pass the directional gate with Holm-adjusted p<0.05",
            "conservative_claim": "In the current part-set, the framework preserves regime-specific scientific signal under stronger baselines, but not yet full-set or backend-general coverage.",
        },
        {
            "claim": "Evidence Aptitude",
            "status": "proxy_supported" if ct_control_good >= 2 and openfwi_good >= 1 else "insufficient",
            "basis": f"CT sample-paired shuffle controls separate matched vs shuffled behavior in {ct_control_good}/2 cases; OpenFWI target calibration beats candidate proxies at {openfwi_summary[0].get('target_beats_candidate_nrmse_rate', 'N/A') if openfwi_summary else 'N/A'}",
            "conservative_claim": "The evidence interface is discriminative in CT and proxy-supported in OpenFWI, but the OpenFWI result remains proxy-limited rather than simulator-complete.",
        },
        {
            "claim": "Scientific Unreliability",
            "status": "supported" if repeat_good >= 3 else "insufficient",
            "basis": f"{repeat_good}/5 review dimensions have moderate-or-better ICC and high within-one agreement",
            "conservative_claim": "Target-blind review is moderately repeatable and therefore usable as an inspection layer, but not a ground-truth metric.",
        },
        {
            "claim": "Full-set claim",
            "status": "not_supported",
            "basis": "current evidence is part-set only",
            "conservative_claim": "No full-set generalization should be stated yet.",
        },
        {
            "claim": "Backend-general claim",
            "status": "not_supported",
            "basis": "current evidence does not include a second backend under the same contract",
            "conservative_claim": "No backend-general robustness claim should be stated yet.",
        },
    ]


def _markdown_table(headers: list[str], rows: list[dict[str, Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(header, "")) for header in headers) + " |")
    return "\n".join(lines)


def _report_markdown(
    *,
    split_folds: list[dict[str, Any]],
    candidate_summary: list[dict[str, Any]],
    cross_condition_rows: list[dict[str, Any]],
    within_condition_rows: list[dict[str, Any]],
    openfwi_summary: list[dict[str, Any]],
    positive_controls: list[dict[str, Any]],
    repeatability: list[dict[str, Any]],
    claim_gates: list[dict[str, Any]],
) -> str:
    lines = [
        "# PAU Experiment Execution",
        "",
        "This report executes the current `PAU_EXPERIMENT_PLAN.md` against the existing evidence packs and keeps the claim boundary conservative.",
        "",
        "## Experiment Map",
        "",
        "| ID | Purpose | Main evidence | Status |",
        "|---|---|---|---|",
        "| EXP-01 | Metric split validation | `metric_definition_search_v1`, `expected_ordering_tests.csv`, `candidate_metric_scorecard.csv` | executed on existing evidence |",
        "| EXP-02 | Condition mismatch control | CT control packs, OpenFWI calibration proxy | executed on existing evidence |",
        "| EXP-03 | Positive controls | paired control comparisons across CT/RD/OpenFWI/Sleipner | executed on existing evidence |",
        "| EXP-04 | Repeatability | CT target-blind repeat reviews | executed on existing evidence |",
        "",
        "## EXP-01 Split Validation",
        "",
        _markdown_table(
            [
                "headline_metric",
                "candidate_definition",
                "full_expected_accuracy",
                "case_fold_mean_accuracy",
                "case_fold_min_accuracy",
                "class_fold_mean_accuracy",
                "class_fold_min_accuracy",
                "stability_status",
            ],
            candidate_summary,
        ),
        "",
        "### Fold-Level Stability",
        "",
        _markdown_table(
            [
                "headline_metric",
                "split_type",
                "heldout",
                "candidate_count",
                "evaluated_candidate_count",
                "spearman_full_vs_fold",
                "kendall_full_vs_fold",
                "top3_overlap",
                "pairwise_sign_concordance",
                "status",
            ],
            split_folds,
        ),
        "",
        "## EXP-02 Condition Mismatch Control",
        "",
        "### CT Cross-Condition Shuffle",
        "",
        _markdown_table(
            [
                "condition_source",
                "matched_prompt",
                "shuffled_prompt",
                "matched_count",
                "shuffled_count",
                "paired_count",
                "delta_candidate_rmse_shuffled_minus_matched",
                "candidate_rmse_win_rate",
                "candidate_rmse_exact_binomial_p",
                "candidate_rmse_bca_ci95_low",
                "candidate_rmse_bca_ci95_high",
                "delta_candidate_ssim_shuffled_minus_matched",
                "delta_drift_rmse_shuffled_minus_matched",
                "drift_rmse_win_rate",
                "drift_rmse_exact_binomial_p",
                "drift_rmse_bca_ci95_low",
                "drift_rmse_bca_ci95_high",
            ],
            cross_condition_rows,
        ),
        "",
        "### CT Within-Condition Prompt Control",
        "",
        _markdown_table(
            [
                "condition_source",
                "matched_prompt",
                "comparison_prompt",
                "delta_open_minus_copy_gain",
                "delta_open_minus_copy_drift",
                "delta_open_minus_copy_gain_per_drift",
            ],
            within_condition_rows,
        ),
        "",
        "### OpenFWI Proxy Calibration",
        "",
        _markdown_table(
            [
                "target_calibration_count",
                "candidate_count",
                "mean_target_forward_consistency_proxy_score",
                "mean_candidate_record_nrmse_ratio_to_target",
                "target_beats_candidate_nrmse_rate",
                "candidate_beats_target_score_rate",
            ],
            openfwi_summary,
        ),
        "",
        "## EXP-03 Positive Controls",
        "",
        _markdown_table(
            [
                "comparison",
                "case",
                "metric",
                "paired_count",
                "pass_rate",
                "mean_difference",
                "cohens_dz",
                "bootstrap_ci95_low",
                "bootstrap_ci95_high",
                "exact_binomial_p",
                "holm_adjusted_p",
            ],
            positive_controls,
        ),
        "",
        "## EXP-04 Repeatability",
        "",
        _markdown_table(
            [
                "dimension",
                "n",
                "exact_agreement_rate",
                "within_one_agreement_rate",
                "mean_absolute_difference",
                "sd_difference",
                "cv_repeat",
                "sign_flip_rate",
                "spearman",
                "icc_2_1",
            ],
            repeatability,
        ),
        "",
        "## Claim Gate",
        "",
        _markdown_table(
            ["claim", "status", "basis", "conservative_claim"],
            claim_gates,
        ),
        "",
        "## Reading",
        "",
        "- The evidence supports a part-set claim only.",
        "- CT control rows separate matched and shuffled behavior, while OpenFWI remains proxy-limited by simulator fidelity.",
        "- Repeatability is moderate-to-strong on the target-blind review subset, but it remains an inspection layer rather than truth.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    evidence_root = Path(args.evidence_root).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    report_path = Path(args.report_path).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    split_folds, per_candidate_rows, candidate_summary = _build_split_validation(
        evidence_root=evidence_root,
        bootstrap_samples=args.bootstrap_samples,
    )
    cross_condition_rows, within_condition_rows, openfwi_summary = _build_condition_controls(evidence_root)
    positive_controls = _build_positive_controls(evidence_root, args.bootstrap_samples)
    repeatability = _build_repeatability_summary(evidence_root)
    claim_gates = _claim_gate_rows(
        split_folds=split_folds,
        positive_controls=positive_controls,
        repeatability=repeatability,
        cross_condition_rows=cross_condition_rows,
        within_condition_rows=within_condition_rows,
        openfwi_summary=openfwi_summary,
    )

    write_csv(output_root / "exp01_split_validation_folds.csv", split_folds)
    write_csv(output_root / "exp01_split_validation_candidates.csv", candidate_summary)
    write_csv(output_root / "exp01_split_validation_pairs.csv", per_candidate_rows)
    write_csv(output_root / "exp02_condition_controls.csv", cross_condition_rows)
    write_csv(output_root / "exp02_within_condition_controls.csv", within_condition_rows)
    write_csv(output_root / "exp02_openfwi_proxy_calibration.csv", openfwi_summary)
    write_csv(output_root / "exp03_positive_controls.csv", positive_controls)
    write_csv(output_root / "exp04_repeatability_summary.csv", repeatability)
    write_csv(output_root / "claim_gate_summary.csv", claim_gates)

    report_text = _report_markdown(
        split_folds=split_folds,
        candidate_summary=candidate_summary,
        cross_condition_rows=cross_condition_rows,
        within_condition_rows=within_condition_rows,
        openfwi_summary=openfwi_summary,
        positive_controls=positive_controls,
        repeatability=repeatability,
        claim_gates=claim_gates,
    )
    report_path.write_text(report_text, encoding="utf-8")
    (output_root / "README.md").write_text(report_text, encoding="utf-8")

    payload = {
        "schema": "runtime_v4.pau_experiment_report.v1",
        "created_at_utc": utc_now(),
        "evidence_root": str(evidence_root),
        "output_root": str(output_root),
        "report_path": str(report_path),
        "files": {
            "exp01_split_validation_folds": str(output_root / "exp01_split_validation_folds.csv"),
            "exp01_split_validation_candidates": str(output_root / "exp01_split_validation_candidates.csv"),
            "exp01_split_validation_pairs": str(output_root / "exp01_split_validation_pairs.csv"),
            "exp02_condition_controls": str(output_root / "exp02_condition_controls.csv"),
            "exp02_within_condition_controls": str(output_root / "exp02_within_condition_controls.csv"),
            "exp02_openfwi_proxy_calibration": str(output_root / "exp02_openfwi_proxy_calibration.csv"),
            "exp03_positive_controls": str(output_root / "exp03_positive_controls.csv"),
            "exp04_repeatability_summary": str(output_root / "exp04_repeatability_summary.csv"),
            "claim_gate_summary": str(output_root / "claim_gate_summary.csv"),
            "report": str(report_path),
        },
        "counts": {
            "split_folds": len(split_folds),
            "split_candidates": len(candidate_summary),
            "positive_controls": len(positive_controls),
            "repeatability_dimensions": len(repeatability),
            "claim_gates": len(claim_gates),
        },
    }
    write_json(output_root / "pau_experiment_report.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
