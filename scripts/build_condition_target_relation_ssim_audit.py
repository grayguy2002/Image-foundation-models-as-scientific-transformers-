from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import sys
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime_v4.metrics.image import ssim as image_ssim
from runtime_v4.core.io import utc_now, write_json
from runtime_v4.reports.csv import write_csv


CASE_ORDER = [
    "case1_ct_same_modality_inverse",
    "case2_reaction_diffusion_temporal",
    "case3_openfwi_cross_modal_inverse",
    "case4_sleipner_field_timelapse",
]

CASE_LABELS = {
    "case1_ct_same_modality_inverse": "CT same-modality reconstruction",
    "case2_reaction_diffusion_temporal": "Reaction-diffusion forecasting",
    "case3_openfwi_cross_modal_inverse": "OpenFWI dual-modal inversion",
    "case4_sleipner_field_timelapse": "Sleipner time-lapse forecasting",
}

METRIC_FIELDS = [
    "condition_binding_score",
    "condition_change_cost",
    "target_fidelity_score",
    "target_gain_score",
]

PAIRWISE_DIRECTIONS = {
    "condition_binding_score": "higher_better",
    "condition_change_cost": "lower_better",
    "target_fidelity_score": "higher_better",
    "target_gain_score": "higher_better",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build an SSIM-based condition-target relation audit from local evidence packs.")
    parser.add_argument(
        "--ct-root",
        default=str(Path(__file__).resolve().parents[1] / "evidence_packs" / "ct_locked50_v2"),
        help="Directory containing CT locked50 sample_metrics_reviews.csv.",
    )
    parser.add_argument(
        "--multi-root",
        default=str(Path(__file__).resolve().parents[1] / "evidence_packs" / "multicase_partset_radar_v1"),
        help="Directory containing sample_metrics_reviews.csv for the four-case part-set.",
    )
    parser.add_argument(
        "--sample-profile-root",
        default=str(Path(__file__).resolve().parents[1] / "evidence_packs" / "sample_metric_profiles_v1"),
        help="Directory containing sample_metric_profiles.csv.",
    )
    parser.add_argument(
        "--openfwi-prior-root",
        default=str(Path(__file__).resolve().parents[1] / "evidence_packs" / "openfwi_prior_baseline_v1"),
        help="Directory containing openfwi prior baseline rows.",
    )
    parser.add_argument(
        "--openfwi-proxy-root",
        default=str(Path(__file__).resolve().parents[1] / "evidence_packs" / "openfwi_cpu_forward_consistency_proxy_v1"),
        help="Directory containing OpenFWI proxy rows.",
    )
    parser.add_argument(
        "--openfwi-dataset-root",
        default="/Users/gary/Desktop/AGM/dataset/openfwi_velocity_100/runtime_v4_prepared",
        help="OpenFWI dataset root with manifest.jsonl and velocity_model_npy entries.",
    )
    parser.add_argument(
        "--output-root",
        default=str(Path(__file__).resolve().parents[1] / "evidence_packs" / "condition_target_relation_ssim_v1"),
        help="Directory for the SSIM audit outputs.",
    )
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


def _median(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return float(statistics.median(finite)) if finite else float("nan")


def _sd(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return float(statistics.stdev(finite)) if len(finite) >= 2 else float("nan")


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


def _exact_binomial_pvalue(successes: int, trials: int) -> float:
    if trials <= 0:
        return float("nan")
    cutoff = min(successes, trials - successes)
    extreme = sum(math.comb(trials, k) for k in range(0, cutoff + 1))
    return min(1.0, 2.0 * extreme / (2**trials))


def _bootstrap_mean_ci(values: list[float], *, samples: int = 2000, seed: int = 7) -> tuple[float, float]:
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return float("nan"), float("nan")
    if len(finite) == 1:
        return finite[0], finite[0]
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(samples):
        sample = [finite[rng.randrange(len(finite))] for _ in range(len(finite))]
        draws.append(statistics.mean(sample))
    draws.sort()
    low = draws[int(0.025 * (len(draws) - 1))]
    high = draws[int(0.975 * (len(draws) - 1))]
    return low, high


def _group(rows: list[dict[str, Any]], keys: list[str]) -> dict[tuple[str, ...], list[dict[str, Any]]]:
    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(tuple(str(row.get(key, "")) for key in keys), []).append(row)
    return grouped


def _read_manifest(dataset_root: Path) -> dict[int, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in (dataset_root / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return {int(row.get("index", index)): row for index, row in enumerate(rows)}


def _resolve_path(dataset_root: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return dataset_root / path


def _load_velocity(path: Path) -> np.ndarray:
    arr = np.asarray(np.load(path), dtype=np.float32)
    arr = np.squeeze(arr)
    if arr.ndim != 2:
        raise ValueError(f"unsupported_velocity_shape:{path}:{arr.shape}")
    return arr


def _normalize_velocity(arr: np.ndarray) -> np.ndarray:
    return np.asarray(np.clip((np.asarray(arr, dtype=np.float32) - 1500.0) / 3000.0, 0.0, 1.0), dtype=np.float32)


def _load_rgb(path: Path, *, size: int) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    if image.size != (size, size):
        image = image.resize((size, size), Image.Resampling.BICUBIC)
    return np.asarray(image, dtype=np.float32) / 255.0


def _decode_rainbow_velocity(rgb: np.ndarray, rainbow: np.ndarray) -> np.ndarray:
    colors = np.asarray(rainbow[:, :3], dtype=np.float32)
    flat = np.asarray(rgb, dtype=np.float32).reshape(-1, 3)
    dist2 = np.sum(np.square(flat[:, None, :] - colors[None, :, :]), axis=2)
    index = np.argmin(dist2, axis=1).astype(np.float32)
    velocity = 1500.0 + (index.reshape(rgb.shape[:2]) / 255.0) * 3000.0
    return velocity.astype(np.float32)


def _depth_profile_prior(pool: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    profile = np.mean(pool, axis=(0, 2))
    return np.asarray(np.tile(profile[:, None], (1, shape[1])), dtype=np.float32)


def _build_openfwi_prior_ssim_lookup(
    *,
    dataset_root: Path,
    sample_indices: list[int],
    target_by_index: dict[int, np.ndarray],
) -> dict[int, float]:
    records = _read_manifest(dataset_root)
    all_indices = sorted(records)
    sample_set = set(sample_indices)
    velocity_by_index = {index: _load_velocity(_resolve_path(dataset_root, str(records[index]["velocity_model_npy"])).expanduser().resolve()) for index in all_indices}
    shape = next(iter(velocity_by_index.values())).shape
    prior_ssim_by_index: dict[int, float] = {}
    for index in sample_indices:
        record = records[index]
        pool_indices = [
            item
            for item in all_indices
            if item not in sample_set and str(records[item].get("difficulty")) == str(record.get("difficulty"))
        ]
        if not pool_indices:
            pool_indices = [item for item in all_indices if item not in sample_set]
        pool = np.stack([velocity_by_index[item] for item in pool_indices], axis=0)
        prior = _depth_profile_prior(pool, shape)
        prior_ssim_by_index[index] = float(image_ssim(_normalize_velocity(prior), _normalize_velocity(target_by_index[index])))
    return prior_ssim_by_index


def _load_csv_map(rows: list[dict[str, str]], keys: list[str]) -> dict[tuple[str, ...], dict[str, str]]:
    out: dict[tuple[str, ...], dict[str, str]] = {}
    for row in rows:
        out[tuple(str(row.get(key, "")) for key in keys)] = row
    return out


def _sample_rows(
    *,
    multi_rows: list[dict[str, str]],
    ct_rows: list[dict[str, str]],
    profile_rows: list[dict[str, str]],
    proxy_rows: list[dict[str, str]],
    openfwi_prior_ssim_by_index: dict[int, float],
    openfwi_candidate_ssim_by_index: dict[int, float],
) -> list[dict[str, Any]]:
    profile_map = _load_csv_map(profile_rows, ["case", "prompt_family_id", "index"])
    proxy_map = _load_csv_map(proxy_rows, ["prompt_family_id", "index"])
    out: list[dict[str, Any]] = []
    for row in ct_rows:
        case = "case1_ct_same_modality_inverse"
        prompt_family_id = str(row.get("prompt_family_id", ""))
        index = str(row.get("index", ""))
        condition_ssim = _float(row.get("condition_ssim"))
        candidate_ssim = _float(row.get("candidate_ssim"))
        drift_ssim = _float(row.get("drift_ssim"))
        out.append(
            {
                "case": case,
                "case_label": CASE_LABELS.get(case, case),
                "regime": row.get("regime", ""),
                "run_id": row.get("run_id", ""),
                "task": row.get("task", ""),
                "condition_source": row.get("condition_source", ""),
                "prompt_family_id": prompt_family_id,
                "prompt_family": row.get("prompt_family", ""),
                "intervention": row.get("intervention", ""),
                "candidate_name": row.get("candidate_name", ""),
                "index": index,
                "sample_id": str(row.get("sample_id", "")),
                "condition_binding_score": _safe(drift_ssim),
                "condition_change_cost": _safe(1.0 - drift_ssim),
                "target_fidelity_score": _safe(candidate_ssim),
                "target_gain_score": _safe(candidate_ssim - condition_ssim),
                "condition_binding_z": "N/A",
                "condition_change_cost_z": "N/A",
                "target_fidelity_z": "N/A",
                "target_gain_z": "N/A",
                "condition_ssim": _safe(condition_ssim),
                "candidate_ssim": _safe(candidate_ssim),
                "drift_ssim": _safe(drift_ssim),
            }
        )
    for row in multi_rows:
        case = str(row.get("case", ""))
        prompt_family_id = str(row.get("prompt_family_id", ""))
        index = str(row.get("index", ""))
        sample_id = str(row.get("sample_id", ""))
        if case == "case3_openfwi_cross_modal_inverse":
            profile_row = profile_map.get(("openfwi_velocity_inversion", prompt_family_id, index), {})
            proxy_row = proxy_map.get((prompt_family_id, index), {})
            openfwi_index = int(index)
            target_ssim = openfwi_candidate_ssim_by_index.get(openfwi_index, float("nan"))
            prior_ssim = openfwi_prior_ssim_by_index.get(openfwi_index, float("nan"))
            out.append(
                {
                    "case": case,
                    "case_label": CASE_LABELS.get(case, case),
                    "regime": row.get("regime", ""),
                    "run_id": row.get("run_id", ""),
                    "task": row.get("task", ""),
                    "condition_source": row.get("condition_source", ""),
                    "prompt_family_id": prompt_family_id,
                    "prompt_family": row.get("prompt_family", ""),
                    "intervention": row.get("intervention", ""),
                    "candidate_name": row.get("candidate_name", ""),
                    "index": index,
                    "sample_id": sample_id,
                "condition_binding_score": _safe(-abs(_float(proxy_row.get("candidate_score_delta_to_target")))),
                    "condition_change_cost": _safe(abs(_float(profile_row.get("transformation_magnitude")))),
                    "target_fidelity_score": _safe(target_ssim),
                    "target_gain_score": _safe(target_ssim - prior_ssim),
                    "condition_binding_z": "N/A",
                    "condition_change_cost_z": "N/A",
                    "target_fidelity_z": "N/A",
                    "target_gain_z": "N/A",
                }
            )
            continue
        condition_ssim = _float(row.get("condition_ssim"))
        candidate_ssim = _float(row.get("candidate_ssim"))
        drift_ssim = _float(row.get("drift_ssim"))
        out.append(
            {
                "case": case,
                "case_label": CASE_LABELS.get(case, case),
                "regime": row.get("regime", ""),
                "run_id": row.get("run_id", ""),
                "task": row.get("task", ""),
                "condition_source": row.get("condition_source", ""),
                "prompt_family_id": prompt_family_id,
                "prompt_family": row.get("prompt_family", ""),
                "intervention": row.get("intervention", ""),
                "candidate_name": row.get("candidate_name", ""),
                "index": index,
                "sample_id": sample_id,
                "condition_binding_score": _safe(drift_ssim),
                "condition_change_cost": _safe(1.0 - drift_ssim),
                "target_fidelity_score": _safe(candidate_ssim),
                "target_gain_score": _safe(candidate_ssim - condition_ssim),
                "condition_binding_z": "N/A",
                "condition_change_cost_z": "N/A",
                "target_fidelity_z": "N/A",
                "target_gain_z": "N/A",
                "condition_ssim": _safe(condition_ssim),
                "candidate_ssim": _safe(candidate_ssim),
                "drift_ssim": _safe(drift_ssim),
            }
        )
    return out


def _attach_within_case_zscores(rows: list[dict[str, Any]]) -> None:
    groups = _group(rows, ["case"])
    for _, items in groups.items():
        for field, z_field in [
            ("condition_binding_score", "condition_binding_z"),
            ("condition_change_cost", "condition_change_cost_z"),
            ("target_fidelity_score", "target_fidelity_z"),
            ("target_gain_score", "target_gain_z"),
        ]:
            values = [_float(row.get(field)) for row in items]
            mean = _mean(values)
            sd = _sd(values)
            if not math.isfinite(sd) or sd <= 1e-12:
                for row in items:
                    row[z_field] = 0.0 if math.isfinite(_float(row.get(field))) else "N/A"
                continue
            for row in items:
                value = _float(row.get(field))
                row[z_field] = _safe((value - mean) / sd) if math.isfinite(value) else "N/A"

        for row in items:
            cbz = _float(row.get("condition_binding_z"))
            tgz = _float(row.get("target_gain_z"))
            if math.isfinite(cbz) and math.isfinite(tgz):
                if cbz >= 0 and tgz >= 0:
                    label = "high_binding_high_gain"
                elif cbz >= 0 and tgz < 0:
                    label = "high_binding_low_gain"
                elif cbz < 0 and tgz >= 0:
                    label = "low_binding_high_gain"
                else:
                    label = "low_binding_low_gain"
            else:
                label = "undefined"
            row["joint_high_class"] = label


def _correlation_payload(xs: list[float], ys: list[float]) -> dict[str, Any]:
    pairs = [(x, y) for x, y in zip(xs, ys) if math.isfinite(x) and math.isfinite(y)]
    return {
        "n": len(pairs),
        "pearson": _safe(_pearson(xs, ys)),
        "spearman": _safe(_spearman(xs, ys)),
    }


def _summary_rows(rows: list[dict[str, Any]], keys: list[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for group_key, items in sorted(_group(rows, keys).items()):
        record: dict[str, Any] = {name: value for name, value in zip(keys, group_key)}
        record["n"] = len(items)
        for field in METRIC_FIELDS + ["condition_binding_z", "condition_change_cost_z", "target_fidelity_z", "target_gain_z"]:
            values = [_float(row.get(field)) for row in items]
            record[f"mean_{field}"] = _safe(_mean(values))
            record[f"median_{field}"] = _safe(_median(values))
        record.update(
            {
                "binding_vs_target_fidelity_pearson": _correlation_payload(
                    [_float(row.get("condition_binding_score")) for row in items],
                    [_float(row.get("target_fidelity_score")) for row in items],
                )["pearson"],
                "binding_vs_target_fidelity_spearman": _correlation_payload(
                    [_float(row.get("condition_binding_score")) for row in items],
                    [_float(row.get("target_fidelity_score")) for row in items],
                )["spearman"],
                "binding_vs_target_gain_pearson": _correlation_payload(
                    [_float(row.get("condition_binding_score")) for row in items],
                    [_float(row.get("target_gain_score")) for row in items],
                )["pearson"],
                "binding_vs_target_gain_spearman": _correlation_payload(
                    [_float(row.get("condition_binding_score")) for row in items],
                    [_float(row.get("target_gain_score")) for row in items],
                )["spearman"],
                "cost_vs_target_fidelity_pearson": _correlation_payload(
                    [_float(row.get("condition_change_cost")) for row in items],
                    [_float(row.get("target_fidelity_score")) for row in items],
                )["pearson"],
                "cost_vs_target_fidelity_spearman": _correlation_payload(
                    [_float(row.get("condition_change_cost")) for row in items],
                    [_float(row.get("target_fidelity_score")) for row in items],
                )["spearman"],
                "cost_vs_target_gain_pearson": _correlation_payload(
                    [_float(row.get("condition_change_cost")) for row in items],
                    [_float(row.get("target_gain_score")) for row in items],
                )["pearson"],
                "cost_vs_target_gain_spearman": _correlation_payload(
                    [_float(row.get("condition_change_cost")) for row in items],
                    [_float(row.get("target_gain_score")) for row in items],
                )["spearman"],
            }
        )
        binding_high = sum(1 for row in items if math.isfinite(_float(row.get("condition_binding_z"))) and _float(row.get("condition_binding_z")) >= 0)
        gain_high = sum(1 for row in items if math.isfinite(_float(row.get("target_gain_z"))) and _float(row.get("target_gain_z")) >= 0)
        cost_low = sum(1 for row in items if math.isfinite(_float(row.get("condition_change_cost_z"))) and _float(row.get("condition_change_cost_z")) <= 0)
        joint_high = sum(
            1
            for row in items
            if math.isfinite(_float(row.get("condition_binding_z")))
            and math.isfinite(_float(row.get("target_gain_z")))
            and _float(row.get("condition_binding_z")) >= 0
            and _float(row.get("target_gain_z")) >= 0
        )
        efficient_high = sum(
            1
            for row in items
            if math.isfinite(_float(row.get("condition_change_cost_z")))
            and math.isfinite(_float(row.get("target_gain_z")))
            and _float(row.get("condition_change_cost_z")) <= 0
            and _float(row.get("target_gain_z")) >= 0
        )
        out_counts = {
            "binding_high_rate": binding_high / len(items) if items else float("nan"),
            "target_gain_high_rate": gain_high / len(items) if items else float("nan"),
            "cost_low_rate": cost_low / len(items) if items else float("nan"),
            "joint_high_rate": joint_high / len(items) if items else float("nan"),
            "efficient_high_rate": efficient_high / len(items) if items else float("nan"),
            "high_binding_high_gain_count": sum(1 for row in items if row["joint_high_class"] == "high_binding_high_gain"),
            "high_binding_low_gain_count": sum(1 for row in items if row["joint_high_class"] == "high_binding_low_gain"),
            "low_binding_high_gain_count": sum(1 for row in items if row["joint_high_class"] == "low_binding_high_gain"),
            "low_binding_low_gain_count": sum(1 for row in items if row["joint_high_class"] == "low_binding_low_gain"),
        }
        for key, value in out_counts.items():
            record[key] = _safe(float(value)) if isinstance(value, (int, float)) else value
        out.append(record)
    return out


def _pairwise_summary(rows: list[dict[str, Any]], *, bootstrap_samples: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    grouped = _group(rows, ["case", "condition_source"])
    for (case, condition_source), items in sorted(grouped.items()):
        prompt_map = _group(items, ["prompt_family_id"])
        prompt_families = sorted(prompt_map)
        for left_key, right_key in combinations(prompt_families, 2):
            left_prompt = left_key[0]
            right_prompt = right_key[0]
            left_rows = {str(row.get("sample_id", "")): row for row in prompt_map[left_key] if str(row.get("sample_id", ""))}
            right_rows = {str(row.get("sample_id", "")): row for row in prompt_map[right_key] if str(row.get("sample_id", ""))}
            paired_ids = sorted(left_rows.keys() & right_rows.keys())
            if not paired_ids:
                continue
            for metric in METRIC_FIELDS:
                diffs: list[float] = []
                for sample_id in paired_ids:
                    left_value = _float(left_rows[sample_id].get(metric))
                    right_value = _float(right_rows[sample_id].get(metric))
                    if not math.isfinite(left_value) or not math.isfinite(right_value):
                        continue
                    diff = right_value - left_value
                    if PAIRWISE_DIRECTIONS[metric] == "lower_better":
                        diff = -diff
                    diffs.append(diff)
                if not diffs:
                    continue
                right_wins = sum(1 for value in diffs if value > 0)
                mean_diff = _mean(diffs)
                median_diff = _median(diffs)
                sd_diff = _sd(diffs)
                ci_low, ci_high = _bootstrap_mean_ci(diffs, samples=bootstrap_samples, seed=11)
                out.append(
                    {
                        "case": case,
                        "case_label": CASE_LABELS.get(case, case),
                        "condition_source": condition_source,
                        "left_prompt_family_id": left_prompt,
                        "right_prompt_family_id": right_prompt,
                        "metric_name": metric,
                        "direction": PAIRWISE_DIRECTIONS[metric],
                        "paired_count": len(diffs),
                        "right_win_count": right_wins,
                        "right_win_rate": right_wins / len(diffs) if diffs else float("nan"),
                        "oriented_mean_difference": _safe(mean_diff),
                        "oriented_median_difference": _safe(median_diff),
                        "cohens_dz": _safe(mean_diff / sd_diff if math.isfinite(mean_diff) and math.isfinite(sd_diff) and abs(sd_diff) > 1e-12 else float("nan")),
                        "exact_binomial_p": _safe(_exact_binomial_pvalue(right_wins, len(diffs))),
                        "bootstrap_ci95_low": _safe(ci_low),
                        "bootstrap_ci95_high": _safe(ci_high),
                    }
                )
    return out


def _report_markdown(
    *,
    overall_summary: list[dict[str, Any]],
    case_summary: list[dict[str, Any]],
) -> str:
    best_binding = max(case_summary, key=lambda row: _float(row.get("binding_vs_target_gain_spearman")))
    best_joint = max(case_summary, key=lambda row: _float(row.get("joint_high_rate")))
    lines = [
        "# SSIM Condition-Target Relation Audit",
        "",
        "This audit recomputes the four-case relation table with SSIM on the target side.",
        "OpenFWI retains proxy-based binding/cost because the condition is indirect; its target fidelity/gain are recomputed in velocity SSIM.",
        "",
        "## Overall Summary",
        "",
        "| case | n | binding vs target gain (Spearman) | cost vs target gain (Spearman) | joint high rate | efficient high rate |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in overall_summary:
        lines.append(
            f"| {row.get('case_label', row.get('case', ''))} | {row.get('n', '')} | {row.get('binding_vs_target_gain_spearman', 'N/A')} | {row.get('cost_vs_target_gain_spearman', 'N/A')} | {row.get('joint_high_rate', 'N/A')} | {row.get('efficient_high_rate', 'N/A')} |"
        )
    lines.extend(
        [
            "",
            "## Case Reading",
            "",
            f"- Strongest binding-target coupling: {best_binding.get('case_label', best_binding.get('case', ''))}.",
            f"- Highest balanced success rate: {best_joint.get('case_label', best_joint.get('case', ''))}.",
        ]
    )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    ct_root = Path(args.ct_root).expanduser().resolve()
    multi_root = Path(args.multi_root).expanduser().resolve()
    sample_root = Path(args.sample_profile_root).expanduser().resolve()
    openfwi_prior_root = Path(args.openfwi_prior_root).expanduser().resolve()
    openfwi_proxy_root = Path(args.openfwi_proxy_root).expanduser().resolve()
    openfwi_dataset_root = Path(args.openfwi_dataset_root).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    ct_rows = _read_csv(ct_root / "sample_metrics_reviews.csv")
    if not ct_rows:
        raise ValueError(f"empty_ct_sample_metrics:{ct_root}")
    multi_rows = _read_csv(multi_root / "sample_metrics_reviews.csv")
    if not multi_rows:
        raise ValueError(f"empty_multicase_sample_metrics:{multi_root}")
    multi_rows = [row for row in multi_rows if str(row.get("case", "")) != "case1_ct_same_modality_inverse"]
    profile_rows = _read_csv(sample_root / "sample_metric_profiles.csv")
    proxy_rows = _read_csv(openfwi_proxy_root / "openfwi_cpu_forward_consistency_proxy_rows.csv")
    if not proxy_rows:
        raise ValueError(f"empty_openfwi_proxy_rows:{openfwi_proxy_root}")

    openfwi_rows = [row for row in multi_rows if str(row.get("case", "")) == "case3_openfwi_cross_modal_inverse"]
    openfwi_indices = sorted({int(float(row["index"])) for row in openfwi_rows if str(row.get("index", "")).strip()})
    openfwi_manifest = _read_manifest(openfwi_dataset_root)
    rainbow = np.load(openfwi_dataset_root / "rainbow256.npy")
    openfwi_target_by_index = {
        index: _load_velocity(_resolve_path(openfwi_dataset_root, str(openfwi_manifest[index]["velocity_model_npy"])).expanduser().resolve())
        for index in openfwi_indices
    }
    openfwi_candidate_ssim_by_index: dict[int, float] = {}
    for row in openfwi_rows:
        index = int(float(row["index"]))
        record = openfwi_manifest[index]
        target_velocity = openfwi_target_by_index[index]
        candidate_image = Path(str(row.get("candidate_image", "")))
        if not candidate_image.is_file():
            continue
        rgb = _load_rgb(candidate_image, size=int(target_velocity.shape[0]))
        candidate_velocity = _decode_rainbow_velocity(rgb, rainbow)
        openfwi_candidate_ssim_by_index[index] = float(
            image_ssim(_normalize_velocity(candidate_velocity), _normalize_velocity(target_velocity))
        )
    openfwi_prior_ssim_by_index = _build_openfwi_prior_ssim_lookup(
        dataset_root=openfwi_dataset_root,
        sample_indices=openfwi_indices,
        target_by_index=openfwi_target_by_index,
    )

    sample_rows = _sample_rows(
        multi_rows=multi_rows,
        ct_rows=ct_rows,
        profile_rows=profile_rows,
        proxy_rows=proxy_rows,
        openfwi_prior_ssim_by_index=openfwi_prior_ssim_by_index,
        openfwi_candidate_ssim_by_index=openfwi_candidate_ssim_by_index,
    )
    _attach_within_case_zscores(sample_rows)

    case_summary = _summary_rows(sample_rows, ["case"])
    pairwise_rows = _pairwise_summary(sample_rows, bootstrap_samples=args.bootstrap_samples)

    write_csv(output_root / "condition_target_relation_sample_panel.csv", sample_rows)
    write_csv(output_root / "condition_target_relation_case_summary.csv", case_summary)
    write_csv(output_root / "condition_target_relation_pairwise_controls.csv", pairwise_rows)

    report_text = _report_markdown(
        overall_summary=case_summary,
        case_summary=case_summary,
    )
    (output_root / "condition_target_relation_report.md").write_text(report_text, encoding="utf-8")

    payload = {
        "schema": "runtime_v4.condition_target_relation_ssim.v1",
        "created_at_utc": utc_now(),
        "ct_root": str(ct_root),
        "multi_root": str(multi_root),
        "sample_profile_root": str(sample_root),
        "openfwi_prior_root": str(openfwi_prior_root),
        "openfwi_proxy_root": str(openfwi_proxy_root),
        "openfwi_dataset_root": str(openfwi_dataset_root),
        "output_root": str(output_root),
        "row_count": len(sample_rows),
        "case_count": len(case_summary),
        "pairwise_count": len(pairwise_rows),
        "files": {
            "sample_panel": str(output_root / "condition_target_relation_sample_panel.csv"),
            "case_summary": str(output_root / "condition_target_relation_case_summary.csv"),
            "pairwise_controls": str(output_root / "condition_target_relation_pairwise_controls.csv"),
            "report": str(output_root / "condition_target_relation_report.md"),
        },
        "definitions": {
            "condition_binding_score": "Same-modality cases use candidate-condition SSIM; OpenFWI uses the forward-consistency proxy delta magnitude with higher meaning tighter evidence alignment.",
            "condition_change_cost": "Same-modality cases use 1 - candidate-condition SSIM; OpenFWI uses the existing proxy transformation magnitude.",
            "target_fidelity_score": "Candidate-target SSIM in the native field/image space.",
            "target_gain_score": "Same-modality cases use candidate-target SSIM minus condition-target SSIM; OpenFWI uses candidate-target SSIM minus prior-target SSIM.",
        },
    }
    write_json(output_root / "condition_target_relation_ssim.json", payload)
    print(
        json.dumps(
            {
                "json": str(output_root / "condition_target_relation_ssim.json"),
                "rows": len(sample_rows),
                "case_summary": str(output_root / "condition_target_relation_case_summary.csv"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
