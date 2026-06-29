from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime_v4.core.io import utc_now, write_json
from runtime_v4.metrics.image import ssim as image_ssim
from runtime_v4.reports.csv import write_csv


EPS = 1e-12
OPENFWI_PRIOR_ID = "openfwi_difficulty_heldout_depth_profile_prior"
VELOCITY_MIN = 1500.0
VELOCITY_MAX = 4500.0

CASE_ORDER = [
    "CT-CvG",
    "CT-FBP",
    "RD",
    "OpenFWI",
    "Sleipner",
    "fastMRI",
    "DL2SR",
    "BioSR",
    "WorldStrat",
]

SAME_MODALITY_RUNS = [
    {
        "case": "CT-CvG",
        "run_dir": "ct_seedream50_cvg_body_window_open_modeling_v1_smoke5",
        "condition_source": "cvg_body_window",
    },
    {
        "case": "CT-FBP",
        "run_dir": "ct_seedream50_fbp_body_window_open_modeling_v1_smoke5",
        "condition_source": "fbp_body_window",
    },
    {
        "case": "Sleipner",
        "run_dir": "sleipner_seedream50_seismic_open_timelapse_locked20_smoke5",
        "condition_source": "seismic_gray_1024",
    },
    {
        "case": "fastMRI",
        "run_dir": "fastMRI_knee_seedream50_undersampled_png_open_modeling_v1_smoke5",
        "condition_source": "undersampled_png",
    },
    {
        "case": "DL2SR",
        "run_dir": "DL2SR_seedream50_sr_input_png_open_modeling_v1_smoke5",
        "condition_source": "sr_input_png",
    },
    {
        "case": "BioSR",
        "run_dir": "BioSR_seedream50_raw_maxproj_png_open_modeling_v1_smoke5",
        "condition_source": "raw_maxproj_png",
    },
    {
        "case": "WorldStrat",
        "run_dir": "WorldStrat_seedream50_l2a_truecolor_png_open_modeling_v1_smoke5",
        "condition_source": "l2a_truecolor_png",
    },
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build Seedream 5.0 smoke5 manuscript-style metrics tables.")
    parser.add_argument(
        "--session-root",
        default="/Users/gary/Desktop/AGM/runtime_v4_sessions/diagnostic_seedream50_smoke5",
    )
    parser.add_argument(
        "--output-root",
        default=str(Path(__file__).resolve().parents[1] / "evidence_packs" / "seedream_50_smoke5_metrics_v1"),
    )
    parser.add_argument(
        "--openfwi-dataset-root",
        default="/Users/gary/Desktop/AGM/dataset/openfwi_velocity_100/runtime_v4_prepared",
    )
    return parser


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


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


def _mean(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return float(statistics.mean(finite)) if finite else float("nan")


def _median(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return float(statistics.median(finite)) if finite else float("nan")


def _quantile(values: list[float], q: float) -> float:
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return float("nan")
    return float(np.quantile(np.asarray(finite, dtype=np.float64), q))


def _zscore(values: list[float]) -> list[float]:
    finite = [value for value in values if math.isfinite(value)]
    mean = _mean(finite)
    sd = float(statistics.stdev(finite)) if len(finite) >= 2 else float("nan")
    out: list[float] = []
    for value in values:
        if not math.isfinite(value):
            out.append(float("nan"))
        elif not math.isfinite(sd) or sd <= EPS:
            out.append(0.0)
        else:
            out.append((value - mean) / sd)
    return out


def _fmt(value: Any, digits: int = 3) -> str:
    if value == "-":
        return "-"
    numeric = _float(value)
    if not math.isfinite(numeric):
        return "-"
    return f"{numeric:.{digits}f}"


def _fmt_pct(value: Any) -> str:
    numeric = _float(value)
    if not math.isfinite(numeric):
        return "-"
    return f"{numeric * 100.0:.2f}%"


def _raw_directional_alignment(condition_rmse: float, drift_rmse: float, candidate_rmse: float) -> float:
    denom = 2.0 * condition_rmse * drift_rmse + 1e-8
    if not all(math.isfinite(value) for value in [condition_rmse, drift_rmse, candidate_rmse]) or abs(denom) <= EPS:
        return float("nan")
    return ((condition_rmse**2) + (drift_rmse**2) - (candidate_rmse**2)) / denom


def _consistency_weighted_improvement(alignment: float, binding: float, q05: float, q50: float) -> tuple[float, float]:
    if not all(math.isfinite(value) for value in [alignment, binding, q05, q50]):
        return float("nan"), float("nan")
    denom = q50 - q05 + EPS
    weight = min(1.0, max(0.0, (binding - q05) / denom))
    return min(alignment, 0.0) + max(alignment, 0.0) * weight**2, weight


def _apply_consistency_weighted_improvement(rows: list[dict[str, Any]]) -> None:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row.get("metric_space") == "same_modality":
            groups.setdefault(str(row["case"]), []).append(row)
    for items in groups.values():
        bindings = [_float(row.get("ssim_binding")) for row in items]
        q05 = _quantile(bindings, 0.05)
        q50 = _quantile(bindings, 0.50)
        for row in items:
            value, weight = _consistency_weighted_improvement(
                _float(row.get("raw_improvement", row.get("improvement"))),
                _float(row.get("ssim_binding")),
                q05,
                q50,
            )
            row["consistency_weight"] = weight
            row["improvement"] = value


def _normalized_gain(baseline_error: float, candidate_error: float) -> float:
    if not all(math.isfinite(value) for value in [baseline_error, candidate_error]) or abs(baseline_error) <= EPS:
        return float("nan")
    return (baseline_error - candidate_error) / (abs(baseline_error) + EPS)


def _run_sample_rows(session_root: Path, spec: dict[str, str]) -> list[dict[str, Any]]:
    run_root = session_root / spec["run_dir"]
    result = _read_json(run_root / "run_result.json")
    metrics = _read_json(run_root / "posthoc_metrics" / "metrics.json")
    candidate_name = str(result["candidate_name"])
    condition_source = spec["condition_source"]
    by_index_candidate: dict[int, dict[str, Any]] = {}
    by_index_condition: dict[int, dict[str, Any]] = {}
    for row in metrics.get("rows") or []:
        index = int(row["index"])
        if row.get("candidate") == candidate_name:
            by_index_candidate[index] = row
        elif row.get("candidate") == condition_source:
            by_index_condition[index] = row
    drift_by_index = {int(row["index"]): row for row in metrics.get("condition_drift_rows") or []}

    rows: list[dict[str, Any]] = []
    for index in sorted(by_index_candidate):
        candidate = by_index_candidate[index]
        condition = by_index_condition.get(index, {})
        drift = drift_by_index.get(index, {})
        condition_rmse = _float(condition.get("rmse"))
        candidate_rmse = _float(candidate.get("rmse"))
        drift_rmse = _float(drift.get("condition_rmse"))
        condition_ssim = _float(condition.get("ssim"))
        candidate_ssim = _float(candidate.get("ssim"))
        drift_ssim = _float(drift.get("condition_ssim"))
        gap_ssim = candidate_ssim - condition_ssim
        rows.append(
            {
                "case": spec["case"],
                "run_id": spec["run_dir"],
                "index": index,
                "sample_id": candidate.get("sample_id", ""),
                "candidate_name": candidate_name,
                "metric_space": "same_modality",
                "ssim_binding": drift_ssim,
                "ssim_cost": 1.0 - drift_ssim if math.isfinite(drift_ssim) else float("nan"),
                "ssim_fidelity": candidate_ssim,
                "ssim_gap": gap_ssim,
                "rmse_binding": -drift_rmse,
                "rmse_cost": drift_rmse,
                "rmse_fidelity": -candidate_rmse,
                "rmse_gap": _normalized_gain(condition_rmse, candidate_rmse),
                "condition_rmse": condition_rmse,
                "candidate_rmse": candidate_rmse,
                "drift_rmse": drift_rmse,
                "condition_ssim": condition_ssim,
                "candidate_ssim": candidate_ssim,
                "drift_ssim": drift_ssim,
                "raw_improvement": _raw_directional_alignment(condition_rmse, drift_rmse, candidate_rmse),
                "consistency_weight": float("nan"),
                "improvement": float("nan"),
            }
        )
    return rows


def _read_manifest(dataset_root: Path) -> dict[int, dict[str, Any]]:
    records: dict[int, dict[str, Any]] = {}
    manifest = dataset_root / "manifest.jsonl"
    if not manifest.is_file():
        manifest = dataset_root / "manifest.json"
        if manifest.is_file():
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                for index, row in enumerate(payload.get("items", [])):
                    records[int(row.get("index", index))] = row
                return records
            raise ValueError(f"unsupported_manifest_format:{manifest}")
    for index, line in enumerate((dataset_root / "manifest.jsonl").read_text(encoding="utf-8").splitlines()):
        if line.strip():
            payload = json.loads(line)
            records[int(payload.get("index", index))] = payload
    return records


def _resolve_path(dataset_root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else dataset_root / path


def _load_velocity(path: Path) -> np.ndarray:
    arr = np.asarray(np.load(path), dtype=np.float32)
    arr = np.squeeze(arr)
    if arr.ndim != 2:
        raise ValueError(f"unsupported_velocity_shape:{path}:{arr.shape}")
    return arr


def _normalize_velocity(arr: np.ndarray) -> np.ndarray:
    return np.asarray(np.clip((np.asarray(arr, dtype=np.float32) - VELOCITY_MIN) / (VELOCITY_MAX - VELOCITY_MIN), 0.0, 1.0), dtype=np.float32)


def _decode_candidate_velocity(candidate_image: Path, rainbow: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    image = Image.open(candidate_image).convert("RGB")
    if image.size != (int(target_shape[1]), int(target_shape[0])):
        image = image.resize((int(target_shape[1]), int(target_shape[0])), Image.Resampling.BICUBIC)
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    colors = np.asarray(rainbow[:, :3], dtype=np.float32)
    flat = rgb.reshape(-1, 3)
    dist2 = np.sum(np.square(flat[:, None, :] - colors[None, :, :]), axis=2)
    index = np.argmin(dist2, axis=1).astype(np.float32)
    velocity = VELOCITY_MIN + (index.reshape(target_shape) / 255.0) * (VELOCITY_MAX - VELOCITY_MIN)
    return np.asarray(velocity, dtype=np.float32)


def _depth_profile_prior(pool: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    profile = np.mean(pool, axis=(0, 2))
    return np.asarray(np.tile(profile[:, None], (1, shape[1])), dtype=np.float32)


def _abs_log_ratio(value: float) -> float:
    if not math.isfinite(value) or value <= 0:
        return float("nan")
    return abs(math.log(value))


def _openfwi_rows(output_root: Path, dataset_root: Path, session_root: Path) -> list[dict[str, Any]]:
    velocity_rows = _read_csv(output_root / "openfwi_velocity_audit_rows.csv")
    prior_rows = _read_csv(output_root / "openfwi_prior_baseline_rows.csv")
    proxy_rows = _read_csv(output_root / "openfwi_cpu_forward_proxy" / "openfwi_cpu_forward_consistency_proxy_rows.csv")
    prior_by_index = {
        int(row["index"]): row
        for row in prior_rows
        if row.get("baseline_id") == OPENFWI_PRIOR_ID
    }
    proxy_by_index = {
        int(row["index"]): row
        for row in proxy_rows
        if row.get("source_type") == "candidate"
    }

    records = _read_manifest(dataset_root)
    all_indices = sorted(records)
    selected_indices = sorted(int(row["index"]) for row in velocity_rows)
    selected_set = set(selected_indices)
    velocity_by_index = {
        index: _load_velocity(_resolve_path(dataset_root, str(records[index]["velocity_model_npy"])))
        for index in all_indices
    }
    rainbow = np.load(dataset_root / "rainbow256.npy")
    run_root = session_root / "openfwi_seedream50_seismic_gather_open_inversion_locked20_smoke5"
    result = _read_json(run_root / "run_result.json")

    out: list[dict[str, Any]] = []
    for row in velocity_rows:
        index = int(row["index"])
        record = records[index]
        target = velocity_by_index[index]
        candidate_velocity = _decode_candidate_velocity(Path(row["candidate_image"]), rainbow, target.shape)
        pool_indices = [
            item
            for item in all_indices
            if item not in selected_set and str(records[item].get("difficulty")) == str(record.get("difficulty"))
        ]
        if not pool_indices:
            pool_indices = [item for item in all_indices if item not in selected_set]
        prior = _depth_profile_prior(np.stack([velocity_by_index[item] for item in pool_indices], axis=0), target.shape)
        candidate_ssim = float(image_ssim(_normalize_velocity(candidate_velocity), _normalize_velocity(target)))
        prior_ssim = float(image_ssim(_normalize_velocity(prior), _normalize_velocity(target)))
        prior = prior_by_index.get(index, {})
        proxy = proxy_by_index.get(index, {})
        candidate_rmse = _float(row.get("velocity_rmse_mps"))
        prior_rmse = _float(prior.get("velocity_rmse_mps"))
        binding = -abs(_float(proxy.get("candidate_score_delta_to_target")))
        cost = _abs_log_ratio(_float(row.get("gradient_energy_ratio")))
        gain = _normalized_gain(prior_rmse, candidate_rmse)
        out.append(
            {
                "case": "OpenFWI",
                "run_id": "openfwi_seedream50_seismic_gather_open_inversion_locked20_smoke5",
                "index": index,
                "sample_id": row.get("sample_id", ""),
                "candidate_name": result.get("candidate_name", ""),
                "metric_space": "cross_modal_velocity_proxy",
                "ssim_binding": binding,
                "ssim_cost": cost,
                "ssim_fidelity": candidate_ssim,
                "ssim_gap": candidate_ssim - prior_ssim,
                "rmse_binding": binding,
                "rmse_cost": cost,
                "rmse_fidelity": -candidate_rmse,
                "rmse_gap": gain,
                "condition_rmse": prior_rmse,
                "candidate_rmse": candidate_rmse,
                "drift_rmse": float("nan"),
                "condition_ssim": prior_ssim,
                "candidate_ssim": candidate_ssim,
                "drift_ssim": float("nan"),
                "improvement": gain,
                "openfwi_prior_rmse_mps": prior_rmse,
                "openfwi_candidate_velocity_rmse_mps": candidate_rmse,
                "openfwi_prior_velocity_ssim": prior_ssim,
                "openfwi_candidate_velocity_ssim": candidate_ssim,
                "openfwi_forward_proxy_delta": _float(proxy.get("candidate_score_delta_to_target")),
                "openfwi_gradient_energy_ratio": _float(row.get("gradient_energy_ratio")),
            }
        )
    return out


def _case_groups(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        out.setdefault(str(row["case"]), []).append(row)
    return out


def _principal_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups = _case_groups(rows)
    out: list[dict[str, Any]] = []
    for case in CASE_ORDER:
        items = groups.get(case, [])
        if not items:
            out.append({"case": case, "n": "-", "consistency": "-", "target_gap": "-", "faithfulness": "-", "improvement": "-"})
            continue
        gaps = [_float(item.get("ssim_gap")) for item in items]
        costs = [_float(item.get("ssim_cost")) for item in items]
        gap_z = _zscore(gaps)
        cost_z = _zscore(costs)
        efficient = [
            1.0
            for cz, gz in zip(cost_z, gap_z)
            if math.isfinite(cz) and math.isfinite(gz) and cz <= 0.0 and gz >= 0.0
        ]
        out.append(
            {
                "case": case,
                "n": len(items),
                "consistency": _mean([_float(item.get("ssim_binding")) for item in items]),
                "target_gap": _mean(gaps),
                "faithfulness": len(efficient) / len(items) if items else float("nan"),
                "improvement": _mean([_float(item.get("improvement")) for item in items]),
            }
        )
    return out


def _distribution_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups = _case_groups(rows)
    out: list[dict[str, Any]] = []
    for case in CASE_ORDER:
        items = groups.get(case, [])
        values = [_float(item.get("improvement")) for item in items]
        if not items:
            out.append({"case": case, "n": "-", "mean": "-", "min": "-", "q1": "-", "median": "-", "q3": "-", "max": "-"})
            continue
        out.append(
            {
                "case": case,
                "n": len(items),
                "mean": _mean(values),
                "min": min(value for value in values if math.isfinite(value)),
                "q1": _quantile(values, 0.25),
                "median": _median(values),
                "q3": _quantile(values, 0.75),
                "max": max(value for value in values if math.isfinite(value)),
            }
        )
    return out


def _regime_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups = _case_groups(rows)
    out: list[dict[str, Any]] = []
    for case in CASE_ORDER:
        items = groups.get(case, [])
        if not items or case in {"RD", "OpenFWI"}:
            out.append(
                {
                    "case": case,
                    "n": "-" if not items else len(items),
                    "faithfulness": "-",
                    "median_improvement": "-",
                    "tail_rescue_margin": "-",
                    "aligned_gain_rate": "-",
                    "condition_only_gain_rate": "-",
                    "target_led_rescue_rate": "-",
                    "stable_mismatch_rate": "-",
                }
            )
            continue
        improvements = [_float(item.get("improvement")) for item in items]
        gaps = [_float(item.get("ssim_gap")) for item in items]
        costs = [_float(item.get("ssim_cost")) for item in items]
        gap_z = _zscore(gaps)
        cost_z = _zscore(costs)
        faithfulness = sum(1 for cz, gz in zip(cost_z, gap_z) if math.isfinite(cz) and math.isfinite(gz) and cz <= 0.0 and gz >= 0.0) / len(items)
        aligned = sum(1 for imp, gap in zip(improvements, gaps) if imp > 0.0 and gap > 0.0) / len(items)
        condition_only = sum(1 for imp, gap in zip(improvements, gaps) if imp > 0.0 and gap <= 0.0) / len(items)
        target_led = sum(1 for imp, gap in zip(improvements, gaps) if imp <= 0.0 and gap > 0.0) / len(items)
        mismatch = sum(1 for imp, gap in zip(improvements, gaps) if imp <= 0.0 and gap <= 0.0) / len(items)
        out.append(
            {
                "case": case,
                "n": len(items),
                "faithfulness": faithfulness,
                "median_improvement": _median(improvements),
                "tail_rescue_margin": _quantile(improvements, 0.9) - _median(improvements),
                "aligned_gain_rate": aligned,
                "condition_only_gain_rate": condition_only,
                "target_led_rescue_rate": target_led,
                "stable_mismatch_rate": mismatch,
            }
        )
    return out


def _subset_rows(rows: list[dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
    groups = _case_groups(rows)
    out: list[dict[str, Any]] = []
    directions = {"binding": "higher", "cost": "lower", "fidelity": "higher", "gap": "higher"}
    for case in CASE_ORDER:
        items = groups.get(case, [])
        if not items:
            for subset in ["joint high", "efficient high"]:
                out.append({"case": case, "subset": subset, "n": "-", "binding": "-", "cost": "-", "fidelity": "-", "gap": "-", "binding_pct": "-", "cost_pct": "-", "fidelity_pct": "-", "gap_pct": "-", "subset_rate": "-"})
            continue
        values = {
            "binding": [_float(item.get(f"{prefix}_binding")) for item in items],
            "cost": [_float(item.get(f"{prefix}_cost")) for item in items],
            "fidelity": [_float(item.get(f"{prefix}_fidelity")) for item in items],
            "gap": [_float(item.get(f"{prefix}_gap")) for item in items],
        }
        binding_z = _zscore(values["binding"])
        cost_z = _zscore(values["cost"])
        gap_z = _zscore(values["gap"])
        subset_masks = {
            "joint high": [math.isfinite(bz) and math.isfinite(gz) and bz >= 0.0 and gz >= 0.0 for bz, gz in zip(binding_z, gap_z)],
            "efficient high": [math.isfinite(cz) and math.isfinite(gz) and cz <= 0.0 and gz >= 0.0 for cz, gz in zip(cost_z, gap_z)],
        }
        overall = {field: _mean(field_values) for field, field_values in values.items()}
        for subset, mask in subset_masks.items():
            selected = [index for index, keep in enumerate(mask) if keep]
            record: dict[str, Any] = {
                "case": case,
                "subset": subset,
                "n": f"{len(selected)}/{len(items)}",
                "subset_rate": len(selected) / len(items) if items else float("nan"),
            }
            for field in ["binding", "cost", "fidelity", "gap"]:
                subset_mean = _mean([values[field][index] for index in selected])
                record[field] = subset_mean
                base = overall[field]
                if not math.isfinite(subset_mean) or not math.isfinite(base) or abs(base) <= EPS:
                    pct = float("nan")
                elif directions[field] == "lower":
                    pct = (base - subset_mean) / abs(base)
                else:
                    pct = (subset_mean - base) / abs(base)
                record[f"{field}_pct"] = pct
            out.append(record)
    return out


def _markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("|" + "|".join("---" for _ in headers) + "|")
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _tables_markdown(
    *,
    principal: list[dict[str, Any]],
    distribution: list[dict[str, Any]],
    regime: list[dict[str, Any]],
    rmse_subsets: list[dict[str, Any]],
    ssim_subsets: list[dict[str, Any]],
) -> str:
    lines = [
        "## Seedream-5.0 Smoke5 Results",
        "",
        "These tables use the same metric definitions as the GPT-image-2 audit, but on the small Seedream smoke run (`n = 5` per active case). RD was not run in this Seedream round and is reported as `-`.",
        "",
        "### Principal Metrics",
        "",
        _markdown_table(
            ["case", "n", "Consistency", "Target Gap", "Faithfulness", "Improvement"],
            [
                [str(row["case"]), str(row["n"]), _fmt(row["consistency"]), _fmt(row["target_gap"]), _fmt(row["faithfulness"]), _fmt(row["improvement"])]
                for row in principal
            ],
        ),
        "",
        "### Improvement Distribution",
        "",
        _markdown_table(
            ["case", "n", "mean", "min", "q1", "median", "q3", "max"],
            [
                [str(row["case"]), str(row["n"]), _fmt(row["mean"]), _fmt(row["min"]), _fmt(row["q1"]), _fmt(row["median"]), _fmt(row["q3"]), _fmt(row["max"])]
                for row in distribution
            ],
        ),
        "",
        "### Regime Atlas Summary",
        "",
        "OpenFWI remains excluded from the same-space regime atlas because its `Improvement` is a velocity-prior inversion-gain score. RD was not run.",
        "",
        _markdown_table(
            ["case", "n", "Faithfulness", "median Improvement", "Tail Rescue Margin", "Aligned Gain Rate", "Condition-only Gain Rate", "Target-led Rescue Rate", "Stable Mismatch Rate"],
            [
                [
                    str(row["case"]),
                    str(row["n"]),
                    _fmt(row["faithfulness"]),
                    _fmt(row["median_improvement"]),
                    _fmt(row["tail_rescue_margin"]),
                    _fmt(row["aligned_gain_rate"]),
                    _fmt(row["condition_only_gain_rate"]),
                    _fmt(row["target_led_rescue_rate"]),
                    _fmt(row["stable_mismatch_rate"]),
                ]
                for row in regime
            ],
        ),
        "",
        "### Joint High / Efficient High Subsets",
        "",
        "For each case, the following tables report the mean `binding`, `cost`, `fidelity`, and `gap` values over the samples that satisfy the subset definition.",
        "",
        "#### RMSE Audit",
        "",
        _subset_markdown(rmse_subsets),
        "",
        "#### SSIM Audit",
        "",
        _subset_markdown(ssim_subsets),
    ]
    return "\n".join(lines) + "\n"


def _subset_markdown(rows: list[dict[str, Any]]) -> str:
    return _markdown_table(
        ["case", "subset", "n", "binding", "cost", "fidelity", "gap", "binding +%", "cost +%", "fidelity +%", "gap +%", "subset rate"],
        [
            [
                str(row["case"]),
                str(row["subset"]),
                str(row["n"]),
                _fmt(row["binding"], 6),
                _fmt(row["cost"], 6),
                _fmt(row["fidelity"], 6),
                _fmt(row["gap"], 6),
                _fmt_pct(row["binding_pct"]),
                _fmt_pct(row["cost_pct"]),
                _fmt_pct(row["fidelity_pct"]),
                _fmt_pct(row["gap_pct"]),
                _fmt_pct(row["subset_rate"]),
            ]
            for row in rows
        ],
    )


def _write_readme(output_root: Path, markdown: str) -> None:
    lines = [
        "# Seedream 5.0 Smoke5 Metrics",
        "",
        "This evidence pack summarizes the 2026-05-20 Seedream smoke benchmark using the same manuscript-level metric definitions as `metrics/condition_target_metrics.md`.",
        "",
        "- Active cases: CT-CvG, CT-FBP, OpenFWI, Sleipner, fastMRI, DL2SR, BioSR, WorldStrat.",
        "- RD was not run in this Seedream round and is shown as `-` in the maintained metric tables.",
        "- Same-modality cases use native runtime SSIM/RMSE metrics.",
        "- OpenFWI uses decoded velocity-space metrics plus the CPU forward-consistency proxy.",
        "",
        markdown,
    ]
    (output_root / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    session_root = Path(args.session_root).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    dataset_root = Path(args.openfwi_dataset_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    sample_rows: list[dict[str, Any]] = []
    for spec in SAME_MODALITY_RUNS:
        sample_rows.extend(_run_sample_rows(session_root, spec))
    _apply_consistency_weighted_improvement(sample_rows)
    sample_rows.extend(_openfwi_rows(output_root, dataset_root, session_root))

    principal = _principal_rows(sample_rows)
    distribution = _distribution_rows(sample_rows)
    regime = _regime_rows(sample_rows)
    rmse_subsets = _subset_rows(sample_rows, "rmse")
    ssim_subsets = _subset_rows(sample_rows, "ssim")
    markdown = _tables_markdown(
        principal=principal,
        distribution=distribution,
        regime=regime,
        rmse_subsets=rmse_subsets,
        ssim_subsets=ssim_subsets,
    )

    write_csv(output_root / "seedream_sample_metrics.csv", sample_rows)
    write_csv(output_root / "seedream_principal_metrics.csv", principal)
    write_csv(output_root / "seedream_improvement_distribution.csv", distribution)
    write_csv(output_root / "seedream_regime_atlas_summary.csv", regime)
    write_csv(output_root / "seedream_joint_high_efficient_high_rmse.csv", rmse_subsets)
    write_csv(output_root / "seedream_joint_high_efficient_high_ssim.csv", ssim_subsets)
    write_json(
        output_root / "seedream_metrics_summary.json",
        {
            "schema": "runtime_v4.seedream_smoke5_metrics.v1",
            "created_at_utc": utc_now(),
            "session_root": str(session_root),
            "output_root": str(output_root),
            "sample_count": len(sample_rows),
            "rd_policy": "not_run_marked_dash",
            "principal_metrics": principal,
            "improvement_distribution": distribution,
            "regime_atlas_summary": regime,
            "joint_high_efficient_high_rmse": rmse_subsets,
            "joint_high_efficient_high_ssim": ssim_subsets,
        },
    )
    (output_root / "seedream_metrics_tables.md").write_text(markdown, encoding="utf-8")
    _write_readme(output_root, markdown)
    print(
        json.dumps(
            {
                "output_root": str(output_root),
                "sample_rows": len(sample_rows),
                "tables": str(output_root / "seedream_metrics_tables.md"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
