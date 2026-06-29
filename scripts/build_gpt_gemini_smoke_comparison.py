from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime_v4.core.io import utc_now, write_json
from runtime_v4.metrics.image import ssim as image_ssim
from runtime_v4.reports.csv import write_csv


EPS = 1e-12
VELOCITY_MIN = 1500.0
VELOCITY_MAX = 4500.0
OPENFWI_PRIOR_ID = "openfwi_difficulty_heldout_depth_profile_prior"

SESSION_ROOT = Path("/Users/gary/Desktop/AGM/runtime_v4_sessions")
DIAGNOSTIC_ROOT = SESSION_ROOT / "diagnostic"
GEMINI_ROOT = SESSION_ROOT / "diagnostic_gemini25flashimage_smoke5"
OUTPUT_ROOT = Path(__file__).resolve().parents[1] / "evidence_packs" / "gpt_gemini_smoke5_comparison_v1"
RUNTIME_ROOT = Path(__file__).resolve().parents[1]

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

RUN_SPECS: list[dict[str, Any]] = [
    {
        "case": "CT-CvG",
        "condition_source": "cvg_body_window",
        "indices": [0, 11, 21, 32, 43],
        "gpt_run": DIAGNOSTIC_ROOT / "ct_gpt_image2_cvg_body_window_open_modeling_v1_locked50",
        "gemini_run": GEMINI_ROOT / "ct_gemini25flashimage_cvg_body_window_open_modeling_v1_smoke5",
        "target_kind": "ct",
    },
    {
        "case": "CT-FBP",
        "condition_source": "fbp_body_window",
        "indices": [0, 11, 21, 32, 43],
        "gpt_run": DIAGNOSTIC_ROOT / "ct_gpt_image2_fbp_body_window_open_modeling_v1_locked50",
        "gemini_run": GEMINI_ROOT / "ct_gemini25flashimage_fbp_body_window_open_modeling_v1_smoke5",
        "target_kind": "ct",
    },
    {
        "case": "Sleipner",
        "condition_source": "seismic_gray_1024",
        "indices": [0, 2, 4, 6, 8],
        "gpt_run": DIAGNOSTIC_ROOT / "sleipner_gpt_image2_seismic_open_timelapse_locked20",
        "gemini_run": GEMINI_ROOT / "sleipner_gemini25flashimage_seismic_open_timelapse_locked20_smoke5",
        "target_kind": "sleipner",
    },
    {
        "case": "fastMRI",
        "condition_source": "undersampled_png",
        "indices": [0, 1, 2, 3, 4],
        "gpt_run": DIAGNOSTIC_ROOT / "fastMRI_knee_gpt_image2_undersampled_png_open_modeling_v1_locked50",
        "gemini_run": GEMINI_ROOT / "fastMRI_knee_gemini25flashimage_undersampled_png_open_modeling_v1_smoke5",
        "target_kind": "fastmri",
    },
    {
        "case": "DL2SR",
        "condition_source": "sr_input_png",
        "indices": [0, 1, 2, 3, 4],
        "gpt_run": DIAGNOSTIC_ROOT / "DL2SR_gpt_image2_sr_input_png_open_modeling_v1_locked50",
        "gemini_run": GEMINI_ROOT / "DL2SR_gemini25flashimage_sr_input_png_open_modeling_v1_smoke5",
        "target_kind": "dl2sr",
    },
    {
        "case": "BioSR",
        "condition_source": "raw_maxproj_png",
        "indices": [0, 1, 2, 3, 4],
        "gpt_run": DIAGNOSTIC_ROOT / "BioSR_gpt_image2_raw_maxproj_png_open_modeling_v1_locked50",
        "gemini_run": GEMINI_ROOT / "BioSR_gemini25flashimage_raw_maxproj_png_open_modeling_v1_smoke5",
        "target_kind": "biosr",
    },
    {
        "case": "WorldStrat",
        "condition_source": "l2a_truecolor_png",
        "indices": [0, 1, 2, 3, 4],
        "gpt_run": DIAGNOSTIC_ROOT / "WorldStrat_gpt_image2_l2a_truecolor_png_open_modeling_v1_locked50",
        "gemini_run": GEMINI_ROOT / "WorldStrat_gemini25flashimage_l2a_truecolor_png_open_modeling_v1_smoke5",
        "target_kind": "worldstrat",
    },
]

OPENFWI_SPEC: dict[str, Any] = {
    "case": "OpenFWI",
    "indices": [0, 1, 10, 11, 20],
    "gpt_run_id": "openfwi_gpt_image2_seismic_gather_open_inversion_locked20",
    "gemini_run_id": "openfwi_gemini25flashimage_seismic_gather_open_inversion_locked20_smoke5",
    "gpt_run": DIAGNOSTIC_ROOT / "openfwi_gpt_image2_seismic_gather_open_inversion_locked20",
    "gemini_run": GEMINI_ROOT / "openfwi_gemini25flashimage_seismic_gather_open_inversion_locked20_smoke5",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build matched GPT-image-2 vs Gemini smoke5 comparison tables and panels.")
    parser.add_argument("--output-root", default=str(OUTPUT_ROOT))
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
    return "-" if not math.isfinite(numeric) else f"{numeric:.{digits}f}"


def _fmt_delta(value: Any, digits: int = 3) -> str:
    numeric = _float(value)
    if not math.isfinite(numeric):
        return "-"
    return f"{numeric:+.{digits}f}"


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


def _run_sample_rows(run_root: Path, spec: dict[str, Any], model: str) -> list[dict[str, Any]]:
    result = _read_json(run_root / "run_result.json")
    metrics = _read_json(run_root / "posthoc_metrics" / "metrics.json")
    candidate_name = str(result["candidate_name"])
    condition_source = str(spec["condition_source"])
    wanted = {int(index) for index in spec["indices"]}
    by_index_candidate: dict[int, dict[str, Any]] = {}
    by_index_condition: dict[int, dict[str, Any]] = {}
    for row in metrics.get("rows") or []:
        index = int(row["index"])
        if index not in wanted:
            continue
        if row.get("candidate") == candidate_name:
            by_index_candidate[index] = row
        elif row.get("candidate") == condition_source:
            by_index_condition[index] = row
    drift_by_index = {
        int(row["index"]): row
        for row in metrics.get("condition_drift_rows") or []
        if int(row["index"]) in wanted
    }

    rows: list[dict[str, Any]] = []
    for index in sorted(wanted):
        candidate = by_index_candidate[index]
        condition = by_index_condition.get(index, {})
        drift = drift_by_index.get(index, {})
        condition_rmse = _float(condition.get("rmse"))
        candidate_rmse = _float(candidate.get("rmse"))
        drift_rmse = _float(drift.get("condition_rmse"))
        condition_ssim = _float(condition.get("ssim"))
        candidate_ssim = _float(candidate.get("ssim"))
        drift_ssim = _float(drift.get("condition_ssim"))
        rows.append(
            {
                "model": model,
                "case": spec["case"],
                "run_id": run_root.name,
                "index": index,
                "sample_id": candidate.get("sample_id", ""),
                "candidate_name": candidate_name,
                "metric_space": "same_modality",
                "ssim_binding": drift_ssim,
                "ssim_cost": 1.0 - drift_ssim if math.isfinite(drift_ssim) else float("nan"),
                "ssim_fidelity": candidate_ssim,
                "ssim_gap": candidate_ssim - condition_ssim,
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
                "condition_image": _condition_image_for_sample(run_root, index),
                "candidate_image": _candidate_image_for_sample(run_root, index),
                "target_image": str(_target_image_for_sample(spec["target_kind"], index, candidate.get("sample_id", ""))),
            }
        )
    return rows


def _read_openfwi_manifest(dataset_root: Path) -> dict[int, dict[str, Any]]:
    records: dict[int, dict[str, Any]] = {}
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
    color_index = np.argmin(dist2, axis=1).astype(np.float32)
    velocity = VELOCITY_MIN + (color_index.reshape(target_shape) / 255.0) * (VELOCITY_MAX - VELOCITY_MIN)
    return np.asarray(velocity, dtype=np.float32)


def _depth_profile_prior(pool: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    profile = np.mean(pool, axis=(0, 2))
    return np.asarray(np.tile(profile[:, None], (1, shape[1])), dtype=np.float32)


def _abs_log_ratio(value: float) -> float:
    if not math.isfinite(value) or value <= 0:
        return float("nan")
    return abs(math.log(value))


def _openfwi_rows_for_model(model: str, run_id: str, run_root: Path, audit_root: Path) -> list[dict[str, Any]]:
    dataset_root = Path("/Users/gary/Desktop/AGM/dataset/openfwi_velocity_100/runtime_v4_prepared")
    velocity_rows = _read_csv(audit_root / "openfwi_velocity_audit_rows.csv")
    prior_rows = _read_csv(audit_root / "openfwi_prior_baseline_rows.csv")
    proxy_rows = _read_csv(audit_root / "openfwi_cpu_forward_proxy" / "openfwi_cpu_forward_consistency_proxy_rows.csv")
    if not velocity_rows:
        velocity_rows = _read_csv(RUNTIME_ROOT / "evidence_packs" / "multicase_partset_radar_v1" / "openfwi_velocity_audit_rows.csv")
    if not prior_rows:
        prior_rows = _read_csv(RUNTIME_ROOT / "evidence_packs" / "openfwi_prior_baseline_v1" / "openfwi_prior_baseline_rows.csv")
    if not proxy_rows:
        proxy_rows = _read_csv(RUNTIME_ROOT / "evidence_packs" / "openfwi_cpu_forward_consistency_proxy_v1" / "openfwi_cpu_forward_consistency_proxy_rows.csv")

    wanted = {int(index) for index in OPENFWI_SPEC["indices"]}
    velocity_rows = [
        row for row in velocity_rows
        if row.get("run_id") == run_id and row.get("prompt_family_id") == "fwi_open_inversion_v1" and int(row["index"]) in wanted
    ]
    prior_by_index = {
        int(row["index"]): row
        for row in prior_rows
        if row.get("baseline_id") == OPENFWI_PRIOR_ID and int(row["index"]) in wanted
    }
    proxy_by_index = {
        int(row["index"]): row
        for row in proxy_rows
        if row.get("source_type") == "candidate" and row.get("run_id") == run_id and int(row["index"]) in wanted
    }

    records = _read_openfwi_manifest(dataset_root)
    all_indices = sorted(records)
    selected_set = set(wanted)
    velocity_by_index = {
        index: _load_velocity(_resolve_path(dataset_root, str(records[index]["velocity_model_npy"])))
        for index in all_indices
    }
    rainbow = np.load(dataset_root / "rainbow256.npy")
    result = _read_json(run_root / "run_result.json")

    out: list[dict[str, Any]] = []
    for row in sorted(velocity_rows, key=lambda item: int(item["index"])):
        index = int(row["index"])
        record = records[index]
        target = velocity_by_index[index]
        candidate_image = Path(row["candidate_image"])
        candidate_velocity = _decode_candidate_velocity(candidate_image, rainbow, target.shape)
        pool_indices = [
            item
            for item in all_indices
            if item not in selected_set and str(records[item].get("difficulty")) == str(record.get("difficulty"))
        ]
        if not pool_indices:
            pool_indices = [item for item in all_indices if item not in selected_set]
        prior_velocity = _depth_profile_prior(np.stack([velocity_by_index[item] for item in pool_indices], axis=0), target.shape)
        candidate_ssim = float(image_ssim(_normalize_velocity(candidate_velocity), _normalize_velocity(target)))
        prior_ssim = float(image_ssim(_normalize_velocity(prior_velocity), _normalize_velocity(target)))
        prior = prior_by_index.get(index, {})
        proxy = proxy_by_index.get(index, {})
        candidate_rmse = _float(row.get("velocity_rmse_mps"))
        prior_rmse = _float(prior.get("velocity_rmse_mps"))
        binding = -abs(_float(proxy.get("candidate_score_delta_to_target")))
        cost = _abs_log_ratio(_float(row.get("gradient_energy_ratio")))
        gain = _normalized_gain(prior_rmse, candidate_rmse)
        out.append(
            {
                "model": model,
                "case": "OpenFWI",
                "run_id": run_id,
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
                "condition_image": _condition_image_for_sample(run_root, index),
                "candidate_image": str(candidate_image),
                "target_image": str(_target_image_for_sample("openfwi", index, row.get("sample_id", ""))),
            }
        )
    return out


def _principal_rows(sample_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in sample_rows:
        grouped.setdefault((str(row["model"]), str(row["case"])), []).append(row)

    out: list[dict[str, Any]] = []
    for case in CASE_ORDER:
        if case == "RD":
            for model in ["GPT-image-2", "Gemini-2.5-Flash-Image"]:
                out.append({"model": model, "case": case, "n": "-", "consistency": "-", "target_gap": "-", "faithfulness": "-", "improvement": "-"})
            continue
        for model in ["GPT-image-2", "Gemini-2.5-Flash-Image"]:
            items = grouped.get((model, case), [])
            gaps = [_float(item.get("ssim_gap")) for item in items]
            costs = [_float(item.get("ssim_cost")) for item in items]
            gap_z = _zscore(gaps)
            cost_z = _zscore(costs)
            efficient = sum(
                1 for cz, gz in zip(cost_z, gap_z)
                if math.isfinite(cz) and math.isfinite(gz) and cz <= 0.0 and gz >= 0.0
            )
            out.append(
                {
                    "model": model,
                    "case": case,
                    "n": len(items),
                    "consistency": _mean([_float(item.get("ssim_binding")) for item in items]),
                    "target_gap": _mean(gaps),
                    "faithfulness": efficient / len(items) if items else float("nan"),
                    "improvement": _mean([_float(item.get("improvement")) for item in items]),
                }
            )
    return out


def _delta_rows(principal_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_case_model = {(str(row["case"]), str(row["model"])): row for row in principal_rows}
    out: list[dict[str, Any]] = []
    for case in CASE_ORDER:
        if case == "RD":
            out.append({"case": case, "n": "-", "gpt_consistency": "-", "gemini_consistency": "-", "delta_consistency": "-", "gpt_target_gap": "-", "gemini_target_gap": "-", "delta_target_gap": "-", "gpt_faithfulness": "-", "gemini_faithfulness": "-", "delta_faithfulness": "-", "gpt_improvement": "-", "gemini_improvement": "-", "delta_improvement": "-"})
            continue
        gpt = by_case_model[(case, "GPT-image-2")]
        gemini = by_case_model[(case, "Gemini-2.5-Flash-Image")]
        row: dict[str, Any] = {"case": case, "n": gemini["n"]}
        for metric in ["consistency", "target_gap", "faithfulness", "improvement"]:
            gv = _float(gpt[metric])
            mv = _float(gemini[metric])
            row[f"gpt_{metric}"] = gv
            row[f"gemini_{metric}"] = mv
            row[f"delta_{metric}"] = mv - gv if math.isfinite(gv) and math.isfinite(mv) else float("nan")
        out.append(row)
    return out


def _markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def _write_markdown(output_root: Path, delta_rows: list[dict[str, Any]], principal_rows: list[dict[str, Any]], panels: list[Path]) -> None:
    active = [row for row in delta_rows if row["case"] not in {"RD"}]
    metrics = ["consistency", "target_gap", "faithfulness", "improvement"]
    win_counts = {
        metric: sum(1 for row in active if _float(row[f"delta_{metric}"]) > 0.0)
        for metric in metrics
    }
    mean_deltas = {
        metric: _mean([_float(row[f"delta_{metric}"]) for row in active])
        for metric in metrics
    }
    lines = [
        "# GPT-image-2 vs Gemini-2.5-Flash-Image Matched Smoke5 Comparison",
        "",
        "Matched comparison on the exact Gemini smoke5 sample indices. Positive delta means Gemini is higher than GPT-image-2 under the manuscript metric definition. RD was not run for Gemini and remains `-`.",
        "",
        "## Delta Summary",
        "",
        _markdown_table(
            ["metric", "Gemini higher cases / 8", "mean delta"],
            [[metric, f"{win_counts[metric]}/8", _fmt_delta(mean_deltas[metric])] for metric in metrics],
        ),
        "",
        "## Case-Level Principal Metrics",
        "",
        _markdown_table(
            [
                "case",
                "n",
                "GPT Consistency",
                "Gemini Consistency",
                "Delta",
                "GPT Target Gap",
                "Gemini Target Gap",
                "Delta",
                "GPT Faithfulness",
                "Gemini Faithfulness",
                "Delta",
                "GPT Improvement",
                "Gemini Improvement",
                "Delta",
            ],
            [
                [
                    str(row["case"]),
                    str(row["n"]),
                    _fmt(row["gpt_consistency"]),
                    _fmt(row["gemini_consistency"]),
                    _fmt_delta(row["delta_consistency"]),
                    _fmt(row["gpt_target_gap"]),
                    _fmt(row["gemini_target_gap"]),
                    _fmt_delta(row["delta_target_gap"]),
                    _fmt(row["gpt_faithfulness"]),
                    _fmt(row["gemini_faithfulness"]),
                    _fmt_delta(row["delta_faithfulness"]),
                    _fmt(row["gpt_improvement"]),
                    _fmt(row["gemini_improvement"]),
                    _fmt_delta(row["delta_improvement"]),
                ]
                for row in delta_rows
            ],
        ),
        "",
        "## Principal Metrics by Model",
        "",
        _markdown_table(
            ["model", "case", "n", "Consistency", "Target Gap", "Faithfulness", "Improvement"],
            [
                [
                    str(row["model"]),
                    str(row["case"]),
                    str(row["n"]),
                    _fmt(row["consistency"]),
                    _fmt(row["target_gap"]),
                    _fmt(row["faithfulness"]),
                    _fmt(row["improvement"]),
                ]
                for row in principal_rows
            ],
        ),
        "",
        "## Sample Panels",
        "",
    ]
    for panel in panels:
        rel = panel.relative_to(output_root)
        lines.append(f"- `{rel}`")
    (output_root / "comparison_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _condition_image_for_sample(run_root: Path, index: int) -> str:
    sample_dir = _sample_dir(run_root, index)
    payload = _read_json(sample_dir / "condition_input.json")
    images = payload.get("condition_images") or []
    if not images:
        raise FileNotFoundError(f"missing_condition_image:{sample_dir}")
    return str(images[0])


def _candidate_image_for_sample(run_root: Path, index: int) -> str:
    return str(_sample_dir(run_root, index) / "candidate.png")


def _sample_dir(run_root: Path, index: int) -> Path:
    matches = sorted((run_root / "samples").glob(f"{index:03d}_*"))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected_one_sample_dir:{run_root}:{index}:{len(matches)}")
    return matches[0]


def _target_image_for_sample(target_kind: str, index: int, sample_id: str) -> Path:
    if target_kind == "ct":
        out_dir = OUTPUT_ROOT / "rendered_targets" / "ct"
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"{index:03d}_{sample_id}_target.png"
        if not out.is_file():
            arr = np.load(
                Path("/Users/gary/Desktop/AGM/dataset/AAPM16/ctm2d_benchmark_datasets/aapm16_test_18view_cvgdiff_default_v1")
                / "targets" / "windowed_256" / "window_3000_500" / f"{sample_id}.npy"
            )
            arr = np.clip(np.asarray(arr, dtype=np.float32), 0.0, 1.0)
            Image.fromarray((arr * 255.0).round().astype(np.uint8), mode="L").save(out)
        return out
    if target_kind == "sleipner":
        return _glob_single(Path("/Users/gary/Desktop/AGM/dataset/ccs_sleipner/runtime_v4_prepared/targets/seismic_gray_1024"), f"*{sample_id}*target_seismic_gray_1024.png")
    if target_kind == "openfwi":
        return _glob_single(Path("/Users/gary/Desktop/AGM/dataset/openfwi_velocity_100/runtime_v4_prepared/targets/velocity_rainbow_1024"), f"*{sample_id}*velocity_rainbow_1024.png")
    if target_kind == "fastmri":
        return Path("/Users/gary/Desktop/AGM/dataset/fastMRI_knee_50/targets/fully_sampled_png") / f"{index:04d}.png"
    if target_kind == "dl2sr":
        return Path("/Users/gary/Desktop/AGM/dataset/DL2SR_50/targets/sr_target_png") / f"{index:04d}.png"
    if target_kind == "biosr":
        return Path("/Users/gary/Desktop/AGM/dataset/BioSR_microtubules_50/targets/sim_gt_png") / f"{index:04d}.png"
    if target_kind == "worldstrat":
        return Path("/Users/gary/Desktop/AGM/dataset/WorldStrat_50/targets/pansharpened_rgb_png") / f"{index:04d}.png"
    raise ValueError(f"unsupported_target_kind:{target_kind}")


def _glob_single(root: Path, pattern: str) -> Path:
    matches = sorted(root.glob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected_one_match:{root}:{pattern}:{len(matches)}")
    return matches[0]


def _load_panel_image(path: str | Path, mode: str = "RGB") -> Image.Image:
    image = Image.open(path)
    if mode:
        image = image.convert(mode)
    return image


def _fit_image(image: Image.Image, size: int = 240, background: tuple[int, int, int] = (248, 248, 248)) -> Image.Image:
    image = image.copy()
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), background)
    x = (size - image.width) // 2
    y = (size - image.height) // 2
    canvas.paste(image.convert("RGB"), (x, y))
    return canvas


def _font(size: int) -> ImageFont.ImageFont:
    for candidate in [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def _draw_centered(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, font: ImageFont.ImageFont, fill: tuple[int, int, int]) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    x = xy[0] - (bbox[2] - bbox[0]) // 2
    draw.text((x, xy[1]), text, font=font, fill=fill)


def _make_panel(rows: list[dict[str, Any]], case: str, index: int, output_dir: Path) -> Path:
    gpt = next(row for row in rows if row["model"] == "GPT-image-2" and row["case"] == case and int(row["index"]) == index)
    gemini = next(row for row in rows if row["model"] == "Gemini-2.5-Flash-Image" and row["case"] == case and int(row["index"]) == index)
    sample_id = str(gpt["sample_id"])
    columns = [
        ("Condition", gpt["condition_image"], ""),
        ("GPT-image-2", gpt["candidate_image"], f"F={_fmt(gpt['ssim_fidelity'])}, I={_fmt(gpt['improvement'])}"),
        ("Gemini", gemini["candidate_image"], f"F={_fmt(gemini['ssim_fidelity'])}, I={_fmt(gemini['improvement'])}"),
        ("Target", gpt["target_image"], ""),
    ]
    tile = 240
    header = 82
    label_h = 54
    pad = 18
    width = pad * 2 + tile * len(columns)
    height = header + tile + label_h + pad
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    title_font = _font(20)
    small_font = _font(14)
    draw.text((pad, 14), f"{case} sample {index:03d}", font=title_font, fill=(20, 20, 20))
    draw.text((pad, 42), sample_id[:110], font=small_font, fill=(70, 70, 70))
    for col, (label, path, sublabel) in enumerate(columns):
        x = pad + col * tile
        image = _fit_image(_load_panel_image(path), size=tile)
        canvas.paste(image, (x, header))
        _draw_centered(draw, (x + tile // 2, header + tile + 8), label, small_font, (20, 20, 20))
        if sublabel:
            _draw_centered(draw, (x + tile // 2, header + tile + 28), sublabel, small_font, (80, 80, 80))
    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / f"{case.lower().replace('-', '_')}_{index:03d}_comparison.png"
    canvas.save(out)
    return out


def _make_overview(panel_paths: list[Path], output_root: Path) -> Path:
    panels = [Image.open(path).convert("RGB") for path in panel_paths]
    width = max(image.width for image in panels)
    height = sum(image.height for image in panels) + 18 * (len(panels) - 1)
    canvas = Image.new("RGB", (width, height), (245, 245, 245))
    y = 0
    for image in panels:
        canvas.paste(image, ((width - image.width) // 2, y))
        y += image.height + 18
    out = output_root / "sample_panels" / "overview_gpt_vs_gemini.png"
    canvas.save(out)
    return out


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output_root = Path(args.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    sample_rows: list[dict[str, Any]] = []
    for spec in RUN_SPECS:
        sample_rows.extend(_run_sample_rows(Path(spec["gpt_run"]), spec, "GPT-image-2"))
        sample_rows.extend(_run_sample_rows(Path(spec["gemini_run"]), spec, "Gemini-2.5-Flash-Image"))
    _apply_consistency_weighted_improvement(sample_rows)

    sample_rows.extend(
        _openfwi_rows_for_model(
            "GPT-image-2",
            str(OPENFWI_SPEC["gpt_run_id"]),
            Path(OPENFWI_SPEC["gpt_run"]),
            output_root,
        )
    )
    sample_rows.extend(
        _openfwi_rows_for_model(
            "Gemini-2.5-Flash-Image",
            str(OPENFWI_SPEC["gemini_run_id"]),
            Path(OPENFWI_SPEC["gemini_run"]),
            RUNTIME_ROOT / "evidence_packs" / "gemini_25_flash_smoke5_metrics_v1",
        )
    )

    principal = _principal_rows(sample_rows)
    deltas = _delta_rows(principal)

    panel_dir = output_root / "sample_panels"
    panel_specs = [
        ("CT-FBP", 0),
        ("OpenFWI", 0),
        ("Sleipner", 0),
        ("DL2SR", 0),
        ("BioSR", 0),
        ("WorldStrat", 0),
    ]
    panel_paths = [_make_panel(sample_rows, case, index, panel_dir) for case, index in panel_specs]
    overview = _make_overview(panel_paths, output_root)
    panel_paths.append(overview)

    write_csv(output_root / "matched_sample_metrics.csv", sample_rows)
    write_csv(output_root / "matched_principal_metrics.csv", principal)
    write_csv(output_root / "matched_principal_delta.csv", deltas)
    write_json(
        output_root / "comparison_summary.json",
        {
            "schema": "runtime_v4.gpt_gemini_smoke5_comparison.v1",
            "created_at_utc": utc_now(),
            "sample_rows": len(sample_rows),
            "active_cases": [case for case in CASE_ORDER if case != "RD"],
            "rd_policy": "not_run_for_gemini_marked_dash",
            "principal_metrics": principal,
            "principal_delta": deltas,
            "panels": [str(path) for path in panel_paths],
        },
    )
    _write_markdown(output_root, deltas, principal, panel_paths)

    print(json.dumps({"output_root": str(output_root), "sample_rows": len(sample_rows), "overview": str(overview)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
