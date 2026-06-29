from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, zoom
from scipy.signal import hilbert

from runtime_v4.core.io import utc_now, write_json
from runtime_v4.reports.csv import write_csv
from runtime_v4.scripts.build_openfwi_velocity_audit import (
    VELOCITY_MAX,
    VELOCITY_MIN,
    _decode_rainbow_velocity,
)


RAW_RECORD_SHAPE = (1024, 8001)
DISPLAY_RECORD_SHAPE = (8001, 1024)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_manifest(dataset_root: Path) -> dict[int, dict[str, Any]]:
    rows = []
    for line in (dataset_root / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return {int(row.get("index", index)): row for index, row in enumerate(rows)}


def _resolve_path(dataset_root: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return dataset_root / path


def _expand_glob(pattern: str) -> list[Path]:
    if pattern.startswith("/"):
        return sorted(Path("/").glob(pattern[1:]))
    return sorted(Path().glob(pattern))


def _parse_indices(value: str | None) -> list[int] | None:
    if value is None or not str(value).strip():
        return None
    path = Path(value).expanduser()
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            values = payload.get("sample_indices", payload.get("indices", []))
        else:
            values = payload
        return [int(item) for item in values]
    return [int(item.strip()) for item in str(value).split(",") if item.strip()]


def _load_velocity(path: Path) -> np.ndarray:
    arr = np.asarray(np.load(path), dtype=np.float32)
    arr = np.squeeze(arr)
    if arr.ndim != 2:
        raise ValueError(f"unsupported_velocity_shape:{path}:{arr.shape}")
    return arr


def _load_candidate_velocity(candidate_image: Path, rainbow: np.ndarray, *, native_size: int) -> tuple[np.ndarray, float]:
    image = Image.open(candidate_image).convert("RGB")
    if image.size != (native_size, native_size):
        image = image.resize((native_size, native_size), Image.Resampling.NEAREST)
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    velocity, colormap_distance = _decode_rainbow_velocity(rgb, rainbow)
    return velocity.astype(np.float32), float(np.mean(colormap_distance))


def _prepare_proxy_velocity(native_velocity: np.ndarray, *, grid_size: int, smooth_sigma_source: float = 20.0) -> np.ndarray:
    factors = (float(grid_size) / float(native_velocity.shape[0]), float(grid_size) / float(native_velocity.shape[1]))
    # OpenFWI preprocessing upsamples native 70x70 velocity with nearest interpolation,
    # then smooths with sigma=20 on the 1024x1024 grid. Scale the smoothing radius
    # to the downsampled proxy grid.
    resized = zoom(np.asarray(native_velocity, dtype=np.float32), factors, order=0)
    sigma = max(0.0, float(smooth_sigma_source) * float(grid_size) / 1024.0)
    if sigma > 0:
        resized = gaussian_filter(resized, sigma=sigma, mode="nearest")
    return np.asarray(np.clip(resized, VELOCITY_MIN, VELOCITY_MAX), dtype=np.float32)


def _load_observed_record(record_path: Path) -> np.ndarray:
    values = np.fromfile(record_path, dtype=np.float32)
    expected = RAW_RECORD_SHAPE[0] * RAW_RECORD_SHAPE[1]
    if values.size != expected:
        raise ValueError(f"openfwi_record_size_mismatch:{record_path}:{values.size}:{expected}")
    return values.reshape(DISPLAY_RECORD_SHAPE)


def _resize_record(record_time_receiver: np.ndarray, *, nt: int, receivers: int) -> np.ndarray:
    factors = (float(nt) / float(record_time_receiver.shape[0]), float(receivers) / float(record_time_receiver.shape[1]))
    return np.asarray(zoom(np.asarray(record_time_receiver, dtype=np.float32), factors, order=1), dtype=np.float32)


def _ricker_wavelet(*, fm: float, nt: int, dt: float) -> np.ndarray:
    shift = int((1.0 / float(fm)) / float(dt) + 0.5)
    t = np.arange(nt, dtype=np.float32) * float(dt)
    tt = t - float(shift) * float(dt)
    term = np.float32(np.pi * np.pi * fm * fm) * tt * tt
    return np.asarray((1.0 - 2.0 * term) * np.exp(-term), dtype=np.float32)


def _damping_mask(nz: int, nx: int, *, width: int, strength: float = 3.0, free_surface_top: bool = True) -> np.ndarray:
    mask = np.ones((nz, nx), dtype=np.float32)
    if width <= 0:
        return mask
    ramp = np.linspace(1.0, 0.0, width, endpoint=False, dtype=np.float32)
    factors = np.exp(-float(strength) * np.square(ramp)).astype(np.float32)
    for offset, factor in enumerate(factors):
        mask[:, offset] *= factor
        mask[:, nx - 1 - offset] *= factor
        mask[nz - 1 - offset, :] *= factor
        if not free_surface_top:
            mask[offset, :] *= factor
    return mask


def simulate_acoustic_cpu_proxy(
    velocity_native: np.ndarray,
    *,
    grid_size: int = 96,
    nt: int = 900,
    total_time_s: float = 8.0,
    fm: float = 5.0,
    source_depth_index: int = 2,
    receiver_depth_index: int = 2,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run a downsampled scalar acoustic forward model.

    This is a local CPU proxy for measurement consistency. It preserves the
    OpenFWI source frequency, one central source and near-surface receiver line,
    but uses a downsampled grid and a second-order acoustic update rather than
    the original CUDA compact high-order/PML implementation.
    """

    grid_size = int(grid_size)
    nt = int(nt)
    if grid_size < 16:
        raise ValueError(f"grid_size_too_small:{grid_size}")
    if nt < 8:
        raise ValueError(f"nt_too_small:{nt}")

    velocity = _prepare_proxy_velocity(np.asarray(velocity_native, dtype=np.float32), grid_size=grid_size)
    dx = 10.0 * 1024.0 / float(grid_size)
    dz = dx
    dt = float(total_time_s) / float(max(nt - 1, 1))
    vmax = float(np.max(velocity))
    cfl = vmax * dt * math.sqrt((1.0 / (dx * dx)) + (1.0 / (dz * dz)))
    if cfl >= 0.95:
        stable_dt = 0.95 / (vmax * math.sqrt((1.0 / (dx * dx)) + (1.0 / (dz * dz))))
        dt = float(stable_dt)
    wavelet = _ricker_wavelet(fm=fm, nt=nt, dt=dt)

    src_x = grid_size // 2
    stencil_radius = 1
    src_z = min(max(int(source_depth_index), stencil_radius), grid_size - stencil_radius - 1)
    recv_z = min(max(int(receiver_depth_index), stencil_radius), grid_size - stencil_radius - 1)
    recv_x = np.arange(grid_size, dtype=np.int64)
    damping_width = max(2, int(round(100.0 * float(grid_size) / 1024.0)))
    damping = _damping_mask(grid_size, grid_size, width=damping_width, free_surface_top=True)
    coeff = np.square(velocity * dt / dx).astype(np.float32)

    prev = np.zeros((grid_size, grid_size), dtype=np.float32)
    curr = np.zeros((grid_size, grid_size), dtype=np.float32)
    nxt = np.zeros((grid_size, grid_size), dtype=np.float32)
    record = np.zeros((nt, grid_size), dtype=np.float32)

    for it in range(nt):
        curr[src_z, src_x] += velocity[src_z, src_x] * velocity[src_z, src_x] * dt * dt * wavelet[it]
        lap = np.zeros_like(curr)
        lap[1:-1, 1:-1] = (
            curr[1:-1, 2:]
            + curr[1:-1, :-2]
            + curr[2:, 1:-1]
            + curr[:-2, 1:-1]
            - 4.0 * curr[1:-1, 1:-1]
        )
        nxt[:, :] = 2.0 * curr - prev + coeff * lap
        nxt[0, :] = 0.0
        nxt *= damping
        curr *= damping
        record[it, :] = curr[recv_z, recv_x]
        prev, curr, nxt = curr, nxt, prev

    metadata = {
        "proxy_grid_size": grid_size,
        "proxy_nt": nt,
        "proxy_total_time_s_requested": float(total_time_s),
        "proxy_dt_s": float(dt),
        "proxy_dx_m": float(dx),
        "proxy_dz_m": float(dz),
        "proxy_cfl": float(vmax * dt * math.sqrt((1.0 / (dx * dx)) + (1.0 / (dz * dz)))),
        "source_frequency_hz": float(fm),
        "source_x_index": int(src_x),
        "source_z_index": int(src_z),
        "receiver_z_index": int(recv_z),
        "damping_width": int(damping_width),
        "boundary": "free_surface_top_with_absorbing_left_right_bottom_proxy",
        "equation": "2D scalar acoustic second-order time/space CPU proxy",
    }
    return record, metadata


def _standardize(record: np.ndarray) -> np.ndarray:
    arr = np.asarray(record, dtype=np.float32)
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    if not math.isfinite(std) or std <= 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - mean) / std).astype(np.float32)


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float32).reshape(-1)
    y = np.asarray(b, dtype=np.float32).reshape(-1)
    sx = float(np.std(x))
    sy = float(np.std(y))
    if sx <= 1e-12 or sy <= 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)))))


def _record_metrics(synthetic: np.ndarray, observed: np.ndarray) -> dict[str, float]:
    syn_z = _standardize(synthetic)
    obs_z = _standardize(observed)
    abs_syn = np.abs(syn_z)
    abs_obs = np.abs(obs_z)
    try:
        env_syn = np.abs(hilbert(syn_z, axis=0))
        env_obs = np.abs(hilbert(obs_z, axis=0))
        envelope_corr = _safe_corr(env_syn, env_obs)
        envelope_nrmse = _rmse(_standardize(env_syn), _standardize(env_obs))
    except Exception:
        envelope_corr = _safe_corr(abs_syn, abs_obs)
        envelope_nrmse = _rmse(_standardize(abs_syn), _standardize(abs_obs))
    energy_time_syn = np.sqrt(np.mean(np.square(syn_z), axis=1))
    energy_time_obs = np.sqrt(np.mean(np.square(obs_z), axis=1))
    energy_receiver_syn = np.sqrt(np.mean(np.square(syn_z), axis=0))
    energy_receiver_obs = np.sqrt(np.mean(np.square(obs_z), axis=0))
    feature_values = [
        _safe_corr(abs_syn, abs_obs),
        envelope_corr,
        _safe_corr(energy_time_syn, energy_time_obs),
        _safe_corr(energy_receiver_syn, energy_receiver_obs),
    ]
    feature_values = [max(0.0, value) for value in feature_values if math.isfinite(value)]
    feature_similarity = float(np.mean(feature_values)) if feature_values else float("nan")
    zscore_nrmse = _rmse(syn_z, obs_z)
    error_score = 1.0 / (1.0 + zscore_nrmse)
    if math.isfinite(feature_similarity):
        score = 0.5 * error_score + 0.5 * feature_similarity
    else:
        score = error_score
    return {
        "record_zscore_nrmse": zscore_nrmse,
        "record_corr": _safe_corr(syn_z, obs_z),
        "record_abs_corr": _safe_corr(abs_syn, abs_obs),
        "record_envelope_corr": envelope_corr,
        "record_envelope_zscore_nrmse": envelope_nrmse,
        "record_energy_time_corr": _safe_corr(energy_time_syn, energy_time_obs),
        "record_energy_receiver_corr": _safe_corr(energy_receiver_syn, energy_receiver_obs),
        "record_feature_similarity": feature_similarity,
        "forward_consistency_proxy_score": float(score),
    }


def _sample_dir(run_root: Path, index: int, sample_id: str) -> Path:
    return run_root / "samples" / f"{index:03d}_{sample_id}"


def _mean(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return float(np.mean(finite)) if finite else float("nan")


def _summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    metric_fields = [
        "record_zscore_nrmse",
        "record_corr",
        "record_abs_corr",
        "record_envelope_corr",
        "record_envelope_zscore_nrmse",
        "record_energy_time_corr",
        "record_energy_receiver_corr",
        "record_feature_similarity",
        "forward_consistency_proxy_score",
        "candidate_record_nrmse_ratio_to_target",
        "candidate_score_delta_to_target",
    ]
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (str(row["run_id"]), str(row["source_type"]), str(row.get("difficulty", "ALL")))
        groups.setdefault(key, []).append(row)
    summary: list[dict[str, Any]] = []
    for (run_id, source_type, difficulty), items in sorted(groups.items()):
        out: dict[str, Any] = {
            "run_id": run_id,
            "source_type": source_type,
            "difficulty": difficulty,
            "count": len(items),
        }
        for field in metric_fields:
            out[f"mean_{field}"] = _mean([float(item[field]) for item in items if field in item and item[field] != ""])
        summary.append(out)
    overall: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        overall.setdefault((str(row["run_id"]), str(row["source_type"])), []).append(row)
    for (run_id, source_type), items in sorted(overall.items()):
        out = {
            "run_id": run_id,
            "source_type": source_type,
            "difficulty": "ALL",
            "count": len(items),
        }
        for field in metric_fields:
            out[f"mean_{field}"] = _mean([float(item[field]) for item in items if field in item and item[field] != ""])
        summary.append(out)
    return summary


def _calibration_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    target_rows = [row for row in rows if row.get("source_type") == "target_reference"]
    candidate_rows = [row for row in rows if row.get("source_type") == "candidate"]
    ratios = [float(row["candidate_record_nrmse_ratio_to_target"]) for row in candidate_rows if math.isfinite(float(row["candidate_record_nrmse_ratio_to_target"]))]
    score_deltas = [float(row["candidate_score_delta_to_target"]) for row in candidate_rows if math.isfinite(float(row["candidate_score_delta_to_target"]))]
    return {
        "target_calibration_count": len(target_rows),
        "candidate_count": len(candidate_rows),
        "mean_target_record_zscore_nrmse": _mean([float(row["record_zscore_nrmse"]) for row in target_rows]),
        "mean_target_record_feature_similarity": _mean([float(row["record_feature_similarity"]) for row in target_rows]),
        "mean_target_forward_consistency_proxy_score": _mean([float(row["forward_consistency_proxy_score"]) for row in target_rows]),
        "mean_candidate_record_nrmse_ratio_to_target": _mean(ratios),
        "mean_candidate_score_delta_to_target": _mean(score_deltas),
        "target_beats_candidate_nrmse_rate": float(np.mean([1.0 if ratio > 1.0 else 0.0 for ratio in ratios])) if ratios else float("nan"),
        "candidate_beats_target_score_rate": float(np.mean([1.0 if delta > 0.0 else 0.0 for delta in score_deltas])) if score_deltas else float("nan"),
    }


def build_cpu_forward_consistency_audit(
    *,
    dataset_root: Path,
    run_globs: list[str],
    grid_size: int = 96,
    nt: int = 900,
    total_time_s: float = 8.0,
    max_samples: int = 0,
    sample_indices: list[int] | None = None,
) -> dict[str, Any]:
    dataset_root = dataset_root.expanduser().resolve()
    records = _read_manifest(dataset_root)
    rainbow = np.load(dataset_root / "rainbow256.npy")
    rows: list[dict[str, Any]] = []
    target_cache: dict[int, tuple[np.ndarray, dict[str, Any], dict[str, float]]] = {}

    run_paths: list[Path] = []
    for run_glob in run_globs:
        run_paths.extend(_expand_glob(run_glob))
    run_paths = sorted({path.resolve() for path in run_paths if path.name == "run_result.json"})

    def target_metrics_for(index: int, record: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any], dict[str, float]]:
        if index not in target_cache:
            target_velocity = _load_velocity(_resolve_path(dataset_root, str(record["velocity_model_npy"])))
            observed = _resize_record(_load_observed_record(_resolve_path(dataset_root, str(record["record_bin"]))), nt=nt, receivers=grid_size)
            synthetic, proxy_meta = simulate_acoustic_cpu_proxy(
                target_velocity,
                grid_size=grid_size,
                nt=nt,
                total_time_s=total_time_s,
            )
            target_cache[index] = (observed, proxy_meta, _record_metrics(synthetic, observed))
        return target_cache[index]

    selected_for_target: list[int] = []
    if sample_indices is not None:
        selected_for_target = [int(index) for index in sample_indices]
    elif not run_paths:
        selected_for_target = sorted(records)
    if max_samples > 0:
        selected_for_target = selected_for_target[: int(max_samples)]

    for index in selected_for_target:
        record = records[int(index)]
        _, proxy_meta, target_metrics = target_metrics_for(int(index), record)
        rows.append(
            {
                "run_id": "TARGET_CALIBRATION",
                "prompt_family_id": "target_reference",
                "source_type": "target_reference",
                "index": int(index),
                "sample_id": str(record["sample_id"]),
                "dataset": record.get("dataset"),
                "difficulty": record.get("difficulty"),
                "difficulty_rank": int(record.get("difficulty_rank", -1)),
                "candidate_image": "",
                "mean_colormap_distance": "",
                **target_metrics,
                "candidate_record_nrmse_ratio_to_target": float("nan"),
                "candidate_score_delta_to_target": float("nan"),
                **proxy_meta,
            }
        )

    seen_target_rows: set[int] = set(selected_for_target)
    for run_result_path in run_paths:
        run_result = _read_json(run_result_path)
        run_root = Path(str(run_result["run_root"]))
        experiment = _read_json(run_root / "experiment.json")
        indices = [int(index) for index in (experiment.get("sample_indices") or [])]
        if sample_indices is not None:
            allowed = set(int(index) for index in sample_indices)
            indices = [index for index in indices if index in allowed]
        if max_samples > 0:
            indices = indices[: int(max_samples)]
        for index in indices:
            record = records[int(index)]
            sample_id = str(record["sample_id"])
            candidate_image = _sample_dir(run_root, index, sample_id) / "candidate.png"
            if not candidate_image.is_file():
                continue
            observed, proxy_meta, target_metrics = target_metrics_for(index, record)
            if index not in seen_target_rows:
                rows.append(
                    {
                        "run_id": "TARGET_CALIBRATION",
                        "prompt_family_id": "target_reference",
                        "source_type": "target_reference",
                        "index": int(index),
                        "sample_id": sample_id,
                        "dataset": record.get("dataset"),
                        "difficulty": record.get("difficulty"),
                        "difficulty_rank": int(record.get("difficulty_rank", -1)),
                        "candidate_image": "",
                        "mean_colormap_distance": "",
                        **target_metrics,
                        "candidate_record_nrmse_ratio_to_target": float("nan"),
                        "candidate_score_delta_to_target": float("nan"),
                        **proxy_meta,
                    }
                )
                seen_target_rows.add(index)
            target_velocity = _load_velocity(_resolve_path(dataset_root, str(record["velocity_model_npy"])))
            candidate_velocity, colormap_distance = _load_candidate_velocity(candidate_image, rainbow, native_size=int(target_velocity.shape[0]))
            synthetic, _ = simulate_acoustic_cpu_proxy(
                candidate_velocity,
                grid_size=grid_size,
                nt=nt,
                total_time_s=total_time_s,
            )
            metrics = _record_metrics(synthetic, observed)
            target_nrmse = float(target_metrics["record_zscore_nrmse"])
            metrics["candidate_record_nrmse_ratio_to_target"] = float(metrics["record_zscore_nrmse"] / target_nrmse) if target_nrmse > 0 else float("nan")
            metrics["candidate_score_delta_to_target"] = float(metrics["forward_consistency_proxy_score"] - target_metrics["forward_consistency_proxy_score"])
            rows.append(
                {
                    "run_id": run_root.name,
                    "prompt_family_id": experiment.get("prompt_family_id"),
                    "candidate_name": run_result.get("candidate_name"),
                    "source_type": "candidate",
                    "index": int(index),
                    "sample_id": sample_id,
                    "dataset": record.get("dataset"),
                    "difficulty": record.get("difficulty"),
                    "difficulty_rank": int(record.get("difficulty_rank", -1)),
                    "candidate_image": str(candidate_image),
                    "mean_colormap_distance": colormap_distance,
                    "target_record_zscore_nrmse": target_metrics["record_zscore_nrmse"],
                    "target_forward_consistency_proxy_score": target_metrics["forward_consistency_proxy_score"],
                    **metrics,
                    **proxy_meta,
                }
            )

    return {
        "schema": "runtime_v4.openfwi_cpu_forward_consistency_proxy.v1",
        "created_at_utc": utc_now(),
        "dataset_root": str(dataset_root),
        "run_globs": list(run_globs),
        "grid_size": int(grid_size),
        "nt": int(nt),
        "total_time_s": float(total_time_s),
        "max_samples": int(max_samples),
        "sample_indices": sample_indices,
        "note": (
            "Downsampled local CPU scalar-acoustic forward-consistency proxy for OpenFWI Evidence Binding. "
            "It is parameter-aligned to the dataset source/receiver geometry and Ricker frequency, but is not "
            "a full CUDA-equivalent reproduction of the original 1024x1024 high-order/PML simulator."
        ),
        "validity_rule": (
            "Use candidate forward-consistency only with target calibration. If target-reference proxy records "
            "do not score better than generated candidates, this audit remains proxy-limited rather than a "
            "strong physical consistency metric."
        ),
        "rows": rows,
        "summary": _summarize(rows),
        "calibration": _calibration_summary(rows),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build an OpenFWI CPU forward-consistency proxy audit.")
    parser.add_argument("--dataset-root", default="/Users/gary/Desktop/AGM/dataset/openfwi_velocity_100/runtime_v4_prepared")
    parser.add_argument("--run-glob", action="append", default=[], help="Glob to run_result.json. Can be repeated.")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--grid-size", type=int, default=96)
    parser.add_argument("--nt", type=int, default=900)
    parser.add_argument("--total-time-s", type=float, default=8.0)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--sample-indices", default=None, help="Comma-separated indices or JSON file.")
    return parser


def _write_readme(output_root: Path, audit: dict[str, Any]) -> None:
    calibration = audit["calibration"]
    lines = [
        "# OpenFWI CPU Forward Consistency Proxy",
        "",
        "This evidence pack upgrades OpenFWI Evidence Binding from image-space velocity checks to a local measurement-conditioned proxy:",
        "",
        "`generated velocity -> downsampled CPU acoustic forward model -> compare with input seismic record`",
        "",
        "The proxy preserves the OpenFWI single-source near-surface acquisition pattern and 5 Hz Ricker source, but runs on a downsampled grid with a second-order scalar acoustic update. It is not a full replacement for the original CUDA simulator.",
        "",
        "## Calibration",
        "",
        f"- target calibration rows: {calibration['target_calibration_count']}",
        f"- candidate rows: {calibration['candidate_count']}",
        f"- mean target record z-score NRMSE: {calibration['mean_target_record_zscore_nrmse']:.6g}",
        f"- mean target feature similarity: {calibration['mean_target_record_feature_similarity']:.6g}",
        f"- mean target proxy score: {calibration['mean_target_forward_consistency_proxy_score']:.6g}",
        f"- mean candidate NRMSE / target NRMSE: {calibration['mean_candidate_record_nrmse_ratio_to_target']:.6g}",
        f"- target beats candidate NRMSE rate: {calibration['target_beats_candidate_nrmse_rate']:.6g}",
        "",
        "If target-reference proxy records do not consistently beat candidate records, this pack should be reported as a proxy-limited audit rather than strong physical Evidence Binding.",
    ]
    (output_root / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_globs = list(args.run_glob)
    audit = build_cpu_forward_consistency_audit(
        dataset_root=Path(args.dataset_root),
        run_globs=run_globs,
        grid_size=int(args.grid_size),
        nt=int(args.nt),
        total_time_s=float(args.total_time_s),
        max_samples=int(args.max_samples),
        sample_indices=_parse_indices(args.sample_indices),
    )
    output_root = Path(args.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    write_json(output_root / "openfwi_cpu_forward_consistency_proxy.json", audit)
    write_csv(output_root / "openfwi_cpu_forward_consistency_proxy_rows.csv", list(audit["rows"]))
    write_csv(output_root / "openfwi_cpu_forward_consistency_proxy_summary.csv", list(audit["summary"]))
    write_json(output_root / "openfwi_cpu_forward_consistency_proxy_calibration.json", audit["calibration"])
    _write_readme(output_root, audit)
    print(
        json.dumps(
            {
                "output_root": str(output_root),
                "rows": len(audit["rows"]),
                "candidate_rows": audit["calibration"]["candidate_count"],
                "target_calibration_rows": audit["calibration"]["target_calibration_count"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
