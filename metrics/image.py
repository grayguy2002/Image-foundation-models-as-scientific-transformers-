from __future__ import annotations

import math
from typing import Any

import numpy as np


def rmse_255(pred: np.ndarray, target: np.ndarray) -> float:
    diff = np.asarray(pred, dtype=np.float32) - np.asarray(target, dtype=np.float32)
    return float(np.sqrt(np.mean(np.square(diff))) * 255.0)


def psnr_255(rmse_value: float) -> float:
    if rmse_value <= 1e-12:
        return float("inf")
    return float(20.0 * math.log10(255.0 / rmse_value))


def ssim(pred: np.ndarray, target: np.ndarray) -> float:
    try:
        from skimage.metrics import structural_similarity

        pred_f = pred.astype(np.float32)
        target_f = target.astype(np.float32)
        if pred_f.ndim == 3:
            return float(structural_similarity(pred_f, target_f, data_range=1.0, channel_axis=-1))
        return float(structural_similarity(pred_f, target_f, data_range=1.0))
    except Exception:
        x = pred.astype(np.float64)
        y = target.astype(np.float64)
        c1 = 0.01**2
        c2 = 0.03**2
        mux = float(np.mean(x))
        muy = float(np.mean(y))
        vx = float(np.var(x))
        vy = float(np.var(y))
        cxy = float(np.mean((x - mux) * (y - muy)))
        denom = (mux * mux + muy * muy + c1) * (vx + vy + c2)
        return float(((2 * mux * muy + c1) * (2 * cxy + c2)) / denom) if denom else 0.0


def fidelity_row(candidate: str, pred: np.ndarray, target: np.ndarray, *, sample_id: str, index: int) -> dict[str, Any]:
    rmse = rmse_255(pred, target)
    data = np.asarray(pred, dtype=np.float32) * 255.0
    row = {
        "index": index,
        "sample_id": sample_id,
        "candidate": candidate,
        "rmse": rmse,
        "psnr": psnr_255(rmse),
        "ssim": ssim(pred, target),
        "mean": float(np.mean(data)),
        "std": float(np.std(data)),
        "p1": float(np.percentile(data, 1)),
        "p5": float(np.percentile(data, 5)),
        "p50": float(np.percentile(data, 50)),
        "p95": float(np.percentile(data, 95)),
        "p99": float(np.percentile(data, 99)),
    }
    if data.ndim == 3 and data.shape[-1] == 3:
        diff = np.asarray(pred, dtype=np.float32) - np.asarray(target, dtype=np.float32)
        for channel, name in enumerate(["r", "g", "b"]):
            row[f"rmse_{name}"] = float(np.sqrt(np.mean(np.square(diff[..., channel]))) * 255.0)
            row[f"mean_{name}"] = float(np.mean(data[..., channel]))
            row[f"std_{name}"] = float(np.std(data[..., channel]))
    return row


def condition_drift_row(candidate: str, pred: np.ndarray, condition: np.ndarray, *, sample_id: str, index: int) -> dict[str, Any]:
    abs_diff = np.abs(np.asarray(pred, dtype=np.float32) - np.asarray(condition, dtype=np.float32)) * 255.0
    pred_data = pred * 255.0
    cond_data = condition * 255.0
    row = {
        "index": index,
        "sample_id": sample_id,
        "candidate": candidate,
        "condition_rmse": rmse_255(pred, condition),
        "condition_ssim": ssim(pred, condition),
        "mean_shift": float(np.mean(pred_data) - np.mean(cond_data)),
        "std_shift": float(np.std(pred_data) - np.std(cond_data)),
        "p95_abs_diff": float(np.percentile(abs_diff, 95)),
        "p99_abs_diff": float(np.percentile(abs_diff, 99)),
    }
    if pred_data.ndim == 3 and pred_data.shape[-1] == 3:
        for channel, name in enumerate(["r", "g", "b"]):
            row[f"mean_shift_{name}"] = float(np.mean(pred_data[..., channel]) - np.mean(cond_data[..., channel]))
            row[f"std_shift_{name}"] = float(np.std(pred_data[..., channel]) - np.std(cond_data[..., channel]))
    return row
