from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

from runtime_v4.core.io import utc_now, write_json
from runtime_v4.reports.csv import write_csv


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).expanduser().resolve().read_text(encoding="utf-8"))


def _read_manifest(dataset_root: Path) -> dict[int, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in (dataset_root / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return {int(row.get("index", index)): row for index, row in enumerate(rows)}


def _load_velocity(path: str | Path) -> np.ndarray:
    arr = np.asarray(np.load(Path(path).expanduser().resolve()), dtype=np.float32)
    arr = np.squeeze(arr)
    if arr.ndim != 2:
        raise ValueError(f"unsupported_velocity_shape:{path}:{arr.shape}")
    return arr


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)))))


def _mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32))))


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float32).reshape(-1)
    y = np.asarray(b, dtype=np.float32).reshape(-1)
    if float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _gradient_magnitude(field: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(np.asarray(field, dtype=np.float32))
    return np.sqrt(np.square(gx) + np.square(gy))


def _mean(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return float(np.mean(finite)) if finite else float("nan")


def _parse_indices(value: str) -> list[int]:
    target = Path(value).expanduser()
    if target.is_file():
        payload = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            values = payload.get("sample_indices", payload.get("indices", []))
        else:
            values = payload
        return [int(item) for item in values]
    if not value.strip():
        return []
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def _prior_from_pool(pool: np.ndarray, mode: str, shape: tuple[int, int]) -> np.ndarray:
    if pool.size == 0:
        raise ValueError("empty_prior_pool")
    if mode == "mean_field":
        return np.asarray(np.mean(pool, axis=0), dtype=np.float32)
    if mode == "depth_profile":
        profile = np.mean(pool, axis=(0, 2))
        return np.asarray(np.tile(profile[:, None], (1, shape[1])), dtype=np.float32)
    raise ValueError(f"unsupported_prior_mode:{mode}")


def _row_for_baseline(
    *,
    baseline_id: str,
    train_source: str,
    mode: str,
    record: dict[str, Any],
    index: int,
    target: np.ndarray,
    prior: np.ndarray,
) -> dict[str, Any]:
    target_grad = _gradient_magnitude(target)
    prior_grad = _gradient_magnitude(prior)
    high_grad_mask = target_grad >= np.percentile(target_grad, 85)
    high_grad_rmse = _rmse(prior[high_grad_mask], target[high_grad_mask]) if np.any(high_grad_mask) else float("nan")
    target_grad_energy = float(np.mean(np.square(target_grad))) + 1e-12
    prior_grad_energy = float(np.mean(np.square(prior_grad)))
    return {
        "baseline_id": baseline_id,
        "train_source": train_source,
        "prior_mode": mode,
        "index": index,
        "sample_id": record.get("sample_id"),
        "dataset": record.get("dataset"),
        "difficulty": record.get("difficulty"),
        "difficulty_rank": int(record.get("difficulty_rank", -1)),
        "source_file_index": int(record.get("source_file_index", -1)),
        "velocity_rmse_mps": _rmse(prior, target),
        "velocity_mae_mps": _mae(prior, target),
        "velocity_bias_mps": float(np.mean(prior - target)),
        "velocity_corr": _safe_corr(prior, target),
        "target_velocity_mean": float(np.mean(target)),
        "prior_velocity_mean": float(np.mean(prior)),
        "target_velocity_std": float(np.std(target)),
        "prior_velocity_std": float(np.std(prior)),
        "target_velocity_min": float(np.min(target)),
        "prior_velocity_min": float(np.min(prior)),
        "target_velocity_max": float(np.max(target)),
        "prior_velocity_max": float(np.max(prior)),
        "gradient_rmse": _rmse(prior_grad, target_grad),
        "gradient_energy_ratio": float(prior_grad_energy / target_grad_energy),
        "high_gradient_velocity_rmse_mps": high_grad_rmse,
        "vertical_profile_rmse_mps": _rmse(np.mean(prior, axis=1), np.mean(target, axis=1)),
        "horizontal_profile_rmse_mps": _rmse(np.mean(prior, axis=0), np.mean(target, axis=0)),
    }


def _summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (str(row["baseline_id"]), str(row["train_source"]), str(row["difficulty"]))
        groups.setdefault(key, []).append(row)
    metric_fields = [
        "velocity_rmse_mps",
        "velocity_mae_mps",
        "velocity_bias_mps",
        "velocity_corr",
        "gradient_rmse",
        "gradient_energy_ratio",
        "high_gradient_velocity_rmse_mps",
        "vertical_profile_rmse_mps",
        "horizontal_profile_rmse_mps",
    ]
    summary: list[dict[str, Any]] = []
    for (baseline_id, train_source, difficulty), items in sorted(groups.items()):
        out: dict[str, Any] = {
            "baseline_id": baseline_id,
            "train_source": train_source,
            "difficulty": difficulty,
            "count": len(items),
        }
        for field in metric_fields:
            out[f"mean_{field}"] = _mean([float(item[field]) for item in items])
        summary.append(out)
    overall_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (str(row["baseline_id"]), str(row["train_source"]))
        overall_groups.setdefault(key, []).append(row)
    for (baseline_id, train_source), items in sorted(overall_groups.items()):
        out = {
            "baseline_id": baseline_id,
            "train_source": train_source,
            "difficulty": "ALL",
            "count": len(items),
        }
        for field in metric_fields:
            out[f"mean_{field}"] = _mean([float(item[field]) for item in items])
        summary.append(out)
    return summary


def build_prior_baseline_audit(*, dataset_root: Path, sample_indices: list[int]) -> dict[str, Any]:
    records = _read_manifest(dataset_root)
    all_indices = sorted(records)
    if not sample_indices:
        sample_indices = all_indices
    sample_set = set(sample_indices)
    velocity_by_index = {index: _load_velocity(records[index]["velocity_model_npy"]) for index in all_indices}
    shape = next(iter(velocity_by_index.values())).shape
    rows: list[dict[str, Any]] = []
    baseline_specs = [
        ("openfwi_loo_depth_profile_prior", "locked_partset_leave_one_out", "depth_profile"),
        ("openfwi_loo_mean_field_prior", "locked_partset_leave_one_out", "mean_field"),
        ("openfwi_heldout_depth_profile_prior", "prepared_set_heldout_excluding_locked_partset", "depth_profile"),
        ("openfwi_heldout_mean_field_prior", "prepared_set_heldout_excluding_locked_partset", "mean_field"),
        ("openfwi_difficulty_heldout_depth_profile_prior", "difficulty_heldout_excluding_locked_partset", "depth_profile"),
        ("openfwi_difficulty_heldout_mean_field_prior", "difficulty_heldout_excluding_locked_partset", "mean_field"),
    ]
    for index in sample_indices:
        record = records[index]
        target = velocity_by_index[index]
        for baseline_id, train_source, mode in baseline_specs:
            if train_source == "locked_partset_leave_one_out":
                pool_indices = [item for item in sample_indices if item != index]
            elif train_source == "prepared_set_heldout_excluding_locked_partset":
                pool_indices = [item for item in all_indices if item not in sample_set]
            elif train_source == "difficulty_heldout_excluding_locked_partset":
                pool_indices = [
                    item
                    for item in all_indices
                    if item not in sample_set and records[item].get("difficulty") == record.get("difficulty")
                ]
                if not pool_indices:
                    pool_indices = [item for item in all_indices if item not in sample_set]
            else:
                raise ValueError(f"unsupported_train_source:{train_source}")
            pool = np.stack([velocity_by_index[item] for item in pool_indices], axis=0)
            prior = _prior_from_pool(pool, mode, shape)
            rows.append(
                _row_for_baseline(
                    baseline_id=baseline_id,
                    train_source=train_source,
                    mode=mode,
                    record=record,
                    index=index,
                    target=target,
                    prior=prior,
                )
            )
    return {
        "schema": "runtime_v4.openfwi_prior_baseline_audit.v1",
        "created_at_utc": utc_now(),
        "dataset_root": str(dataset_root),
        "sample_indices": list(sample_indices),
        "note": "OpenFWI non-measurement velocity priors. These baselines do not use the seismic gather; they test whether image-model outputs beat target-like generic velocity priors.",
        "rows": rows,
        "summary": _summarize(rows),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build OpenFWI non-measurement prior baselines for modeling-gain audits.")
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--sample-indices", required=True, help="Comma-separated indices or JSON file with sample_indices/indices.")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-rows-csv", required=True)
    parser.add_argument("--output-summary-csv", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    audit = build_prior_baseline_audit(
        dataset_root=Path(args.dataset_root).expanduser().resolve(),
        sample_indices=_parse_indices(args.sample_indices),
    )
    write_json(args.output_json, audit)
    write_csv(args.output_rows_csv, list(audit["rows"]))
    write_csv(args.output_summary_csv, list(audit["summary"]))
    print(
        json.dumps(
            {
                "json": str(Path(args.output_json).expanduser().resolve()),
                "rows": len(audit["rows"]),
                "summary": str(Path(args.output_summary_csv).expanduser().resolve()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
