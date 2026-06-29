from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image

from runtime_v4.core.io import utc_now, write_json


VELOCITY_MIN = 1500.0
VELOCITY_MAX = 4500.0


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


def _load_rgb(path: Path, *, size: int) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    if image.size != (size, size):
        image = image.resize((size, size), Image.Resampling.NEAREST)
    return np.asarray(image, dtype=np.float32) / 255.0


def _load_velocity(path: Path) -> np.ndarray:
    arr = np.asarray(np.load(path), dtype=np.float32)
    arr = np.squeeze(arr)
    if arr.ndim != 2:
        raise ValueError(f"unsupported_velocity_shape:{path}:{arr.shape}")
    return arr


def _decode_rainbow_velocity(rgb: np.ndarray, rainbow: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    colors = np.asarray(rainbow[:, :3], dtype=np.float32)
    flat = np.asarray(rgb, dtype=np.float32).reshape(-1, 3)
    dist2 = np.sum(np.square(flat[:, None, :] - colors[None, :, :]), axis=2)
    index = np.argmin(dist2, axis=1).astype(np.float32)
    min_dist = np.sqrt(np.min(dist2, axis=1)).reshape(rgb.shape[:2])
    velocity = VELOCITY_MIN + (index.reshape(rgb.shape[:2]) / 255.0) * (VELOCITY_MAX - VELOCITY_MIN)
    return velocity.astype(np.float32), min_dist.astype(np.float32)


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)))))


def _mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32))))


def _gradient_magnitude(field: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(np.asarray(field, dtype=np.float32))
    return np.sqrt(np.square(gx) + np.square(gy))


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float32).reshape(-1)
    y = np.asarray(b, dtype=np.float32).reshape(-1)
    sx = float(np.std(x))
    sy = float(np.std(y))
    if sx <= 1e-12 or sy <= 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _sample_dir(run_root: Path, index: int, sample_id: str) -> Path:
    return run_root / "samples" / f"{index:03d}_{sample_id}"


def _row_for_sample(*, dataset_root: Path, rainbow: np.ndarray, run_root: Path, experiment: dict[str, Any], run_result: dict[str, Any], record: dict[str, Any], index: int) -> dict[str, Any] | None:
    sample_id = str(record["sample_id"])
    candidate_image = _sample_dir(run_root, index, sample_id) / "candidate.png"
    if not candidate_image.is_file():
        return None
    target_velocity = _load_velocity(_resolve_path(dataset_root, str(record["velocity_model_npy"])))
    rgb = _load_rgb(candidate_image, size=int(target_velocity.shape[0]))
    candidate_velocity, colormap_distance = _decode_rainbow_velocity(rgb, rainbow)
    target_grad = _gradient_magnitude(target_velocity)
    candidate_grad = _gradient_magnitude(candidate_velocity)
    high_grad_mask = target_grad >= np.percentile(target_grad, 85)
    if not np.any(high_grad_mask):
        high_grad_rmse = float("nan")
    else:
        high_grad_rmse = _rmse(candidate_velocity[high_grad_mask], target_velocity[high_grad_mask])
    vertical_profile_rmse = _rmse(np.mean(candidate_velocity, axis=1), np.mean(target_velocity, axis=1))
    horizontal_profile_rmse = _rmse(np.mean(candidate_velocity, axis=0), np.mean(target_velocity, axis=0))
    target_grad_energy = float(np.mean(np.square(target_grad))) + 1e-12
    candidate_grad_energy = float(np.mean(np.square(candidate_grad)))
    return {
        "run_id": run_root.name,
        "prompt_family_id": experiment.get("prompt_family_id"),
        "candidate_name": run_result.get("candidate_name"),
        "index": index,
        "sample_id": sample_id,
        "dataset": record.get("dataset"),
        "difficulty": record.get("difficulty"),
        "difficulty_rank": int(record.get("difficulty_rank", -1)),
        "source_file_index": int(record.get("source_file_index", -1)),
        "velocity_rmse_mps": _rmse(candidate_velocity, target_velocity),
        "velocity_mae_mps": _mae(candidate_velocity, target_velocity),
        "velocity_bias_mps": float(np.mean(candidate_velocity - target_velocity)),
        "velocity_corr": _safe_corr(candidate_velocity, target_velocity),
        "target_velocity_mean": float(np.mean(target_velocity)),
        "candidate_velocity_mean": float(np.mean(candidate_velocity)),
        "target_velocity_std": float(np.std(target_velocity)),
        "candidate_velocity_std": float(np.std(candidate_velocity)),
        "target_velocity_min": float(np.min(target_velocity)),
        "candidate_velocity_min": float(np.min(candidate_velocity)),
        "target_velocity_max": float(np.max(target_velocity)),
        "candidate_velocity_max": float(np.max(candidate_velocity)),
        "gradient_rmse": _rmse(candidate_grad, target_grad),
        "gradient_energy_ratio": float(candidate_grad_energy / target_grad_energy),
        "high_gradient_velocity_rmse_mps": high_grad_rmse,
        "vertical_profile_rmse_mps": vertical_profile_rmse,
        "horizontal_profile_rmse_mps": horizontal_profile_rmse,
        "mean_colormap_distance": float(np.mean(colormap_distance)),
        "p95_colormap_distance": float(np.percentile(colormap_distance, 95)),
        "candidate_image": str(candidate_image),
    }


def _mean(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return float(np.mean(finite)) if finite else float("nan")


def _summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (str(row["run_id"]), str(row["prompt_family_id"]), str(row["difficulty"]))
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
        "mean_colormap_distance",
        "p95_colormap_distance",
    ]
    summary: list[dict[str, Any]] = []
    for (run_id, prompt, difficulty), items in sorted(groups.items()):
        out: dict[str, Any] = {
            "run_id": run_id,
            "prompt_family_id": prompt,
            "difficulty": difficulty,
            "count": len(items),
        }
        for field in metric_fields:
            out[f"mean_{field}"] = _mean([float(item[field]) for item in items])
        summary.append(out)
    overall_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (str(row["run_id"]), str(row["prompt_family_id"]))
        overall_groups.setdefault(key, []).append(row)
    for (run_id, prompt), items in sorted(overall_groups.items()):
        out = {
            "run_id": run_id,
            "prompt_family_id": prompt,
            "difficulty": "ALL",
            "count": len(items),
        }
        for field in metric_fields:
            out[f"mean_{field}"] = _mean([float(item[field]) for item in items])
        summary.append(out)
    return summary


def build_velocity_audit(*, dataset_root: Path, run_glob: str) -> dict[str, Any]:
    records = _read_manifest(dataset_root)
    rainbow = np.load(dataset_root / "rainbow256.npy")
    run_paths = sorted(Path("/").glob(run_glob[1:])) if run_glob.startswith("/") else sorted(Path().glob(run_glob))
    rows: list[dict[str, Any]] = []
    for run_result_path in run_paths:
        if run_result_path.name != "run_result.json":
            continue
        run_result = _read_json(run_result_path)
        run_root = Path(str(run_result["run_root"]))
        experiment = _read_json(run_root / "experiment.json")
        for index in list(experiment.get("sample_indices") or []):
            record = records[int(index)]
            row = _row_for_sample(
                dataset_root=dataset_root,
                rainbow=rainbow,
                run_root=run_root,
                experiment=experiment,
                run_result=run_result,
                record=record,
                index=int(index),
            )
            if row is not None:
                rows.append(row)
    return {
        "schema": "runtime_v4.openfwi_velocity_audit.v1",
        "created_at_utc": utc_now(),
        "dataset_root": str(dataset_root),
        "run_glob": run_glob,
        "note": "Candidates are decoded through the OpenFWI rainbow256 colormap to approximate velocity-field behavior.",
        "rows": rows,
        "summary": _summarize(rows),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build velocity-field audits for OpenFWI locked runs.")
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--run-glob", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-rows-csv", required=True)
    parser.add_argument("--output-summary-csv", required=True)
    return parser


def _write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(str(key))
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    audit = build_velocity_audit(dataset_root=Path(args.dataset_root).expanduser().resolve(), run_glob=args.run_glob)
    write_json(args.output_json, audit)
    _write_csv(args.output_rows_csv, list(audit["rows"]))
    _write_csv(args.output_summary_csv, list(audit["summary"]))
    print(json.dumps({"json": str(Path(args.output_json).expanduser().resolve()), "rows": len(audit["rows"]), "summary": str(Path(args.output_summary_csv).expanduser().resolve())}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
