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


def _load_gray(path: Path, *, size: int = 256) -> np.ndarray:
    image = Image.open(path).convert("L")
    if image.size != (size, size):
        image = image.resize((size, size), Image.Resampling.BICUBIC)
    return np.asarray(image, dtype=np.float32) / 255.0


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)))))


def _mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32))))


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float32).reshape(-1)
    y = np.asarray(b, dtype=np.float32).reshape(-1)
    sx = float(np.std(x))
    sy = float(np.std(y))
    if sx <= 1e-12 or sy <= 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _gradient_magnitude(field: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(np.asarray(field, dtype=np.float32))
    return np.sqrt(np.square(gx) + np.square(gy))


def _sample_dir(run_root: Path, index: int, sample_id: str) -> Path:
    return run_root / "samples" / f"{index:03d}_{sample_id}"


def _row_for_sample(*, dataset_root: Path, run_root: Path, experiment: dict[str, Any], run_result: dict[str, Any], record: dict[str, Any], index: int) -> dict[str, Any] | None:
    sample_id = str(record["sample_id"])
    candidate_image = _sample_dir(run_root, index, sample_id) / "candidate.png"
    if not candidate_image.is_file():
        return None
    condition = _load_gray(_resolve_path(dataset_root, str(record["condition_seismic_gray_1024"])))
    target = _load_gray(_resolve_path(dataset_root, str(record["target_seismic_gray_1024"])))
    candidate = _load_gray(candidate_image)
    true_delta = target - condition
    candidate_delta = candidate - condition
    condition_delta = np.zeros_like(true_delta)
    true_delta_abs = np.abs(true_delta)
    mask = true_delta_abs >= np.percentile(true_delta_abs, 85)
    if not np.any(mask):
        plume_delta_rmse = float("nan")
        plume_delta_mae = float("nan")
    else:
        plume_delta_rmse = _rmse(candidate_delta[mask], true_delta[mask])
        plume_delta_mae = _mae(candidate_delta[mask], true_delta[mask])
    target_grad = _gradient_magnitude(target)
    candidate_grad = _gradient_magnitude(candidate)
    condition_grad = _gradient_magnitude(condition)
    return {
        "run_id": run_root.name,
        "prompt_family_id": experiment.get("prompt_family_id"),
        "candidate_name": run_result.get("candidate_name"),
        "index": index,
        "sample_id": sample_id,
        "year_pair": record.get("year_pair"),
        "axis": record.get("axis"),
        "slice_index": int(record.get("slice_index", -1)),
        "slice_fraction": float(record.get("slice_fraction", float("nan"))),
        "condition_to_target_rmse": _rmse(condition, target),
        "candidate_to_target_rmse": _rmse(candidate, target),
        "delta_rmse_vs_condition": _rmse(candidate, target) - _rmse(condition, target),
        "candidate_to_condition_rmse": _rmse(candidate, condition),
        "true_delta_rmse_vs_zero": _rmse(true_delta, condition_delta),
        "candidate_delta_rmse": _rmse(candidate_delta, true_delta),
        "candidate_delta_mae": _mae(candidate_delta, true_delta),
        "candidate_delta_corr": _safe_corr(candidate_delta, true_delta),
        "candidate_delta_energy_ratio": float((np.mean(np.square(candidate_delta)) + 1e-12) / (np.mean(np.square(true_delta)) + 1e-12)),
        "plume_mask_delta_rmse": plume_delta_rmse,
        "plume_mask_delta_mae": plume_delta_mae,
        "condition_gradient_rmse": _rmse(condition_grad, target_grad),
        "candidate_gradient_rmse": _rmse(candidate_grad, target_grad),
        "delta_gradient_rmse_vs_condition": _rmse(candidate_grad, target_grad) - _rmse(condition_grad, target_grad),
        "candidate_mean_shift_vs_condition": float(np.mean(candidate - condition)),
        "target_mean_shift_vs_condition": float(np.mean(target - condition)),
        "candidate_std_shift_vs_condition": float(np.std(candidate) - np.std(condition)),
        "target_std_shift_vs_condition": float(np.std(target) - np.std(condition)),
        "candidate_image": str(candidate_image),
    }


def _mean(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return float(np.mean(finite)) if finite else float("nan")


def _summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (str(row["run_id"]), str(row["prompt_family_id"]), str(row["axis"]))
        groups.setdefault(key, []).append(row)
    metric_fields = [
        "condition_to_target_rmse",
        "candidate_to_target_rmse",
        "delta_rmse_vs_condition",
        "candidate_to_condition_rmse",
        "candidate_delta_rmse",
        "candidate_delta_mae",
        "candidate_delta_corr",
        "candidate_delta_energy_ratio",
        "plume_mask_delta_rmse",
        "plume_mask_delta_mae",
        "condition_gradient_rmse",
        "candidate_gradient_rmse",
        "delta_gradient_rmse_vs_condition",
        "candidate_mean_shift_vs_condition",
        "target_mean_shift_vs_condition",
        "candidate_std_shift_vs_condition",
        "target_std_shift_vs_condition",
    ]
    summary: list[dict[str, Any]] = []
    for (run_id, prompt, axis), items in sorted(groups.items()):
        out: dict[str, Any] = {
            "run_id": run_id,
            "prompt_family_id": prompt,
            "axis": axis,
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
            "axis": "ALL",
            "count": len(items),
        }
        for field in metric_fields:
            out[f"mean_{field}"] = _mean([float(item[field]) for item in items])
        summary.append(out)
    return summary


def build_timelapse_audit(*, dataset_root: Path, run_glob: str) -> dict[str, Any]:
    records = _read_manifest(dataset_root)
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
                run_root=run_root,
                experiment=experiment,
                run_result=run_result,
                record=record,
                index=int(index),
            )
            if row is not None:
                rows.append(row)
    return {
        "schema": "runtime_v4.sleipner_timelapse_audit.v1",
        "created_at_utc": utc_now(),
        "dataset_root": str(dataset_root),
        "run_glob": run_glob,
        "note": "Rendered seismic sections are audited through time-lapse delta and high-change masks; the later survey is a real field reference, not a perfect oracle.",
        "rows": rows,
        "summary": _summarize(rows),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build time-lapse delta audits for Sleipner locked runs.")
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
    audit = build_timelapse_audit(dataset_root=Path(args.dataset_root).expanduser().resolve(), run_glob=args.run_glob)
    write_json(args.output_json, audit)
    _write_csv(args.output_rows_csv, list(audit["rows"]))
    _write_csv(args.output_summary_csv, list(audit["summary"]))
    print(json.dumps({"json": str(Path(args.output_json).expanduser().resolve()), "rows": len(audit["rows"]), "summary": str(Path(args.output_summary_csv).expanduser().resolve())}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
