from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image

from runtime_v4.core.io import utc_now, write_json


VIS_RANGES = {
    "activator": (-0.31124913692474365, 0.21064689755439758),
    "inhibitor": (-0.17567035555839539, 0.09200756251811981),
}


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_manifest(dataset_root: Path) -> list[dict[str, Any]]:
    return [
        {**json.loads(line), "index": index}
        for index, line in enumerate((dataset_root / "manifest.jsonl").read_text(encoding="utf-8").splitlines())
        if line.strip()
    ]


def _load_candidate_rgb(path: Path) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    if image.size != (128, 128):
        image = image.resize((128, 128), Image.Resampling.BICUBIC)
    return np.asarray(image, dtype=np.float32) / 255.0


def _rgb_to_field(rgb: np.ndarray) -> np.ndarray:
    activator_min, activator_max = VIS_RANGES["activator"]
    inhibitor_min, inhibitor_max = VIS_RANGES["inhibitor"]
    red = rgb[..., 0]
    inhibitor_render = 0.5 * (rgb[..., 1] + rgb[..., 2])
    activator = red * (activator_max - activator_min) + activator_min
    inhibitor = inhibitor_render * (inhibitor_max - inhibitor_min) + inhibitor_min
    return np.stack([activator, inhibitor], axis=0).astype(np.float32)


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)))))


def _spectral_energy(field: np.ndarray) -> np.ndarray:
    spectrum = np.fft.rfft2(field, axes=(-2, -1))
    return np.abs(spectrum) ** 2


def _spectral_relative_error(pred: np.ndarray, target: np.ndarray) -> float:
    pred_energy = _spectral_energy(pred)
    target_energy = _spectral_energy(target)
    denom = float(np.sum(target_energy)) + 1e-12
    return float(np.sum(np.abs(pred_energy - target_energy)) / denom)


def _gradient_magnitude(field: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(field, axis=(-2, -1))
    return np.sqrt(np.square(gx) + np.square(gy))


def _front_rmse(pred: np.ndarray, target: np.ndarray) -> float:
    target_grad = _gradient_magnitude(target)
    threshold = np.percentile(target_grad, 85)
    mask = target_grad >= threshold
    if not np.any(mask):
        return float("nan")
    return _rmse(pred[mask], target[mask])


def _sample_dir(run_root: Path, index: int, sample_id: str) -> Path:
    return run_root / "samples" / f"{index:03d}_{sample_id}"


def build_field_audit(*, dataset_root: Path, run_glob: str) -> dict[str, Any]:
    manifest = {int(row["index"]): row for row in _read_manifest(dataset_root)}
    run_paths = sorted(Path("/").glob(run_glob[1:])) if run_glob.startswith("/") else sorted(Path().glob(run_glob))
    rows: list[dict[str, Any]] = []
    for run_result_path in run_paths:
        if run_result_path.name != "run_result.json":
            continue
        run_result = _read_json(run_result_path)
        run_root = Path(str(run_result["run_root"]))
        experiment = _read_json(run_root / "experiment.json")
        candidate_name = str(run_result["candidate_name"])
        prompt_family_id = str(experiment["prompt_family_id"])
        for index in list(experiment.get("sample_indices") or []):
            record = manifest[int(index)]
            sample_id = str(record["sample_id"])
            sample_npz = np.load(dataset_root / str(record["array_path"]))
            condition_raw = sample_npz["condition"].astype(np.float32)
            target_raw = sample_npz["target"].astype(np.float32)
            candidate_image = _sample_dir(run_root, int(index), sample_id) / "candidate.png"
            if not candidate_image.is_file():
                continue
            candidate_field = _rgb_to_field(_load_candidate_rgb(candidate_image))
            rows.append(
                {
                    "run_id": run_root.name,
                    "prompt_family_id": prompt_family_id,
                    "candidate_name": candidate_name,
                    "index": int(index),
                    "sample_id": sample_id,
                    "trajectory_index": int(record["trajectory_index"]),
                    "difficulty": str(record["difficulty"]),
                    "delta_t": int(record["delta_t"]),
                    "condition_field_rmse": _rmse(condition_raw, target_raw),
                    "candidate_field_rmse": _rmse(candidate_field, target_raw),
                    "delta_field_rmse_vs_condition": _rmse(candidate_field, target_raw) - _rmse(condition_raw, target_raw),
                    "candidate_condition_field_rmse": _rmse(candidate_field, condition_raw),
                    "condition_spectral_rel_error": _spectral_relative_error(condition_raw, target_raw),
                    "candidate_spectral_rel_error": _spectral_relative_error(candidate_field, target_raw),
                    "delta_spectral_rel_error_vs_condition": _spectral_relative_error(candidate_field, target_raw) - _spectral_relative_error(condition_raw, target_raw),
                    "condition_front_rmse": _front_rmse(condition_raw, target_raw),
                    "candidate_front_rmse": _front_rmse(candidate_field, target_raw),
                    "delta_front_rmse_vs_condition": _front_rmse(candidate_field, target_raw) - _front_rmse(condition_raw, target_raw),
                    "condition_mean_activator": float(np.mean(condition_raw[0])),
                    "target_mean_activator": float(np.mean(target_raw[0])),
                    "candidate_mean_activator": float(np.mean(candidate_field[0])),
                    "condition_mean_inhibitor": float(np.mean(condition_raw[1])),
                    "target_mean_inhibitor": float(np.mean(target_raw[1])),
                    "candidate_mean_inhibitor": float(np.mean(candidate_field[1])),
                }
            )
    return {
        "schema": "runtime_v4.reaction_diffusion_field_audit.v1",
        "created_at_utc": utc_now(),
        "dataset_root": str(dataset_root),
        "run_glob": run_glob,
        "rows": rows,
        "summary": _summarize(rows),
    }


def _summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_run: dict[tuple[str, str, str, int], list[dict[str, Any]]] = {}
    for row in rows:
        key = (
            str(row["run_id"]),
            str(row["prompt_family_id"]),
            str(row["difficulty"]),
            int(row["delta_t"]),
        )
        by_run.setdefault(key, []).append(row)
    fields = [
        "condition_field_rmse",
        "candidate_field_rmse",
        "delta_field_rmse_vs_condition",
        "candidate_condition_field_rmse",
        "condition_spectral_rel_error",
        "candidate_spectral_rel_error",
        "delta_spectral_rel_error_vs_condition",
        "condition_front_rmse",
        "candidate_front_rmse",
        "delta_front_rmse_vs_condition",
    ]
    summary: list[dict[str, Any]] = []
    for (run_id, prompt, difficulty, delta_t), items in sorted(by_run.items()):
        out: dict[str, Any] = {
            "run_id": run_id,
            "prompt_family_id": prompt,
            "difficulty": difficulty,
            "delta_t": delta_t,
            "count": len(items),
        }
        for field in fields:
            values = [float(item[field]) for item in items if np.isfinite(float(item[field]))]
            out[f"mean_{field}"] = float(np.mean(values)) if values else float("nan")
            out[f"median_{field}"] = float(np.median(values)) if values else float("nan")
        summary.append(out)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build field-like audits for reaction-diffusion locked runs.")
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--run-glob", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-rows-csv", required=True)
    parser.add_argument("--output-summary-csv", required=True)
    return parser


def _write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    audit = build_field_audit(dataset_root=Path(args.dataset_root).expanduser().resolve(), run_glob=args.run_glob)
    write_json(args.output_json, audit)
    _write_csv(args.output_rows_csv, list(audit["rows"]))
    _write_csv(args.output_summary_csv, list(audit["summary"]))
    print(json.dumps({"json": str(Path(args.output_json).expanduser().resolve()), "rows": len(audit["rows"]), "summary": str(Path(args.output_summary_csv).expanduser().resolve())}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
