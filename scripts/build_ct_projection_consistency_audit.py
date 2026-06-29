from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics
import sys
from typing import Any

import numpy as np

from runtime_v4.core.io import read_json, utc_now, write_json
from runtime_v4.reports.csv import write_csv
from runtime_v4.tasks.ct_sparse_view.data import CTSparseViewTask


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a CT Radon projection-consistency proxy audit.")
    parser.add_argument("--evidence-pack", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-md", required=True)
    parser.add_argument("--num-views", type=int, default=18)
    return parser


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).expanduser().resolve().open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _rmse(pred: np.ndarray, target: np.ndarray) -> float:
    diff = np.asarray(pred, dtype=np.float32) - np.asarray(target, dtype=np.float32)
    return float(np.sqrt(np.mean(np.square(diff))))


def _pearson(x: list[float], y: list[float]) -> float:
    if len(x) != len(y) or len(x) < 2:
        return float("nan")
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    x_std = float(np.std(x_arr))
    y_std = float(np.std(y_arr))
    if x_std <= 1e-12 or y_std <= 1e-12:
        return float("nan")
    return float(np.corrcoef(x_arr, y_arr)[0, 1])


def _mean(values: list[float]) -> float:
    return float(statistics.mean(values)) if values else float("nan")


def _median(values: list[float]) -> float:
    return float(statistics.median(values)) if values else float("nan")


def _radon_projection(array: np.ndarray, *, num_views: int) -> np.ndarray:
    try:
        from skimage.transform import radon
    except Exception as exc:
        raise RuntimeError("skimage_required_for_projection_consistency_audit") from exc
    theta = np.linspace(0.0, 180.0, int(num_views), endpoint=False)
    return np.asarray(radon(np.asarray(array, dtype=np.float32), theta=theta, circle=False), dtype=np.float32)


def _projection_rows(evidence_pack: Path, dataset_root: Path, *, num_views: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sample_rows = _read_csv(evidence_pack / "sample_metrics_reviews.csv")
    task = CTSparseViewTask(dataset_root)
    projection_cache: dict[tuple[str, str], np.ndarray] = {}

    def projection(kind: str, path: str, sample_index: int) -> np.ndarray:
        key = (kind, path)
        if key in projection_cache:
            return projection_cache[key]
        if kind == "target":
            samples = task.load_samples(0, 0, sample_indices=[sample_index])
            arr = task.load_target(samples[0])
        else:
            arr = task.load_generated(Path(path))
        proj = _radon_projection(arr, num_views=num_views)
        projection_cache[key] = proj
        return proj

    rows: list[dict[str, Any]] = []
    for row in sample_rows:
        try:
            sample_index = int(row["index"])
        except Exception:
            continue
        condition_path = str(row.get("condition_image") or "")
        candidate_path = str(row.get("candidate_image") or "")
        if not Path(condition_path).is_file() or not Path(candidate_path).is_file():
            continue
        target_proj = projection("target", str(sample_index), sample_index)
        condition_proj = projection("image", condition_path, sample_index)
        candidate_proj = projection("image", candidate_path, sample_index)
        condition_projection_rmse = _rmse(condition_proj, target_proj)
        candidate_projection_rmse = _rmse(candidate_proj, target_proj)
        drift_projection_rmse = _rmse(candidate_proj, condition_proj)
        rows.append(
            {
                "condition_source": row.get("condition_source", ""),
                "prompt_family_id": row.get("prompt_family_id", ""),
                "index": sample_index,
                "sample_id": row.get("sample_id", ""),
                "condition_projection_rmse": condition_projection_rmse,
                "candidate_projection_rmse": candidate_projection_rmse,
                "delta_projection_rmse": candidate_projection_rmse - condition_projection_rmse,
                "drift_projection_rmse": drift_projection_rmse,
                "condition_image_rmse": float(row.get("condition_rmse", "nan")),
                "candidate_image_rmse": float(row.get("candidate_rmse", "nan")),
                "delta_image_rmse": float(row.get("candidate_rmse", "nan")) - float(row.get("condition_rmse", "nan")),
                "image_drift_rmse": float(row.get("drift_rmse", "nan")),
            }
        )

    cell_rows: list[dict[str, Any]] = []
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((str(row["condition_source"]), str(row["prompt_family_id"])), []).append(row)
    for (condition_source, prompt_family_id), group in sorted(groups.items()):
        delta_proj = [float(row["delta_projection_rmse"]) for row in group]
        delta_img = [float(row["delta_image_rmse"]) for row in group]
        drift_proj = [float(row["drift_projection_rmse"]) for row in group]
        drift_img = [float(row["image_drift_rmse"]) for row in group]
        cell_rows.append(
            {
                "condition_source": condition_source,
                "prompt_family_id": prompt_family_id,
                "count": len(group),
                "mean_condition_projection_rmse": _mean([float(row["condition_projection_rmse"]) for row in group]),
                "mean_candidate_projection_rmse": _mean([float(row["candidate_projection_rmse"]) for row in group]),
                "mean_delta_projection_rmse": _mean(delta_proj),
                "median_delta_projection_rmse": _median(delta_proj),
                "projection_improved_count": sum(1 for value in delta_proj if value < 0),
                "projection_worsened_count": sum(1 for value in delta_proj if value > 0),
                "mean_drift_projection_rmse": _mean(drift_proj),
                "mean_delta_image_rmse": _mean(delta_img),
                "projection_image_delta_pearson": _pearson(delta_proj, delta_img),
                "projection_image_drift_pearson": _pearson(drift_proj, drift_img),
            }
        )
    return rows, cell_rows


def _write_md(path: Path, *, report: dict[str, Any]) -> None:
    lines = [
        "# CT Projection-Consistency Proxy Audit",
        "",
        "This audit applies the same 18-view Radon transform to target, condition and candidate images in the locked CT evidence pack.",
        "It is a posthoc image-space projection proxy, not the official CT scanner measurement model.",
        "",
        "| Condition | Prompt | N | Mean condition proj RMSE | Mean candidate proj RMSE | Mean delta | Projection improved | Mean proj drift |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["cell_rows"]:
        lines.append(
            "| {condition} | `{prompt}` | {count} | {cond:.4f} | {cand:.4f} | {delta:.4f} | {improved}/{count} | {drift:.4f} |".format(
                condition=row["condition_source"],
                prompt=row["prompt_family_id"],
                count=row["count"],
                cond=float(row["mean_condition_projection_rmse"]),
                cand=float(row["mean_candidate_projection_rmse"]),
                delta=float(row["mean_delta_projection_rmse"]),
                improved=row["projection_improved_count"],
                drift=float(row["mean_drift_projection_rmse"]),
            )
        )
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            "Use this audit as construct-validation evidence for measurement-like consistency. It should be described as a Radon projection proxy unless raw scanner sinograms are available.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_projection_consistency_audit(evidence_pack: str | Path, dataset_root: str | Path, *, num_views: int = 18) -> dict[str, Any]:
    pack = Path(evidence_pack).expanduser().resolve()
    dataset = Path(dataset_root).expanduser().resolve()
    rows, cell_rows = _projection_rows(pack, dataset, num_views=num_views)
    report = {
        "schema": "runtime_v4.ct_projection_consistency_proxy_audit.v1",
        "created_at_utc": utc_now(),
        "evidence_pack": str(pack),
        "dataset_root": str(dataset),
        "num_views": int(num_views),
        "sample_count": len(rows),
        "cell_count": len(cell_rows),
        "cell_rows": cell_rows,
        "rows": rows,
        "boundary": "Posthoc Radon projection proxy in windowed image space, not raw scanner sinogram consistency.",
    }
    return report


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = build_projection_consistency_audit(args.evidence_pack, args.dataset_root, num_views=int(args.num_views))
    write_json(args.output_json, report)
    write_csv(args.output_csv, report["cell_rows"])
    _write_md(Path(args.output_md).expanduser().resolve(), report=report)
    print(json.dumps({"sample_count": report["sample_count"], "cell_count": report["cell_count"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
