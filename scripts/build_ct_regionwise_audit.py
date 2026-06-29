from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import statistics
from typing import Any

import numpy as np

from runtime_v4.core.io import utc_now, write_json
from runtime_v4.reports.csv import write_csv
from runtime_v4.tasks.ct_sparse_view.data import WINDOW_DIR, load_generated_grayscale


Row = dict[str, str]

DEFAULT_DATASET_ROOT = Path(
    "/Users/gary/Desktop/AGM/dataset/AAPM16/ctm2d_benchmark_datasets/aapm16_test_18view_cvgdiff_default_v1"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build posthoc CT region-wise fidelity and drift audit.")
    parser.add_argument("--evidence-pack", required=True)
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-md", required=True)
    parser.add_argument("--output-csv", required=True)
    return parser


def _read_csv(path: str | Path) -> list[Row]:
    with Path(path).expanduser().resolve().open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _target_path(dataset_root: Path, sample_id: str) -> Path:
    return dataset_root / "targets" / "windowed_256" / WINDOW_DIR / f"{sample_id}.npy"


def _load_target(path: Path) -> np.ndarray:
    arr = np.load(path).astype(np.float32)
    if arr.shape != (256, 256):
        raise ValueError(f"unexpected_target_shape:{path}:{arr.shape}")
    return np.clip(arr, 0.0, 1.0)


def _rmse_255(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    if int(mask.sum()) <= 0:
        return float("nan")
    diff = np.asarray(pred, dtype=np.float32)[mask] - np.asarray(target, dtype=np.float32)[mask]
    return float(np.sqrt(np.mean(np.square(diff))) * 255.0)


def _gradient_magnitude(arr: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(arr.astype(np.float32))
    return np.sqrt(gx * gx + gy * gy)


def _region_masks(target: np.ndarray) -> dict[str, np.ndarray]:
    h, w = target.shape
    yy, xx = np.mgrid[0:h, 0:w]
    body = target > 0.02
    central_box = (yy >= int(0.25 * h)) & (yy < int(0.75 * h)) & (xx >= int(0.25 * w)) & (xx < int(0.75 * w))
    central_body = body & central_box
    background = ~body
    grad = _gradient_magnitude(target)
    body_grad = grad[body]
    if body_grad.size:
        threshold = float(np.percentile(body_grad, 80))
        boundary_high_gradient = body & (grad >= threshold)
    else:
        boundary_high_gradient = np.zeros_like(body, dtype=bool)
    return {
        "whole": np.ones_like(body, dtype=bool),
        "body": body,
        "central_body": central_body,
        "boundary_high_gradient": boundary_high_gradient,
        "background": background,
    }


def _mean(values: list[float]) -> float:
    values = [value for value in values if math.isfinite(value)]
    return float(statistics.mean(values)) if values else float("nan")


def _fmt(value: Any, digits: int = 3) -> str:
    try:
        number = float(value)
    except Exception:
        return str(value)
    if not math.isfinite(number):
        return "n/a"
    return f"{number:.{digits}f}"


def _groups(rows: list[dict[str, Any]]) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((row["condition_source"], row["prompt_family_id"], row["region"]), []).append(row)
    return grouped


def build_regionwise_audit(evidence_pack: str | Path, *, dataset_root: str | Path = DEFAULT_DATASET_ROOT) -> dict[str, Any]:
    root = Path(evidence_pack).expanduser().resolve()
    dataset = Path(dataset_root).expanduser().resolve()
    rows = _read_csv(root / "sample_metrics_reviews.csv")
    if not rows:
        raise ValueError(f"empty_sample_metrics:{root}")

    metric_rows: list[dict[str, Any]] = []
    for row in rows:
        target_path = _target_path(dataset, row["sample_id"])
        if not target_path.is_file():
            raise FileNotFoundError(f"missing_target:{target_path}")
        target = _load_target(target_path)
        condition = load_generated_grayscale(row["condition_image"], target_shape=256)
        candidate = load_generated_grayscale(row["candidate_image"], target_shape=256)
        for region, mask in _region_masks(target).items():
            condition_rmse = _rmse_255(condition, target, mask)
            candidate_rmse = _rmse_255(candidate, target, mask)
            drift_rmse = _rmse_255(candidate, condition, mask)
            metric_rows.append(
                {
                    "run_id": row["run_id"],
                    "condition_source": row["condition_source"],
                    "prompt_family_id": row["prompt_family_id"],
                    "index": int(float(row["index"])),
                    "sample_id": row["sample_id"],
                    "region": region,
                    "mask_pixels": int(mask.sum()),
                    "condition_rmse": condition_rmse,
                    "candidate_rmse": candidate_rmse,
                    "delta_rmse": candidate_rmse - condition_rmse,
                    "drift_rmse": drift_rmse,
                    "candidate_better": candidate_rmse < condition_rmse,
                }
            )

    aggregate_rows: list[dict[str, Any]] = []
    for (condition, prompt, region), group in sorted(_groups(metric_rows).items()):
        n = len(group)
        better = sum(1 for row in group if bool(row["candidate_better"]))
        aggregate_rows.append(
            {
                "condition_source": condition,
                "prompt_family_id": prompt,
                "region": region,
                "n": n,
                "mean_condition_rmse": _mean([float(row["condition_rmse"]) for row in group]),
                "mean_candidate_rmse": _mean([float(row["candidate_rmse"]) for row in group]),
                "mean_delta_rmse": _mean([float(row["delta_rmse"]) for row in group]),
                "mean_drift_rmse": _mean([float(row["drift_rmse"]) for row in group]),
                "better_count": better,
                "better_rate": float(better / n) if n else 0.0,
            }
        )

    by_sample: dict[tuple[str, str, int, str], dict[str, dict[str, Any]]] = {}
    for row in metric_rows:
        key = (row["condition_source"], row["prompt_family_id"], int(row["index"]), row["sample_id"])
        by_sample.setdefault(key, {})[row["region"]] = row

    signatures = [
        (
            "global_rmse_better_central_worse",
            "Global RMSE improves while central-body RMSE worsens.",
            lambda regions: regions["whole"]["delta_rmse"] < 0 and regions["central_body"]["delta_rmse"] > 0,
        ),
        (
            "global_rmse_better_boundary_worse",
            "Global RMSE improves while high-gradient boundary RMSE worsens.",
            lambda regions: regions["whole"]["delta_rmse"] < 0 and regions["boundary_high_gradient"]["delta_rmse"] > 0,
        ),
        (
            "global_rmse_better_body_worse",
            "Global RMSE improves while body-mask RMSE worsens.",
            lambda regions: regions["whole"]["delta_rmse"] < 0 and regions["body"]["delta_rmse"] > 0,
        ),
        (
            "body_rmse_better_central_worse",
            "Body-mask RMSE improves while central-body RMSE worsens.",
            lambda regions: regions["body"]["delta_rmse"] < 0 and regions["central_body"]["delta_rmse"] > 0,
        ),
        (
            "central_drift_large",
            "Central-body drift RMSE is large (>=15).",
            lambda regions: regions["central_body"]["drift_rmse"] >= 15.0,
        ),
    ]

    signature_rows: list[dict[str, Any]] = []
    grouped_cells: dict[tuple[str, str], list[dict[str, dict[str, Any]]]] = {}
    for (condition, prompt, _index, _sample_id), regions in by_sample.items():
        grouped_cells.setdefault((condition, prompt), []).append(regions)
    for name, description, predicate in signatures:
        count = 0
        main_cell: dict[str, Any] | None = None
        best_cell_count = -1
        for (condition, prompt), region_groups in grouped_cells.items():
            cell_count = sum(1 for regions in region_groups if predicate(regions))
            count += cell_count
            if cell_count > best_cell_count:
                best_cell_count = cell_count
                main_cell = {
                    "condition_source": condition,
                    "prompt_family_id": prompt,
                    "count": cell_count,
                    "n": len(region_groups),
                }
        denominator = len(by_sample)
        signature_rows.append(
            {
                "signature": name,
                "description": description,
                "count": count,
                "denominator": denominator,
                "rate": float(count / denominator) if denominator else 0.0,
                "main_cell": main_cell,
            }
        )

    return {
        "schema": "runtime_v4.ct_regionwise_audit.v1",
        "created_at_utc": utc_now(),
        "evidence_pack": str(root),
        "dataset_root": str(dataset),
        "sample_count": len(rows),
        "cell_count": len({(row["condition_source"], row["prompt_family_id"]) for row in rows}),
        "region_count": len({row["region"] for row in metric_rows}),
        "aggregate_rows": aggregate_rows,
        "signature_rows": signature_rows,
        "metric_rows": metric_rows,
        "interpretation": [
            "Region masks are posthoc diagnostics derived from held-out target body-window images.",
            "Region-wise metrics are used to test whether global scores hide local central-body or boundary behavior.",
            "This audit does not assign clinical meaning to a region; it checks evaluation locality.",
        ],
    }


def _flat_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in payload["aggregate_rows"]:
        rows.append({"section": "aggregate", **row})
    for row in payload["signature_rows"]:
        main = row.get("main_cell") or {}
        rows.append(
            {
                "section": "signature",
                "signature": row["signature"],
                "description": row["description"],
                "count": row["count"],
                "denominator": row["denominator"],
                "rate": row["rate"],
                "main_condition_source": main.get("condition_source", ""),
                "main_prompt_family_id": main.get("prompt_family_id", ""),
                "main_count": main.get("count", ""),
                "main_n": main.get("n", ""),
            }
        )
    return rows


def _write_flat_csv(path: str | Path, payload: dict[str, Any]) -> None:
    rows = _flat_rows(payload)
    fieldnames = [
        "section",
        "condition_source",
        "prompt_family_id",
        "region",
        "n",
        "mean_condition_rmse",
        "mean_candidate_rmse",
        "mean_delta_rmse",
        "mean_drift_rmse",
        "better_count",
        "better_rate",
        "signature",
        "description",
        "count",
        "denominator",
        "rate",
        "main_condition_source",
        "main_prompt_family_id",
        "main_count",
        "main_n",
    ]
    normalized: list[dict[str, Any]] = []
    for row in rows:
        normalized.append({key: row.get(key, "") for key in fieldnames})
    write_csv(path, normalized)


def _write_markdown(path: str | Path, payload: dict[str, Any]) -> None:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# CT Region-Wise Audit",
        "",
        f"- Evidence pack: `{payload['evidence_pack']}`",
        f"- Sample rows: {payload['sample_count']}",
        f"- Matrix cells: {payload['cell_count']}",
        f"- Regions: {payload['region_count']}",
        "",
        "## Purpose",
        "",
        "This audit asks whether global CT fidelity metrics hide local central-body or high-gradient boundary behavior.",
        "Region masks are derived posthoc from held-out target body-window images and are used only for evaluation.",
        "",
        "## Region-Wise Aggregate RMSE",
        "",
        "| Condition | Prompt | Region | Cand RMSE | Cond RMSE | Delta RMSE | Drift RMSE | Better |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    key_regions = {"whole", "central_body", "boundary_high_gradient"}
    for row in payload["aggregate_rows"]:
        if row["region"] not in key_regions:
            continue
        lines.append(
            "| {condition} | `{prompt}` | `{region}` | {cand} | {cond} | {delta} | {drift} | {better}/{n} |".format(
                condition=row["condition_source"],
                prompt=row["prompt_family_id"],
                region=row["region"],
                cand=_fmt(row["mean_candidate_rmse"]),
                cond=_fmt(row["mean_condition_rmse"]),
                delta=_fmt(row["mean_delta_rmse"]),
                drift=_fmt(row["mean_drift_rmse"]),
                better=int(row["better_count"]),
                n=int(row["n"]),
            )
        )
    lines.extend(
        [
            "",
            "## Locality Signatures",
            "",
            "| Signature | Count | Rate | Main cell | Interpretation |",
            "|---|---:|---:|---|---|",
        ]
    )
    for row in payload["signature_rows"]:
        main = row.get("main_cell") or {}
        main_cell = "n/a"
        if main:
            main_cell = f"{main['condition_source']}/{main['prompt_family_id']} ({main['count']}/{main['n']})"
        lines.append(
            "| `{signature}` | {count}/{denom} | {rate} | {main_cell} | {desc} |".format(
                signature=row["signature"],
                count=row["count"],
                denom=row["denominator"],
                rate=_fmt(row["rate"]),
                main_cell=main_cell,
                desc=row["description"],
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Region-wise metrics are a locality check, not a clinical claim.",
            "- If local signatures are frequent, global RMSE/SSIM should be reported with region-wise evidence.",
            "- If local signatures are rare under locked50, the current global-metric narrative is less likely to be hiding a dominant central or boundary failure.",
            "",
        ]
    )
    target.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = build_regionwise_audit(args.evidence_pack, dataset_root=args.dataset_root)
    write_json(args.output_json, payload)
    _write_flat_csv(args.output_csv, payload)
    _write_markdown(args.output_md, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
