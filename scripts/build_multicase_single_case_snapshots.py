from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
DIAGNOSTIC_ROOT = Path("/Users/gary/Desktop/AGM/runtime_v4_sessions/diagnostic")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _load_image(path: Path, *, mode: str | None = None, size: tuple[int, int] | None = None) -> np.ndarray:
    image = Image.open(path)
    if mode is not None:
        image = image.convert(mode)
    elif image.mode not in {"L", "RGB"}:
        image = image.convert("RGB")
    if size is not None and image.size != size:
        resample = Image.Resampling.BICUBIC if image.mode == "RGB" else Image.Resampling.NEAREST
        image = image.resize(size, resample)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    return arr


def _slug(text: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in text)
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_")


def _safe_float(value: Any) -> float:
    try:
        return float(value)
    except Exception:
        return float("nan")


def _median_row(rows: list[dict[str, str]], metric_key: str) -> dict[str, str]:
    values = [_safe_float(row.get(metric_key)) for row in rows]
    finite = [value for value in values if np.isfinite(value)]
    if not finite:
        return rows[0]
    median = float(statistics.median(finite))
    return min(rows, key=lambda row: abs(_safe_float(row.get(metric_key)) - median))


def _glob_single(directory: Path, pattern: str) -> Path:
    matches = sorted(directory.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"missing_match:{directory}:{pattern}")
    return matches[0]


def _render_snapshot_panel(item: dict[str, Any], output_path: Path) -> Path:
    tile = 192
    label_h = 50
    columns = ["target", "condition", "candidate", "err_condition", "err_candidate", "drift"]
    panel = Image.new("RGB", (tile * len(columns), tile + label_h), "white")
    draw = ImageDraw.Draw(panel)

    target = np.asarray(item["target"], dtype=np.float32)
    condition = np.asarray(item["condition"], dtype=np.float32)
    candidate = np.asarray(item["candidate"], dtype=np.float32)
    cross_modal_condition = bool(item.get("cross_modal_condition", False))

    def match_shape(arr: np.ndarray, ref: np.ndarray) -> np.ndarray:
        if arr.shape == ref.shape:
            return arr
        mode = "RGB" if arr.ndim == 3 else "L"
        img = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode=mode)
        if ref.ndim == 3:
            img = img.convert("RGB")
        else:
            img = img.convert("L")
        img = img.resize((ref.shape[1], ref.shape[0]), Image.Resampling.BICUBIC if mode == "RGB" else Image.Resampling.NEAREST)
        out = np.asarray(img, dtype=np.float32) / 255.0
        if ref.ndim == 2 and out.ndim == 3:
            out = out[..., 0]
        return out

    candidate = match_shape(candidate, target)
    if not cross_modal_condition:
        condition = match_shape(condition, target)

    def display(arr: np.ndarray) -> Image.Image:
        data = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        if data.ndim == 2:
            return Image.fromarray(data, mode="L").resize((tile, tile), Image.Resampling.NEAREST).convert("RGB")
        return Image.fromarray(data).resize((tile, tile), Image.Resampling.NEAREST).convert("RGB")

    def error(arr: np.ndarray, ref: np.ndarray, scale: float) -> Image.Image:
        err = np.clip(np.abs(arr - ref) / max(scale, 1e-6), 0, 1)
        if err.ndim == 3:
            err = np.sqrt(np.mean(np.square(err), axis=-1))
        rgb = np.zeros((err.shape[0], err.shape[1], 3), dtype=np.uint8)
        rgb[..., 0] = (err * 255).astype(np.uint8)
        rgb[..., 1] = np.clip((err - 0.25) * 255 * 1.5, 0, 255).astype(np.uint8)
        return Image.fromarray(rgb).resize((tile, tile), Image.Resampling.NEAREST)

    def na_tile(text: str) -> Image.Image:
        image = Image.new("RGB", (tile, tile), (245, 245, 245))
        tile_draw = ImageDraw.Draw(image)
        tile_draw.multiline_text((14, 80), text, fill=(60, 60, 60))
        return image

    if cross_modal_condition:
        err_scale = max(float(np.percentile(np.abs(candidate - target), 99)), 0.12)
        drift_scale = 0.05
    else:
        err_scale = max(float(np.percentile(np.abs(condition - target), 99)), 0.12)
        drift_scale = max(float(np.percentile(np.abs(candidate - condition), 99)), 0.05)

    images = {
        "target": display(target),
        "condition": display(condition),
        "candidate": display(candidate),
        "err_condition": na_tile("cross-modal\nN/A") if cross_modal_condition else error(condition, target, err_scale),
        "err_candidate": error(candidate, target, err_scale),
        "drift": na_tile("cross-modal\nN/A") if cross_modal_condition else error(candidate, condition, drift_scale),
    }
    labels = {
        "target": str(item["target_label"]),
        "condition": str(item["condition_label"]),
        "candidate": str(item["candidate_label"]),
        "err_condition": str(item["err_condition_label"]),
        "err_candidate": str(item["err_candidate_label"]),
        "drift": str(item["drift_label"]),
    }
    for col_i, name in enumerate(columns):
        x0 = col_i * tile
        panel.paste(images[name], (x0, label_h))
        draw.text((x0 + 4, 5), labels[name], fill=(0, 0, 0))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    panel.save(output_path)
    return output_path


def _write_readme(output_dir: Path, rows: list[dict[str, Any]], title: str, note: str) -> None:
    lines = [
        f"# {title}",
        "",
        note,
        "",
        "## Snapshots",
        "",
        "| Order | Prompt | Metric | Index | Sample | Snapshot |",
        "|---|---|---:|---:|---|---|",
    ]
    for row in rows:
        lines.append(
            "| {order} | `{prompt}` | {metric:.4f} | {index} | `{sample}` | `{snapshot}` |".format(
                order=int(row["order"]),
                prompt=str(row["prompt_family_id"]),
                metric=float(row["selection_metric"]),
                index=int(row["index"]),
                sample=str(row["sample_id"]),
                snapshot=str(row["snapshot_path"]),
            )
        )
    (output_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else ["order"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _select_rows(
    rows: list[dict[str, str]],
    *,
    prompt_order: list[str],
    prompt_key: str,
    metric_key: str,
) -> list[dict[str, str]]:
    groups: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault(str(row[prompt_key]), []).append(row)

    selected: list[dict[str, str]] = []
    ordered_prompts = [prompt for prompt in prompt_order if prompt in groups]
    remaining = [prompt for prompt in sorted(groups) if prompt not in ordered_prompts]
    for prompt in ordered_prompts + remaining:
        group = groups[prompt]
        choice = _median_row(group, metric_key)
        choice = dict(choice)
        choice["selection_metric"] = choice.get(metric_key, "")
        choice["selection_label"] = f"median_{metric_key}"
        selected.append(choice)
    return selected


def _rd_snapshot_spec() -> dict[str, Any]:
    evidence_pack = ROOT / "evidence_packs" / "reaction_diffusion_locked20_v1"
    return {
        "name": "RD",
        "title": "Reaction-Diffusion Single-Sample Snapshots",
        "note": "One representative sample per prompt family, rendered as a six-column strip for figure planning.",
        "rows_path": evidence_pack / "reaction_diffusion_locked20_field_audit_rows.csv",
        "output_dir": evidence_pack / "single_case_snapshots",
        "prompt_key": "prompt_family_id",
        "prompt_order": [
            "rd_identity_copy_v1",
            "rd_conservative_forecast_v1",
            "rd_open_forecast_v1",
        ],
        "metric_key": "candidate_field_rmse",
        "cross_modal_condition": False,
        "load_item": _load_rd_item,
    }


def _openfwi_snapshot_spec() -> dict[str, Any]:
    evidence_pack = ROOT / "evidence_packs" / "multicase_partset_radar_v1"
    return {
        "name": "OpenFWI",
        "title": "OpenFWI Single-Sample Snapshots",
        "note": "Condition is cross-modal, so the residual and drift tiles are intentionally marked N/A.",
        "rows_path": evidence_pack / "openfwi_velocity_audit_rows.csv",
        "output_dir": ROOT / "evidence_packs" / "openfwi_cpu_forward_consistency_proxy_v1" / "single_case_snapshots",
        "prompt_key": "prompt_family_id",
        "prompt_order": [
            "fwi_conservative_inversion_v1",
            "fwi_open_inversion_v1",
        ],
        "metric_key": "velocity_rmse_mps",
        "cross_modal_condition": True,
        "load_item": _load_openfwi_item,
    }


def _sleipner_snapshot_spec() -> dict[str, Any]:
    evidence_pack = ROOT / "evidence_packs" / "multicase_partset_radar_v1"
    return {
        "name": "Sleipner",
        "title": "Sleipner Single-Sample Snapshots",
        "note": "One representative sample per prompt family, using the later survey as target and the earlier survey as condition.",
        "rows_path": evidence_pack / "sleipner_timelapse_audit_rows.csv",
        "output_dir": evidence_pack / "sleipner_single_case_snapshots",
        "prompt_key": "prompt_family_id",
        "prompt_order": [
            "sleipner_identity_copy_v1",
            "sleipner_conservative_timelapse_v1",
            "sleipner_open_timelapse_v1",
        ],
        "metric_key": "candidate_to_target_rmse",
        "cross_modal_condition": False,
        "load_item": _load_sleipner_item,
    }


def _load_rd_item(row: dict[str, str], *, cross_modal_condition: bool) -> dict[str, Any]:
    dataset_root = Path("/Users/gary/Desktop/AGM/dataset/pdebench_2d_diff_react_forecasting_60")
    sample_dir = dataset_root / "samples" / str(row["sample_id"])
    run_dir = DIAGNOSTIC_ROOT / str(row["run_id"])
    index = int(row["index"])
    sample_key = f"{index:03d}_{row['sample_id']}"
    candidate = run_dir / "samples" / sample_key / "candidate.png"
    if not candidate.is_file():
        raise FileNotFoundError(f"missing_candidate:{candidate}")
    return {
        "target": _load_image(sample_dir / "target_state_rgb.png", mode="RGB"),
        "condition": _load_image(sample_dir / "condition_state_rgb.png", mode="RGB"),
        "candidate": _load_image(candidate, mode="RGB", size=(128, 128)),
        "target_label": f"target RMSE {float(row['candidate_field_rmse']):.2f}",
        "condition_label": f"condition RMSE {float(row['condition_field_rmse']):.2f}",
        "candidate_label": f"candidate RMSE {float(row['candidate_field_rmse']):.2f}",
        "err_condition_label": "err condition",
        "err_candidate_label": "err candidate",
        "drift_label": f"drift RMSE {float(row['candidate_condition_field_rmse']):.2f}",
        "cross_modal_condition": cross_modal_condition,
    }


def _load_openfwi_item(row: dict[str, str], *, cross_modal_condition: bool) -> dict[str, Any]:
    dataset_root = Path("/Users/gary/Desktop/AGM/dataset/openfwi_velocity_100/runtime_v4_prepared")
    sample_id = str(row["sample_id"])
    index = int(row["index"])
    condition = _glob_single(dataset_root / "conditions" / "seismic_gather_gray_1024", f"*{sample_id}*seismic_gather_gray_1024.png")
    target = _glob_single(dataset_root / "targets" / "velocity_rainbow_1024", f"*{sample_id}*velocity_rainbow_1024.png")
    candidate = Path(str(row["candidate_image"]))
    if not candidate.is_file():
        raise FileNotFoundError(f"missing_candidate:{candidate}")
    return {
        "target": _load_image(target, mode="RGB"),
        "condition": _load_image(condition, mode="L"),
        "candidate": _load_image(candidate, mode="RGB", size=(1024, 1024)),
        "target_label": "velocity target",
        "condition_label": "seismic gather",
        "candidate_label": f"candidate RMSE {float(row['velocity_rmse_mps']):.0f} m/s",
        "err_condition_label": "cross-modal N/A",
        "err_candidate_label": f"velocity residual {float(row['velocity_rmse_mps']):.0f} m/s",
        "drift_label": "cross-modal N/A",
        "cross_modal_condition": cross_modal_condition,
    }


def _load_sleipner_item(row: dict[str, str], *, cross_modal_condition: bool) -> dict[str, Any]:
    dataset_root = Path("/Users/gary/Desktop/AGM/dataset/ccs_sleipner/runtime_v4_prepared")
    sample_id = str(row["sample_id"])
    condition = _glob_single(dataset_root / "conditions" / "seismic_gray_1024", f"*{sample_id}*condition_seismic_gray_1024.png")
    target = _glob_single(dataset_root / "targets" / "seismic_gray_1024", f"*{sample_id}*target_seismic_gray_1024.png")
    candidate = Path(str(row["candidate_image"]))
    if not candidate.is_file():
        raise FileNotFoundError(f"missing_candidate:{candidate}")
    return {
        "target": _load_image(target, mode="L"),
        "condition": _load_image(condition, mode="L"),
        "candidate": _load_image(candidate, mode="L", size=(1024, 1024)),
        "target_label": f"target RMSE {float(row['candidate_to_target_rmse']):.3f}",
        "condition_label": f"condition RMSE {float(row['condition_to_target_rmse']):.3f}",
        "candidate_label": f"candidate RMSE {float(row['candidate_to_target_rmse']):.3f}",
        "err_condition_label": "err condition",
        "err_candidate_label": "err candidate",
        "drift_label": f"drift RMSE {float(row['candidate_to_condition_rmse']):.3f}",
        "cross_modal_condition": cross_modal_condition,
    }


def _run_spec(spec: dict[str, Any]) -> dict[str, Any]:
    rows = _read_csv(Path(spec["rows_path"]))
    selected = _select_rows(rows, prompt_order=list(spec["prompt_order"]), prompt_key=str(spec["prompt_key"]), metric_key=str(spec["metric_key"]))
    output_dir = Path(spec["output_dir"])
    snapshot_dir = output_dir / "single_snapshots"
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    rendered_rows: list[dict[str, Any]] = []
    for order, row in enumerate(selected, start=1):
        item = spec["load_item"](row, cross_modal_condition=bool(spec["cross_modal_condition"]))
        snapshot_name = (
            f"{order:02d}_"
            f"{_slug(str(row['prompt_family_id']))}_"
            f"{_slug(str(row['sample_id']))}_"
            f"{int(row['index']):03d}.png"
        )
        snapshot_path = snapshot_dir / snapshot_name
        _render_snapshot_panel(item, snapshot_path)
        rendered_rows.append(
            {
                "order": order,
                "prompt_family_id": row["prompt_family_id"],
                "selection_label": row["selection_label"],
                "selection_metric": row["selection_metric"],
                "metric_key": spec["metric_key"],
                "index": int(row["index"]),
                "sample_id": row["sample_id"],
                "run_id": row.get("run_id", ""),
                "snapshot_path": str(snapshot_path),
            }
        )

    _write_csv(output_dir / "single_snapshots.csv", rendered_rows)
    (output_dir / "single_snapshots.json").write_text(json.dumps(rendered_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_readme(output_dir, rendered_rows, str(spec["title"]), str(spec["note"]))
    return {"case": spec["name"], "output_dir": str(output_dir), "count": len(rendered_rows)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build single-sample snapshot strips for RD/OpenFWI/Sleipner.")
    parser.add_argument(
        "--case",
        default="all",
        choices=["all", "rd", "openfwi", "sleipner"],
        help="Which case snapshot pack to build.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    case_specs = {
        "rd": _rd_snapshot_spec(),
        "openfwi": _openfwi_snapshot_spec(),
        "sleipner": _sleipner_snapshot_spec(),
    }
    cases = [args.case] if args.case != "all" else ["rd", "openfwi", "sleipner"]
    results = [_run_spec(case_specs[case]) for case in cases]
    print(json.dumps({"results": results}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
