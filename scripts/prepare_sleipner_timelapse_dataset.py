from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from runtime_v4.core.io import utc_now, write_json


YEAR_PAIRS = (("1999", "2001"), ("2004", "2006"), ("2008", "2010"))
AXES = ("inline", "crossline", "depth")
DEFAULT_CLIP_PERCENTILE = 99.5
LOCKED20_INDICES = (0, 2, 4, 6, 8, 10, 12, 13, 15, 17, 19, 21, 23, 25, 26, 28, 30, 32, 34, 36)


def _relative(path: Path, root: Path) -> str:
    return str(path.resolve().relative_to(root.resolve()))


def _load_volume(source_root: Path, year: str) -> np.ndarray:
    path = source_root / f"sleipner_{year}.npy"
    if not path.is_file():
        raise FileNotFoundError(f"missing_sleipner_volume:{path}")
    return np.load(path, mmap_mode="r")


def _view_array(volume: np.ndarray, *, axis: str, index: int) -> np.ndarray:
    token = str(axis)
    idx = int(index)
    if token == "inline":
        return np.asarray(volume[idx, :, :], dtype=np.float32).T
    if token == "crossline":
        return np.asarray(volume[:, idx, :], dtype=np.float32).T
    if token == "depth":
        return np.asarray(volume[:, :, idx], dtype=np.float32).T
    raise ValueError(f"unsupported_sleipner_axis:{axis}")


def _resize_float_image(array: np.ndarray, *, size: int, resample: Image.Resampling) -> np.ndarray:
    image = Image.fromarray(np.asarray(array, dtype=np.float32))
    return np.asarray(image.resize((size, size), resample), dtype=np.float32)


def _clip_abs(array: np.ndarray, *, percentile: float, clip_abs: float | None = None) -> float:
    if clip_abs is None or clip_abs <= 0:
        finite = np.asarray(array, dtype=np.float32)
        finite = finite[np.isfinite(finite)]
        value = float(np.percentile(np.abs(finite), float(percentile))) if finite.size else 1.0
    else:
        value = float(clip_abs)
    return value if np.isfinite(value) and value > 0 else 1.0


def _seismic_gray(array: np.ndarray, *, size: int, clip_percentile: float, clip_abs: float | None = None) -> Image.Image:
    resized = _resize_float_image(array, size=size, resample=Image.Resampling.BICUBIC)
    scale = _clip_abs(resized, percentile=clip_percentile, clip_abs=clip_abs)
    norm = np.clip(resized / scale, -1.0, 1.0)
    gray = ((norm + 1.0) * 127.5).round().astype(np.uint8)
    return Image.fromarray(gray)


def _seismic_diverging(array: np.ndarray, *, size: int, clip_percentile: float, clip_abs: float | None = None) -> Image.Image:
    resized = _resize_float_image(array, size=size, resample=Image.Resampling.BICUBIC)
    scale = _clip_abs(resized, percentile=clip_percentile, clip_abs=clip_abs)
    norm = np.clip(resized / scale, -1.0, 1.0)
    positive = np.clip(norm, 0.0, 1.0)
    negative = np.clip(-norm, 0.0, 1.0)
    red = (255.0 * (1.0 - negative)).round()
    green = (255.0 * (1.0 - np.maximum(positive, negative))).round()
    blue = (255.0 * (1.0 - positive)).round()
    rgb = np.stack([red, green, blue], axis=-1).clip(0, 255).astype(np.uint8)
    return Image.fromarray(rgb)


def _axis_length(shape: tuple[int, ...], axis: str) -> int:
    if axis == "inline":
        return int(shape[0])
    if axis == "crossline":
        return int(shape[1])
    if axis == "depth":
        return int(shape[2])
    raise ValueError(f"unsupported_sleipner_axis:{axis}")


def _default_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    fractions_by_axis = {
        "inline": (0.25, 0.50, 0.75),
        "crossline": (0.25, 0.50, 0.75),
        "depth": (0.36, 0.40, 0.44, 0.50, 0.56, 0.64, 0.72),
    }
    for current_year, future_year in YEAR_PAIRS:
        for axis in AXES:
            for fraction in fractions_by_axis[axis]:
                records.append(
                    {
                        "current_year": current_year,
                        "future_year": future_year,
                        "axis": axis,
                        "fraction": float(fraction),
                    }
                )
    return records


def _sample_id(index: int, current_year: str, future_year: str, axis: str, slice_index: int) -> str:
    return f"sleipner_{index:03d}_{current_year}_to_{future_year}_{axis}_{slice_index:03d}"


def _build_qa_panel(rows: list[dict[str, Any]], *, output_root: Path, max_rows: int = 9) -> Path:
    selected = [rows[index] for index in LOCKED20_INDICES[:max_rows] if index < len(rows)]
    thumbs: list[Image.Image] = []
    for row in selected:
        condition = Image.open(output_root / str(row["condition_seismic_gray_1024"])).convert("RGB").resize((256, 256))
        target = Image.open(output_root / str(row["target_seismic_gray_1024"])).convert("RGB").resize((256, 256))
        delta = Image.open(output_root / str(row["target_timelapse_delta_diverging_1024"])).convert("RGB").resize((256, 256))
        strip = Image.new("RGB", (256 * 3, 292), "white")
        strip.paste(condition, (0, 28))
        strip.paste(target, (256, 28))
        strip.paste(delta, (512, 28))
        draw = ImageDraw.Draw(strip)
        label = f"{row['current_year']}->{row['future_year']} {row['axis']} {row['slice_index']}"
        draw.text((6, 7), label, fill="black")
        draw.text((6, 267), "condition", fill="black")
        draw.text((262, 267), "reference", fill="black")
        draw.text((518, 267), "delta", fill="black")
        thumbs.append(strip)
    if not thumbs:
        raise ValueError("sleipner_qa_panel_requires_rows")
    panel = Image.new("RGB", (256 * 3, len(thumbs) * 292), "white")
    for idx, thumb in enumerate(thumbs):
        panel.paste(thumb, (0, idx * 292))
    path = output_root / "sleipner_timelapse_gray_delta_qa_panel.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    panel.save(path)
    return path


def prepare_dataset(
    *,
    source_root: Path,
    output_root: Path,
    image_size: int,
    clip_percentile: float,
    clip_abs: float | None,
    force: bool,
) -> dict[str, Any]:
    source_root = source_root.expanduser().resolve()
    output_root = output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    volume_cache: dict[str, np.ndarray] = {}
    shapes: dict[str, list[int]] = {}
    for year in sorted({year for pair in YEAR_PAIRS for year in pair}):
        volume = _load_volume(source_root, year)
        volume_cache[year] = volume
        shapes[year] = [int(item) for item in volume.shape]

    condition_dir = output_root / "conditions" / "seismic_gray_1024"
    target_dir = output_root / "targets" / "seismic_gray_1024"
    delta_dir = output_root / "targets" / "timelapse_delta_diverging_1024"
    rows: list[dict[str, Any]] = []

    for index, record in enumerate(_default_records()):
        current_year = str(record["current_year"])
        future_year = str(record["future_year"])
        axis = str(record["axis"])
        current = volume_cache[current_year]
        future = volume_cache[future_year]
        if tuple(current.shape) != tuple(future.shape):
            raise ValueError(f"sleipner_locked_pair_shape_mismatch:{current_year}->{future_year}:{current.shape}:{future.shape}")
        length = _axis_length(tuple(current.shape), axis)
        slice_index = int(round(float(record["fraction"]) * (length - 1)))
        sample_id = _sample_id(index, current_year, future_year, axis, slice_index)
        condition_path = condition_dir / f"{sample_id}_condition_seismic_gray_1024.png"
        target_path = target_dir / f"{sample_id}_target_seismic_gray_1024.png"
        delta_path = delta_dir / f"{sample_id}_delta_diverging_1024.png"

        current_view = _view_array(current, axis=axis, index=slice_index)
        future_view = _view_array(future, axis=axis, index=slice_index)
        delta_view = future_view - current_view
        gray_scale = clip_abs if clip_abs and clip_abs > 0 else max(
            _clip_abs(current_view, percentile=clip_percentile),
            _clip_abs(future_view, percentile=clip_percentile),
        )
        delta_scale = _clip_abs(delta_view, percentile=clip_percentile)
        if force or not condition_path.is_file():
            condition_path.parent.mkdir(parents=True, exist_ok=True)
            _seismic_gray(current_view, size=image_size, clip_percentile=clip_percentile, clip_abs=gray_scale).save(condition_path)
        if force or not target_path.is_file():
            target_path.parent.mkdir(parents=True, exist_ok=True)
            _seismic_gray(future_view, size=image_size, clip_percentile=clip_percentile, clip_abs=gray_scale).save(target_path)
        if force or not delta_path.is_file():
            delta_path.parent.mkdir(parents=True, exist_ok=True)
            _seismic_diverging(delta_view, size=image_size, clip_percentile=clip_percentile, clip_abs=delta_scale).save(delta_path)

        rows.append(
            {
                "index": index,
                "sample_id": sample_id,
                "current_year": current_year,
                "future_year": future_year,
                "year_pair": f"{current_year}->{future_year}",
                "axis": axis,
                "slice_index": int(slice_index),
                "slice_fraction": float(record["fraction"]),
                "source_current_npy": str((source_root / f"sleipner_{current_year}.npy").resolve()),
                "source_future_npy": str((source_root / f"sleipner_{future_year}.npy").resolve()),
                "volume_shape": [int(item) for item in current.shape],
                "native_view_shape": [int(item) for item in current_view.shape],
                "rendered_condition_shape": [image_size, image_size],
                "rendered_target_shape": [image_size, image_size],
                "condition_seismic_gray_1024": _relative(condition_path, output_root),
                "target_seismic_gray_1024": _relative(target_path, output_root),
                "target_timelapse_delta_diverging_1024": _relative(delta_path, output_root),
                "condition_modality": "seismic_amplitude_section",
                "target_modality": "future_seismic_amplitude_section",
                "auxiliary_delta_modality": "future_minus_current_seismic_amplitude_section",
                "reference_policy": "real_monitor_survey_reference_imperfect_not_oracle_physics_ground_truth",
                "render": {
                    "condition_colormap": "gray_variable_density_signed_seismic_amplitude",
                    "target_colormap": "gray_variable_density_signed_seismic_amplitude",
                    "delta_colormap": "symmetric_zero_centered_red_white_blue_diverging_amplitude_change",
                    "amplitude_mapping_gray": "negative_dark_zero_mid_gray_positive_bright",
                    "clip_percentile_abs": float(clip_percentile),
                    "condition_target_shared_clip_abs": float(gray_scale),
                    "delta_clip_abs": float(delta_scale),
                    "resize": "bicubic_to_square_1024",
                    "orientation": "inline/crossline views transpose depth to vertical; depth view transpose crossline to vertical",
                },
            }
        )

    manifest_path = output_root / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    qa_panel = _build_qa_panel(rows, output_root=output_root)
    locked20_indices = [int(index) for index in LOCKED20_INDICES if int(index) < len(rows)]
    write_json(
        output_root / "metadata.json",
        {
            "schema": "runtime_v4.sleipner_timelapse_prepared.v1",
            "created_at_utc": utc_now(),
            "source_root": str(source_root),
            "output_root": str(output_root),
            "sample_count": len(rows),
            "source_shapes": shapes,
            "year_pairs": [f"{a}->{b}" for a, b in YEAR_PAIRS],
            "condition_source": "seismic_gray_1024",
            "target_source": "future_seismic_gray_1024",
            "auxiliary_delta_source": "timelapse_delta_diverging_1024",
            "reference_policy": "real monitor survey; reliable field observation but not perfect simulated oracle",
            "image_size": int(image_size),
            "clip_percentile_abs": float(clip_percentile),
            "locked20_indices": locked20_indices,
            "manifest": str(manifest_path),
            "qa_panel": str(qa_panel),
        },
    )
    write_json(
        output_root / "sleipner_timelapse_locked20_indices.json",
        {
            "schema": "runtime_v4.locked_indices.v1",
            "task": "sleipner_timelapse_forecast",
            "name": "sleipner_timelapse_locked20",
            "sample_indices": locked20_indices,
        },
    )
    return {
        "schema": "runtime_v4.sleipner_timelapse_prepare_result.v1",
        "output_root": str(output_root),
        "sample_count": len(rows),
        "manifest": str(manifest_path),
        "qa_panel": str(qa_panel),
        "locked20_indices": locked20_indices,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare Sleipner time-lapse seismic section data for runtime_v4 diagnostics.")
    parser.add_argument("--source-root", default="/Users/gary/Desktop/AGM/dataset/ccs_sleipner")
    parser.add_argument("--output-root", default="/Users/gary/Desktop/AGM/dataset/ccs_sleipner/runtime_v4_prepared")
    parser.add_argument("--image-size", type=int, default=1024)
    parser.add_argument("--clip-percentile", type=float, default=DEFAULT_CLIP_PERCENTILE)
    parser.add_argument("--clip-abs", type=float, default=0.0)
    parser.add_argument("--force", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = prepare_dataset(
        source_root=Path(args.source_root),
        output_root=Path(args.output_root),
        image_size=int(args.image_size),
        clip_percentile=float(args.clip_percentile),
        clip_abs=float(args.clip_abs),
        force=bool(args.force),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
