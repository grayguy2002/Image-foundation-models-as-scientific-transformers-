from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any
from urllib.request import urlretrieve

import numpy as np
from PIL import Image

from runtime_v4.core.io import utc_now, write_json


RAW_RECORD_SHAPE = (1024, 8001)
DISPLAY_RECORD_SHAPE = (8001, 1024)
DEFAULT_CLIP_PERCENTILE = 99.5
DEFAULT_VMIN = 1500.0
DEFAULT_VMAX = 4500.0
OPENFWI_RAINBOW_URL = "https://raw.githubusercontent.com/lanl/OpenFWI/main/rainbow256.npy"


def _read_manifest_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _resize_float_image(array: np.ndarray, *, size: int, resample: Image.Resampling) -> np.ndarray:
    image = Image.fromarray(np.asarray(array, dtype=np.float32))
    resized = image.resize((size, size), resample)
    return np.asarray(resized, dtype=np.float32)


def _load_record(record_path: Path) -> np.ndarray:
    values = np.fromfile(record_path, dtype=np.float32)
    expected = RAW_RECORD_SHAPE[0] * RAW_RECORD_SHAPE[1]
    if values.size != expected:
        raise ValueError(f"openfwi_record_size_mismatch:{record_path}:{values.size}:{expected}")
    # Equivalent to MATLAB: fread(fid, [Nx, Nt], 'float')'
    return values.reshape(DISPLAY_RECORD_SHAPE)


def _seismic_gray(
    record_time_receiver: np.ndarray,
    *,
    size: int,
    clip_percentile: float,
    clip_abs: float | None = None,
) -> Image.Image:
    resized = _resize_float_image(record_time_receiver, size=size, resample=Image.Resampling.BICUBIC)
    if clip_abs is None or clip_abs <= 0:
        clip_abs = float(np.percentile(np.abs(resized), float(clip_percentile)))
    if not np.isfinite(clip_abs) or clip_abs <= 0:
        clip_abs = 1.0
    norm = np.clip(resized / float(clip_abs), -1.0, 1.0)
    gray = ((norm + 1.0) * 127.5).round().astype(np.uint8)
    return Image.fromarray(gray)


def _load_openfwi_rainbow(output_root: Path) -> np.ndarray:
    cmap_path = output_root / "rainbow256.npy"
    if not cmap_path.is_file():
        urlretrieve(OPENFWI_RAINBOW_URL, cmap_path)
    cmap = np.load(cmap_path)
    if cmap.shape[0] != 256 or cmap.shape[1] < 3:
        raise ValueError(f"openfwi_rainbow_cmap_invalid:{cmap_path}:{cmap.shape}")
    return np.asarray(cmap[:, :3], dtype=np.float32)


def _velocity_rainbow(velocity: np.ndarray, *, size: int, vmin: float, vmax: float, cmap: np.ndarray) -> Image.Image:
    norm = np.clip((np.asarray(velocity, dtype=np.float32) - float(vmin)) / (float(vmax) - float(vmin)), 0.0, 1.0)
    indices = (norm * 255.0).round().astype(np.uint8)
    rgb = (np.asarray(cmap, dtype=np.float32)[indices] * 255.0).round().astype(np.uint8)
    return Image.fromarray(rgb).resize((size, size), Image.Resampling.NEAREST)


def _relative(path: Path, root: Path) -> str:
    return str(path.resolve().relative_to(root.resolve()))


def prepare_dataset(
    *,
    source_root: Path,
    output_root: Path,
    image_size: int,
    clip_percentile: float,
    clip_abs: float | None,
    velocity_min: float,
    velocity_max: float,
    force: bool,
) -> dict[str, Any]:
    source_root = source_root.expanduser().resolve()
    output_root = output_root.expanduser().resolve()
    rows = _read_manifest_csv(source_root / "metadata" / "openfwi_velocity_100_manifest.csv")
    rainbow_cmap = _load_openfwi_rainbow(output_root)
    condition_dir = output_root / "conditions" / "seismic_gather_gray_1024"
    target_dir = output_root / "targets" / "velocity_rainbow_1024"
    manifest_rows: list[dict[str, Any]] = []

    for index, row in enumerate(rows):
        sample_id = str(row["sample_id"])
        record_path = source_root / "records" / f"record_{index + 1}" / "record_tr_0_1024.bin"
        velocity_path = Path(row["velocity_model_npy"]).expanduser().resolve()
        condition_path = condition_dir / f"{index:03d}_{sample_id}_seismic_gather_gray_1024.png"
        target_path = target_dir / f"{index:03d}_{sample_id}_velocity_rainbow_1024.png"
        if force or not condition_path.is_file():
            condition_path.parent.mkdir(parents=True, exist_ok=True)
            record = _load_record(record_path)
            _seismic_gray(record, size=image_size, clip_percentile=clip_percentile, clip_abs=clip_abs).save(condition_path)
        if force or not target_path.is_file():
            target_path.parent.mkdir(parents=True, exist_ok=True)
            velocity = np.load(velocity_path).astype(np.float32)
            _velocity_rainbow(velocity, size=image_size, vmin=velocity_min, vmax=velocity_max, cmap=rainbow_cmap).save(target_path)
        manifest_rows.append(
            {
                "index": index,
                "sample_id": sample_id,
                "dataset": str(row["dataset"]),
                "difficulty": str(row["difficulty"]),
                "difficulty_rank": int(row["difficulty_rank"]),
                "source_file_index": int(row["source_file_index"]),
                "description": str(row["description"]),
                "record_bin": str(record_path),
                "velocity_model_npy": str(velocity_path),
                "source_preview_png": str(Path(row["preview_png"]).expanduser().resolve()),
                "condition_seismic_gather_gray_1024": _relative(condition_path, output_root),
                "target_velocity_rainbow_1024": _relative(target_path, output_root),
                "condition_modality": "seismic_record",
                "target_modality": "velocity_model",
                "raw_record_shape": list(RAW_RECORD_SHAPE),
                "display_record_shape": list(DISPLAY_RECORD_SHAPE),
                "rendered_condition_shape": [image_size, image_size],
                "native_velocity_shape": [70, 70],
                "rendered_target_shape": [image_size, image_size, 3],
                "record_render": {
                    "read_protocol": "MATLAB_equivalent_fread_fid_[Nx_Nt]_float_transpose; Python_values_reshape_[Nt_Nx]",
                    "orientation": "horizontal=receiver_index_0_to_1023; vertical=time_sample_0_to_8000_downsampled_to_1024",
                    "resize": "bicubic_time_axis_downsampling_to_square",
                    "colormap": "gray_variable_density_signed_amplitude",
                    "amplitude_mapping": "negative_dark_zero_mid_gray_positive_bright",
                    "clip_percentile_abs": float(clip_percentile),
                    "clip_abs": None if clip_abs is None or clip_abs <= 0 else float(clip_abs),
                    "raw_dtype": "float32",
                },
                "velocity_render": {
                    "orientation": "native_openfwi_model_grid",
                    "resize": "nearest_neighbor_70_to_1024",
                    "colormap": "OpenFWI_rainbow256_velocity_colormap",
                    "colormap_source": OPENFWI_RAINBOW_URL,
                    "velocity_min": float(velocity_min),
                    "velocity_max": float(velocity_max),
                    "unit": "m_per_s",
                },
                "vmin": float(row["vmin"]),
                "vmax": float(row["vmax"]),
                "vmean": float(row["vmean"]),
                "vstd": float(row["vstd"]),
            }
        )

    manifest_path = output_root / "manifest.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as handle:
        for item in manifest_rows:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    metadata = {
        "schema": "runtime_v4.openfwi_velocity_prepared.v1",
        "created_at_utc": utc_now(),
        "source_root": str(source_root),
        "output_root": str(output_root),
        "sample_count": len(manifest_rows),
        "condition_source": "seismic_gather_gray_1024",
        "target_source": "velocity_rainbow_1024",
        "condition_modality": "seismic_record",
        "target_modality": "velocity_model",
        "image_size": int(image_size),
        "record_render": {
            "raw_record_shape": list(RAW_RECORD_SHAPE),
            "display_record_shape": list(DISPLAY_RECORD_SHAPE),
            "read_protocol": "equivalent_to_show_record_m_fread_[Nx_Nt]_float_transpose",
            "orientation": "horizontal=receiver; vertical=time",
            "clip_percentile_abs": float(clip_percentile),
            "clip_abs": None if clip_abs is None or clip_abs <= 0 else float(clip_abs),
            "colormap": "gray variable-density signed amplitude",
            "amplitude_mapping": "negative=dark, zero=mid-gray, positive=bright",
        },
        "velocity_render": {
            "native_shape": [70, 70],
            "velocity_min": float(velocity_min),
            "velocity_max": float(velocity_max),
            "colormap": "OpenFWI rainbow256",
            "colormap_source": OPENFWI_RAINBOW_URL,
        },
        "manifest": str(manifest_path),
    }
    write_json(output_root / "metadata.json", metadata)
    return metadata


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare OpenFWI velocity records for runtime_v4 image-conditioned diagnostics.")
    parser.add_argument("--source-root", default="/Users/gary/Desktop/AGM/dataset/openfwi_velocity_100")
    parser.add_argument("--output-root", default="/Users/gary/Desktop/AGM/dataset/openfwi_velocity_100/runtime_v4_prepared")
    parser.add_argument("--image-size", type=int, default=1024)
    parser.add_argument("--clip-percentile", type=float, default=DEFAULT_CLIP_PERCENTILE)
    parser.add_argument("--clip-abs", type=float, default=0.0)
    parser.add_argument("--velocity-min", type=float, default=DEFAULT_VMIN)
    parser.add_argument("--velocity-max", type=float, default=DEFAULT_VMAX)
    parser.add_argument("--force", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    metadata = prepare_dataset(
        source_root=Path(args.source_root),
        output_root=Path(args.output_root),
        image_size=int(args.image_size),
        clip_percentile=float(args.clip_percentile),
        clip_abs=float(args.clip_abs),
        velocity_min=float(args.velocity_min),
        velocity_max=float(args.velocity_max),
        force=bool(args.force),
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
