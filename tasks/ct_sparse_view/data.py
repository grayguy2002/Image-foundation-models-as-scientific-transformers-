from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from runtime_v4.core.io import read_json
from runtime_v4.core.paths import resolve_project_path
from runtime_v4.tasks.base import Condition, Sample


WINDOW_DIR = "window_3000_500"
CVG_RAW_DIR = Path("cvgdiff/default/raw/cvgdiff_default_18view_b1_r4_t0p97/(3000,500)")


def volume_id_from_slice_id(slice_id: str) -> str:
    parts = slice_id.split(".")
    if len(parts) >= 3:
        return ".".join(parts[:3])
    return slice_id


def load_generated_grayscale(path: str | Path, *, target_shape: int = 256) -> np.ndarray:
    image = Image.open(resolve_project_path(path)).convert("L")
    if image.size != (target_shape, target_shape):
        image = image.resize((target_shape, target_shape), Image.Resampling.BICUBIC)
    return np.asarray(image, dtype=np.float32) / 255.0


def save_png_from_unit_array(array_path: Path, output_path: Path, *, size: int = 1024) -> None:
    arr = np.load(array_path).astype(np.float32)
    gray = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    image = Image.fromarray(gray)
    if image.size != (size, size):
        image = image.resize((size, size), Image.Resampling.NEAREST)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def copy_or_resize_png(source: Path, output_path: Path, *, size: int = 1024) -> None:
    image = Image.open(source).convert("L")
    if image.size != (size, size):
        image = image.resize((size, size), Image.Resampling.NEAREST)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


class CTSparseViewTask:
    def __init__(self, dataset_root: str | Path) -> None:
        self.dataset_root = resolve_project_path(dataset_root)
        self._records_cache: list[dict[str, Any]] | None = None

    @property
    def cross_modal_condition(self) -> bool:
        return False

    def _records(self) -> list[dict[str, Any]]:
        if self._records_cache is None:
            manifest = read_json(self.dataset_root / "manifest.json")
            self._records_cache = list(manifest.get("records") or [])
        return self._records_cache

    def _sample_from_index(self, index: int) -> Sample:
        records_by_index = {int(record["index"]): record for record in self._records()}
        record = records_by_index[int(index)]
        return Sample(
            index=int(record["index"]),
            sample_id=str(record["slice_id"]),
            volume_id=volume_id_from_slice_id(str(record["slice_id"])),
        )

    def load_samples(self, start_index: int, limit: int, *, sample_indices: list[int] | None = None) -> list[Sample]:
        records = list(self._records())
        if sample_indices is not None:
            records_by_index = {int(record["index"]): record for record in records}
            missing = [index for index in sample_indices if index not in records_by_index]
            if missing:
                raise ValueError(f"sample_indices_not_found:{missing}")
            records = [records_by_index[index] for index in sample_indices]
        elif limit > 0:
            records = records[start_index : start_index + limit]
        else:
            records = records[start_index:]
        if not records:
            raise ValueError("no_records_selected")
        return [
            Sample(
                index=int(record["index"]),
                sample_id=str(record["slice_id"]),
                volume_id=volume_id_from_slice_id(str(record["slice_id"])),
            )
            for record in records
        ]

    def _resolve_condition_variant(self, sample: Sample, condition_source: str) -> tuple[str, Sample, dict[str, object]]:
        if condition_source.endswith("_shuffled_shift17"):
            base_source = condition_source.removesuffix("_shuffled_shift17")
            records = self._records()
            source_index = (sample.index + 17) % len(records)
            source_sample = self._sample_from_index(source_index)
            return (
                base_source,
                source_sample,
                {
                    "condition_variant": "shuffled_shift17",
                    "condition_target_index": sample.index,
                    "condition_source_index": source_sample.index,
                    "condition_source_sample_id": source_sample.sample_id,
                    "condition_index_shift": 17,
                },
            )
        return (
            condition_source,
            sample,
            {
                "condition_variant": "matched",
                "condition_target_index": sample.index,
                "condition_source_index": sample.index,
                "condition_source_sample_id": sample.sample_id,
            },
        )

    def prepare_condition(self, sample: Sample, run_root: Path, condition_source: str, *, force: bool) -> Condition:
        base_source, source_sample, metadata = self._resolve_condition_variant(sample, condition_source)
        condition_root = run_root / "conditions" / condition_source / WINDOW_DIR
        condition_image = condition_root / f"{sample.index:03d}_{sample.sample_id}_{condition_source}_1024.png"
        if base_source == "cvg_body_window":
            source = self.dataset_root / CVG_RAW_DIR / f"{source_sample.index:03d}_pred_CvG-Diff.png"
            if not source.is_file():
                raise FileNotFoundError(f"missing_cvg_condition:{source}")
            if force or not condition_image.is_file():
                copy_or_resize_png(source, condition_image)
            return Condition(
                image_path=condition_image,
                source_path=source,
                source_index=source_sample.index,
                source_sample_id=source_sample.sample_id,
                metadata=metadata,
            )
        if base_source == "fbp_body_window":
            source = self.dataset_root / "fbp" / "18view" / "arrays" / WINDOW_DIR / f"{source_sample.sample_id}_fbp.npy"
            if not source.is_file():
                raise FileNotFoundError(f"missing_fbp_condition:{source}")
            if force or not condition_image.is_file():
                save_png_from_unit_array(source, condition_image)
            return Condition(
                image_path=condition_image,
                source_path=source,
                source_index=source_sample.index,
                source_sample_id=source_sample.sample_id,
                metadata=metadata,
            )
        raise ValueError(f"unsupported_condition_source:{condition_source}")

    def load_target(self, sample: Sample) -> np.ndarray:
        path = self.dataset_root / "targets" / "windowed_256" / WINDOW_DIR / f"{sample.sample_id}.npy"
        return np.load(path).astype(np.float32)

    def load_generated(self, image_path: Path) -> np.ndarray:
        return load_generated_grayscale(image_path, target_shape=256)
