from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from runtime_v4.core.paths import resolve_project_path
from runtime_v4.tasks.base import Condition, Sample


def load_gray_unit(path: str | Path, *, target_shape: int = 256) -> np.ndarray:
    image = Image.open(resolve_project_path(path)).convert("L")
    if image.size != (target_shape, target_shape):
        image = image.resize((target_shape, target_shape), Image.Resampling.BICUBIC)
    return np.asarray(image, dtype=np.float32) / 255.0


def load_rgb_unit(path: str | Path, *, target_shape: int = 256) -> np.ndarray:
    image = Image.open(resolve_project_path(path)).convert("RGB")
    if image.size != (target_shape, target_shape):
        image = image.resize((target_shape, target_shape), Image.Resampling.BICUBIC)
    return np.asarray(image, dtype=np.float32) / 255.0


def copy_or_resize_rgb(source: Path, output_path: Path, *, size: int = 1024) -> None:
    image = Image.open(source).convert("RGB")
    if image.size != (size, size):
        image = image.resize((size, size), Image.Resampling.BICUBIC)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


class OpenFWIVelocityInversionTask:
    def __init__(self, dataset_root: str | Path) -> None:
        self.dataset_root = resolve_project_path(dataset_root)
        self._records_cache: list[dict[str, Any]] | None = None

    @property
    def cross_modal_condition(self) -> bool:
        return True

    def _records(self) -> list[dict[str, Any]]:
        if self._records_cache is None:
            manifest_path = self.dataset_root / "manifest.jsonl"
            self._records_cache = [
                {**json.loads(line), "index": index}
                for index, line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines())
                if line.strip()
            ]
        return self._records_cache

    def _record_by_index(self, index: int) -> dict[str, Any]:
        records_by_index = {int(record["index"]): record for record in self._records()}
        if index not in records_by_index:
            raise ValueError(f"sample_index_not_found:{index}")
        return records_by_index[index]

    def _sample_from_record(self, record: dict[str, Any]) -> Sample:
        return Sample(
            index=int(record["index"]),
            sample_id=str(record["sample_id"]),
            volume_id=str(record["dataset"]),
        )

    def _shuffle_group_key(self, record: dict[str, Any]) -> str:
        return str(record["difficulty"])

    def load_samples(self, start_index: int, limit: int, *, sample_indices: list[int] | None = None) -> list[Sample]:
        records = list(self._records())
        if sample_indices is not None:
            records = [self._record_by_index(int(index)) for index in sample_indices]
        elif limit > 0:
            records = records[start_index : start_index + limit]
        else:
            records = records[start_index:]
        if not records:
            raise ValueError("no_records_selected")
        return [self._sample_from_record(record) for record in records]

    def _record_for_sample(self, sample: Sample) -> dict[str, Any]:
        record = self._record_by_index(sample.index)
        if str(record["sample_id"]) != sample.sample_id:
            raise ValueError(f"sample_record_mismatch:{sample.index}:{sample.sample_id}:{record['sample_id']}")
        return record

    def _resolve_condition_variant(
        self,
        sample: Sample,
        condition_source: str,
    ) -> tuple[str, dict[str, Any], dict[str, object]]:
        target_record = self._record_for_sample(sample)
        if condition_source.endswith("_shuffled_shift17"):
            base_source = condition_source.removesuffix("_shuffled_shift17")
            if base_source != "seismic_gather_gray_1024":
                raise ValueError(f"unsupported_condition_source:{condition_source}")
            records = sorted(
                (record for record in self._records() if self._shuffle_group_key(record) == self._shuffle_group_key(target_record)),
                key=lambda record: int(record["index"]),
            )
            if len(records) < 2:
                raise ValueError(f"insufficient_shuffle_group:{condition_source}:{sample.index}")
            positions = {int(record["index"]): position for position, record in enumerate(records)}
            source_record = records[(positions[sample.index] + 17) % len(records)]
            return (
                base_source,
                source_record,
                {
                    "condition_variant": "shuffled_shift17",
                    "condition_target_index": sample.index,
                    "condition_source_index": int(source_record["index"]),
                    "condition_source_sample_id": str(source_record["sample_id"]),
                    "condition_index_shift": 17,
                    "condition_shuffle_scope": "difficulty_bucket",
                },
            )
        return (
            condition_source,
            target_record,
            {
                "condition_variant": "matched",
                "condition_target_index": sample.index,
                "condition_source_index": sample.index,
                "condition_source_sample_id": sample.sample_id,
            },
        )

    def prepare_condition(self, sample: Sample, run_root: Path, condition_source: str, *, force: bool) -> Condition:
        target_record = self._record_for_sample(sample)
        base_source, source_record, metadata = self._resolve_condition_variant(sample, condition_source)
        if base_source != "seismic_gather_gray_1024":
            raise ValueError(f"unsupported_condition_source:{condition_source}")
        source = self.dataset_root / str(source_record["condition_seismic_gather_gray_1024"])
        if not source.is_file():
            raise FileNotFoundError(f"missing_openfwi_condition:{source}")
        condition_root = run_root / "conditions" / condition_source
        condition_image = condition_root / f"{sample.index:03d}_{sample.sample_id}_{condition_source}.png"
        if force or not condition_image.is_file():
            copy_or_resize_rgb(source, condition_image)
        return Condition(
            image_path=condition_image,
            source_path=source,
            source_index=int(source_record["index"]),
            source_sample_id=str(source_record["sample_id"]),
            metadata={
                **metadata,
                "condition_modality": str(source_record.get("condition_modality") or "seismic_record"),
                "target_modality": str(target_record.get("target_modality") or "velocity_model"),
                "dataset": str(target_record["dataset"]),
                "difficulty": str(target_record["difficulty"]),
                "difficulty_rank": int(target_record["difficulty_rank"]),
                "source_file_index": int(target_record["source_file_index"]),
                "condition_source_file_index": int(source_record["source_file_index"]),
                "description": str(target_record.get("description") or ""),
                "record_bin": str(source_record.get("record_bin") or ""),
                "velocity_model_npy": str(target_record.get("velocity_model_npy") or ""),
                "raw_record_shape": list(source_record.get("raw_record_shape") or []),
                "rendered_condition_shape": list(source_record.get("rendered_condition_shape") or []),
                "native_velocity_shape": list(target_record.get("native_velocity_shape") or []),
                "record_render": dict(source_record.get("record_render") or {}),
                "velocity_render": dict(target_record.get("velocity_render") or {}),
            },
        )

    def load_target(self, sample: Sample) -> np.ndarray:
        record = self._record_for_sample(sample)
        path = self.dataset_root / str(record["target_velocity_rainbow_1024"])
        return load_rgb_unit(path, target_shape=256)

    def load_generated(self, image_path: Path) -> np.ndarray:
        return load_rgb_unit(image_path, target_shape=256)
