from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from runtime_v4.tasks.base import Condition, Sample


def _read_image(path: str | Path, *, mode: str, target_size: tuple[int, int]) -> np.ndarray:
    image = Image.open(Path(path).expanduser().resolve()).convert(mode)
    if image.size != target_size:
        image = image.resize(target_size, Image.Resampling.BICUBIC)
    array = np.asarray(image, dtype=np.float32)
    if mode == "L":
        return array / 255.0
    return array / 255.0


def _resize_image(source: Path, output_path: Path, *, mode: str, size: tuple[int, int]) -> None:
    image = Image.open(source).convert(mode)
    if image.size != size:
        image = image.resize(size, Image.Resampling.BICUBIC)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


class PairedReconstructionTask:
    def __init__(self, dataset_root: str | Path) -> None:
        self.dataset_root = Path(dataset_root).expanduser().resolve()
        self._records_cache: list[dict[str, Any]] | None = None
        self._image_mode: str | None = None
        self._target_size: tuple[int, int] | None = None
        self._condition_source: str | None = None

    @property
    def cross_modal_condition(self) -> bool:
        return False

    def _records(self) -> list[dict[str, Any]]:
        if self._records_cache is None:
            samples_csv = self.dataset_root / "metadata" / "samples.csv"
            with samples_csv.open("r", encoding="utf-8", newline="") as handle:
                self._records_cache = list(csv.DictReader(handle))
        return self._records_cache

    def _record_by_index(self, index: int) -> dict[str, Any]:
        records = self._records()
        if index < 0 or index >= len(records):
            raise ValueError(f"sample_index_not_found:{index}")
        return records[index]

    def _sample_from_record(self, index: int, record: dict[str, Any]) -> Sample:
        volume_id = next(
            (
                str(record.get(field) or "").strip()
                for field in ("aoi", "fov", "cell", "source_file", "source_repo")
                if str(record.get(field) or "").strip()
            ),
            "",
        )
        if not volume_id:
            volume_id = Path(str(record.get("condition_path") or "")).stem or self.dataset_root.name
        return Sample(
            index=index,
            sample_id=str(record.get("sample_id") or f"{index:04d}"),
            volume_id=volume_id,
        )

    def load_samples(self, start_index: int, limit: int, *, sample_indices: list[int] | None = None) -> list[Sample]:
        records = list(self._records())
        if sample_indices is not None:
            records = [self._record_by_index(int(index)) for index in sample_indices]
            indices = [int(index) for index in sample_indices]
        elif limit > 0:
            records = records[start_index : start_index + limit]
            indices = list(range(start_index, start_index + len(records)))
        else:
            records = records[start_index:]
            indices = list(range(start_index, start_index + len(records)))
        if not records:
            raise ValueError("no_records_selected")
        return [self._sample_from_record(index, record) for index, record in zip(indices, records)]

    def _record_for_sample(self, sample: Sample) -> dict[str, Any]:
        return self._record_by_index(sample.index)

    def _infer_sample_index_from_path(self, image_path: Path) -> int:
        for part in [image_path.name, *[parent.name for parent in image_path.parents]]:
            match = re.match(r"^(\d+)_", part)
            if match:
                return int(match.group(1))
        raise ValueError(f"unable_to_infer_sample_index_from_path:{image_path}")

    def _ensure_image_info(self) -> None:
        if self._image_mode is not None and self._target_size is not None and self._condition_source is not None:
            return
        record = self._record_by_index(0)
        condition_path = self.dataset_root / str(record.get("condition_path") or "")
        target_path = self.dataset_root / str(record.get("target_path") or "")
        if not condition_path.is_file():
            raise FileNotFoundError(f"missing_condition_path:{condition_path}")
        if not target_path.is_file():
            raise FileNotFoundError(f"missing_target_path:{target_path}")
        with Image.open(target_path) as image:
            self._image_mode = "RGB" if image.mode in {"RGB", "RGBA"} else "L"
            self._target_size = image.size
        self._condition_source = Path(str(record.get("condition_path") or "")).parent.name

    def prepare_condition(self, sample: Sample, run_root: Path, condition_source: str, *, force: bool) -> Condition:
        self._ensure_image_info()
        assert self._image_mode is not None
        assert self._target_size is not None
        assert self._condition_source is not None
        if condition_source != self._condition_source:
            raise ValueError(f"unsupported_condition_source:{condition_source}")
        record = self._record_for_sample(sample)
        source = self.dataset_root / str(record.get("condition_path") or "")
        if not source.is_file():
            raise FileNotFoundError(f"missing_condition_image:{source}")
        condition_root = run_root / "conditions" / condition_source
        condition_image = condition_root / f"{sample.index:03d}_{sample.sample_id}_{condition_source}.png"
        if force or not condition_image.is_file():
            _resize_image(source, condition_image, mode=self._image_mode, size=(1024, 1024))
        return Condition(
            image_path=condition_image,
            source_path=source,
            source_index=sample.index,
            source_sample_id=sample.sample_id,
            metadata={
                "condition_variant": "matched",
                "condition_target_index": sample.index,
                "condition_source_index": sample.index,
                "condition_source_sample_id": sample.sample_id,
                "condition_source_field": condition_source,
                "image_mode": self._image_mode,
                "target_size": list(self._target_size),
                "dataset_name": self.dataset_root.name,
                "selection_metadata": {
                    key: value
                    for key, value in record.items()
                    if key not in {"condition_path", "target_path"}
                },
            },
        )

    def load_target(self, sample: Sample) -> np.ndarray:
        self._ensure_image_info()
        assert self._image_mode is not None
        record = self._record_for_sample(sample)
        path = self.dataset_root / str(record.get("target_path") or "")
        with Image.open(path) as image:
            target_size = image.size
        return _read_image(path, mode=self._image_mode, target_size=target_size)

    def load_generated(self, image_path: Path) -> np.ndarray:
        self._ensure_image_info()
        assert self._image_mode is not None
        assert self._target_size is not None
        index = self._infer_sample_index_from_path(image_path)
        record = self._record_by_index(index)
        target_path = self.dataset_root / str(record.get("target_path") or "")
        with Image.open(target_path) as target_image:
            target_size = target_image.size
        return _read_image(image_path, mode=self._image_mode, target_size=target_size)
