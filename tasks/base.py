from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Sample:
    index: int
    sample_id: str
    volume_id: str


@dataclass(frozen=True)
class Condition:
    image_path: Path
    source_path: Path
    source_index: int | None = None
    source_sample_id: str | None = None
    metadata: dict[str, object] | None = None


class ScientificTask(Protocol):
    @property
    def cross_modal_condition(self) -> bool:
        ...

    def load_samples(self, start_index: int, limit: int, *, sample_indices: list[int] | None = None) -> list[Sample]:
        ...

    def prepare_condition(self, sample: Sample, run_root: Path, condition_source: str, *, force: bool) -> Condition:
        ...

    def load_target(self, sample: Sample) -> np.ndarray:
        ...

    def load_generated(self, image_path: Path) -> np.ndarray:
        ...
