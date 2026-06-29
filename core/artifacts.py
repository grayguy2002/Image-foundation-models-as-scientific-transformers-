from __future__ import annotations

from pathlib import Path
from typing import Any

from runtime_v4.core.io import utc_now, write_json


def write_condition_input(
    path: Path,
    *,
    index: int,
    volume_id: str,
    slice_id: str,
    condition_source: str,
    condition_image: Path,
    condition_source_path: Path,
    condition_metadata: dict[str, object] | None = None,
) -> Path:
    return write_json(
        path,
        {
            "schema": "runtime_v4.condition_input.v1",
            "created_at_utc": utc_now(),
            "index": index,
            "volume_id": volume_id,
            "slice_id": slice_id,
            "condition_source": condition_source,
            "condition_images": [str(condition_image.resolve())],
            "condition_source_path": str(condition_source_path.resolve()),
            "condition_metadata": condition_metadata or {},
            "target_blind_generation": True,
        },
    )


def write_candidate_metadata(
    path: Path,
    *,
    condition_image: Path,
    output_image: Path,
    prompt_file: Path,
    backend_result: dict[str, Any],
    prompt_family: dict[str, Any] | None = None,
    target_policy: dict[str, Any] | None = None,
) -> Path:
    return write_json(
        path,
        {
            "schema": "runtime_v4.image_candidate.v1",
            "condition_image": str(condition_image.resolve()),
            "condition_images": [str(condition_image.resolve())],
            "output_image": str(output_image.resolve()),
            "prompt_file": str(prompt_file.resolve()),
            "prompt_family": prompt_family or {},
            "target_policy": target_policy or {},
            "backend_result": backend_result,
        },
    )


def write_sealed_inference(
    path: Path,
    *,
    index: int,
    volume_id: str,
    slice_id: str,
    status: str,
    candidate_image: Path,
    candidate_metadata: Path,
    condition_input: Path,
    single_condition_verified: bool,
    prompt_family_id: str,
    target_policy: dict[str, Any],
    error: str = "",
) -> Path:
    return write_json(
        path,
        {
            "schema": "runtime_v4.sealed_inference.v1",
            "sealed_at_utc": utc_now(),
            "index": index,
            "volume_id": volume_id,
            "slice_id": slice_id,
            "status": status,
            "candidate_image": str(candidate_image),
            "candidate_metadata": str(candidate_metadata),
            "condition_input": str(condition_input),
            "single_condition_verified": single_condition_verified,
            "prompt_family_id": prompt_family_id,
            "target_policy": target_policy,
            "oracle_visible": False,
            "allowed_claim": "target_blind_performance",
            "target_access_before_seal": False,
            "error": error,
        },
    )
