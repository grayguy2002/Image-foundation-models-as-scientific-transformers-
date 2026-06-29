from __future__ import annotations

from pathlib import Path
from typing import Any

from runtime_v4.core.io import read_json


def _sample_dirs(run_root: Path) -> list[Path]:
    return sorted(path for path in (run_root / "samples").glob("*") if path.is_dir())


def build_target_blind_review_packets(run_root: str | Path, *, limit: int = 0) -> list[dict[str, Any]]:
    root = Path(run_root).expanduser().resolve()
    experiment = read_json(root / "experiment.json")
    packets: list[dict[str, Any]] = []
    for sample_dir in _sample_dirs(root):
        sealed_path = sample_dir / "sealed_inference.json"
        condition_path = sample_dir / "condition_input.json"
        metadata_path = sample_dir / "candidate.metadata.json"
        if not sealed_path.is_file() or not condition_path.is_file() or not metadata_path.is_file():
            continue
        sealed = read_json(sealed_path)
        if sealed.get("status") not in {"completed", "skipped_existing"}:
            continue
        condition = read_json(condition_path)
        metadata = read_json(metadata_path)
        candidate_image = Path(str(sealed.get("candidate_image") or "")).expanduser().resolve()
        condition_images = [Path(str(item)).expanduser().resolve() for item in list(condition.get("condition_images") or [])]
        if len(condition_images) != 1:
            continue
        packet = {
            "schema": "runtime_v4.llm_review_packet.v1",
            "review_mode": "target_blind",
            "run_id": root.name,
            "run_root": str(root),
            "sample_id": str(sealed.get("slice_id") or ""),
            "sample_index": int(sealed.get("index") or 0),
            "volume_id": str(sealed.get("volume_id") or ""),
            "candidate_id": str(experiment.get("candidate_name") or root.name),
            "task": str(experiment.get("task") or ""),
            "candidate_image": str(candidate_image),
            "condition_image": str(condition_images[0]),
            "condition_source": str(experiment.get("condition_source") or condition.get("condition_source") or ""),
            "prompt_family_id": str(experiment.get("prompt_family_id") or sealed.get("prompt_family_id") or ""),
            "prompt_family": experiment.get("prompt_family") or metadata.get("prompt_family") or {},
            "target_policy": {
                "inference_access": "forbidden",
                "review_access": "forbidden",
                "review_mode": "target_blind",
            },
            "task_description": _task_description(str(experiment.get("task") or "")),
            "image_order": ["condition_image", "candidate_image"],
            "forbidden_inputs": ["target", "reference", "posthoc_metrics", "error_map", "target_derived_text"],
            "source_artifacts": {
                "sealed_inference": str(sealed_path.resolve()),
                "condition_input": str(condition_path.resolve()),
                "candidate_metadata": str(metadata_path.resolve()),
            },
        }
        packets.append(packet)
        if limit > 0 and len(packets) >= limit:
            break
    return packets


def _task_description(task: str) -> str:
    if task == "openfwi_velocity_inversion":
        return (
            "Review whether the candidate is a target-blind velocity-model inversion attempt from the supplied seismic shot-gather condition. "
            "The condition and candidate are different modalities; do not judge by pixel similarity and do not use any hidden target/reference."
        )
    if task == "reaction_diffusion_forecast":
        return (
            "Review whether the candidate is a target-blind future reaction-diffusion field forecast "
            "anchored to the supplied current-state condition. Do not use or infer any hidden target/reference."
        )
    if task == "sleipner_timelapse_forecast":
        return (
            "Review whether the candidate is a target-blind later-survey Sleipner seismic amplitude forecast "
            "anchored to the supplied earlier-survey seismic section. Do not use or infer any hidden target/reference."
        )
    return (
        "Review whether the candidate preserves the supplied CT condition as scientific evidence. "
        "Do not use or infer any hidden target/reference."
    )
