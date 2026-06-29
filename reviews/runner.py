from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Mapping

from runtime_v4.backends.openai_review import create_responses_review, parse_json_object
from runtime_v4.core.io import read_json, utc_now, write_json
from runtime_v4.reviews.packet import build_target_blind_review_packets
from runtime_v4.reviews.prompts import (
    TARGET_BLIND_CT_REVIEW_INSTRUCTIONS,
    TARGET_BLIND_OPENFWI_REVIEW_INSTRUCTIONS,
    TARGET_BLIND_REACTION_DIFFUSION_REVIEW_INSTRUCTIONS,
    TARGET_BLIND_SLEIPNER_REVIEW_INSTRUCTIONS,
)
from runtime_v4.reviews.schema import validate_review_payload


def review_payload_is_reusable(review: Mapping[str, Any]) -> bool:
    if validate_review_payload(review):
        return False
    metadata = dict(review.get("runtime_v4_review_metadata") or {})
    if metadata.get("parse_status") == "failed":
        return False
    if list(metadata.get("validation_errors") or []):
        return False
    return True


def run_target_blind_reviews(
    *,
    run_root: str | Path,
    backend_config: str | Path,
    limit: int = 0,
    force: bool = False,
    max_workers: int = 1,
) -> dict[str, Any]:
    root = Path(run_root).expanduser().resolve()
    backend = read_json(backend_config)
    packets = build_target_blind_review_packets(root, limit=limit)
    review_root = root / "llm_reviews" / "target_blind"
    review_root.mkdir(parents=True, exist_ok=True)

    def review_one_packet(packet: Mapping[str, Any]) -> dict[str, Any]:
        sample_index = int(packet["sample_index"])
        sample_id = str(packet["sample_id"])
        output_path = review_root / f"{sample_index:03d}_{sample_id}_review.json"
        if output_path.is_file() and not force:
            review = read_json(output_path)
            if review_payload_is_reusable(review):
                return _review_row(review, output_path=output_path)
        response_meta = create_responses_review(
            instructions=_instructions_for_packet(packet),
            user_payload=_packet_for_model(packet),
            image_paths=[Path(packet["condition_image"]), Path(packet["candidate_image"])],
            backend=backend,
        )
        raw_text = str(response_meta.get("raw_output_text") or "")
        try:
            review = parse_json_object(raw_text)
            parse_status = "passed"
        except Exception as exc:
            review = {
                "schema": "runtime_v4.llm_review.v1",
                "review_mode": "target_blind",
                "reviewer_model": str(backend.get("model") or ""),
                "sample_id": sample_id,
                "candidate_id": str(packet["candidate_id"]),
                "scores": {},
                "evidence": [],
                "summary": "",
                "claim_boundary": "technical scientific image review, not clinical diagnosis",
                "parse_error": f"{exc.__class__.__name__}: {exc}",
                "raw_output_text": raw_text,
            }
            parse_status = "failed"
        review.setdefault("schema", "runtime_v4.llm_review.v1")
        review.setdefault("review_mode", "target_blind")
        review.setdefault("reviewer_model", str(backend.get("model") or ""))
        review.setdefault("sample_id", sample_id)
        review.setdefault("candidate_id", str(packet["candidate_id"]))
        review.setdefault("claim_boundary", "technical scientific image review, not clinical diagnosis")
        validation_errors = validate_review_payload(review)
        payload = {
            **review,
            "runtime_v4_review_metadata": {
                "created_at_utc": utc_now(),
                "parse_status": parse_status,
                "validation_errors": validation_errors,
                "backend": {key: value for key, value in backend.items() if "key" not in str(key).lower()},
                "response_meta": response_meta,
                "packet": packet,
            },
        }
        write_json(output_path, payload)
        return _review_row(payload, output_path=output_path)

    worker_count = max(1, int(max_workers))
    if worker_count == 1:
        rows = [review_one_packet(packet) for packet in packets]
    else:
        rows = []
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = [executor.submit(review_one_packet, packet) for packet in packets]
            for future in as_completed(futures):
                rows.append(future.result())
    rows.sort(key=lambda row: str(row["sample_id"]))

    summary = {
        "schema": "runtime_v4.llm_review_run.v1",
        "created_at_utc": utc_now(),
        "run_root": str(root),
        "review_root": str(review_root),
        "review_mode": "target_blind",
        "reviewer_model": str(backend.get("model") or ""),
        "packet_count": len(packets),
        "review_count": len(rows),
        "rows": rows,
    }
    write_json(review_root / "review_summary.json", summary)
    return summary


def _instructions_for_packet(packet: Mapping[str, Any]) -> str:
    task = str(packet.get("task") or "")
    if task == "openfwi_velocity_inversion":
        return TARGET_BLIND_OPENFWI_REVIEW_INSTRUCTIONS
    if task == "reaction_diffusion_forecast":
        return TARGET_BLIND_REACTION_DIFFUSION_REVIEW_INSTRUCTIONS
    if task == "sleipner_timelapse_forecast":
        return TARGET_BLIND_SLEIPNER_REVIEW_INSTRUCTIONS
    return TARGET_BLIND_CT_REVIEW_INSTRUCTIONS


def _packet_for_model(packet: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema": packet.get("schema"),
        "review_mode": packet.get("review_mode"),
        "task_description": packet.get("task_description"),
        "sample_id": packet.get("sample_id"),
        "candidate_id": packet.get("candidate_id"),
        "condition_source": packet.get("condition_source"),
        "prompt_family_id": packet.get("prompt_family_id"),
        "prompt_family": packet.get("prompt_family"),
        "target_policy": packet.get("target_policy"),
        "image_order": packet.get("image_order"),
        "forbidden_inputs": packet.get("forbidden_inputs"),
    }


def _review_row(review: Mapping[str, Any], *, output_path: Path) -> dict[str, Any]:
    scores = dict(review.get("scores") or {})
    metadata = dict(review.get("runtime_v4_review_metadata") or {})
    backend = dict(metadata.get("backend") or {})
    return {
        "sample_id": str(review.get("sample_id") or ""),
        "candidate_id": str(review.get("candidate_id") or ""),
        "review_mode": str(review.get("review_mode") or ""),
        "reviewer_self_report": str(review.get("reviewer_model") or ""),
        "reviewer_backend_model": str(backend.get("model") or ""),
        "condition_preservation": _score(scores.get("condition_preservation")),
        "artifact_suppression": _score(scores.get("artifact_suppression")),
        "over_enhancement_risk": _score(scores.get("over_enhancement_risk")),
        "hallucination_risk": _score(scores.get("hallucination_risk")),
        "scientific_usability": _score(scores.get("scientific_usability")),
        "parse_status": str(metadata.get("parse_status") or ""),
        "validation_errors": ";".join(str(item) for item in list(metadata.get("validation_errors") or [])),
        "review_path": str(output_path),
    }


def _score(value: Any) -> int | str:
    try:
        return int(value)
    except Exception:
        return ""
