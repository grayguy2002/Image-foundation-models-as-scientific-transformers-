from __future__ import annotations

from typing import Any, Mapping


REVIEW_DIMENSIONS = [
    "condition_preservation",
    "artifact_suppression",
    "over_enhancement_risk",
    "hallucination_risk",
    "scientific_usability",
]


REVIEW_OUTPUT_SCHEMA = {
    "schema": "runtime_v4.llm_review.v1",
    "review_mode": "target_blind | reference_visible",
    "reviewer_model": "string",
    "sample_id": "string",
    "candidate_id": "string",
    "scores": {dimension: "integer 0-5, higher is better / lower risk" for dimension in REVIEW_DIMENSIONS},
    "evidence": [
        {
            "dimension": "one review dimension",
            "region": "short region label",
            "observation": "visual observation grounded in supplied images",
        }
    ],
    "summary": "short summary",
    "claim_boundary": "technical scientific image review, not clinical diagnosis",
}


def validate_review_payload(payload: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    if payload.get("schema") != "runtime_v4.llm_review.v1":
        errors.append(f"unsupported_review_schema:{payload.get('schema')}")
    if payload.get("review_mode") not in {"target_blind", "reference_visible"}:
        errors.append(f"unsupported_review_mode:{payload.get('review_mode')}")
    scores = payload.get("scores")
    if not isinstance(scores, Mapping):
        errors.append("scores_must_be_object")
        return errors
    for dimension in REVIEW_DIMENSIONS:
        if dimension not in scores:
            errors.append(f"missing_score:{dimension}")
            continue
        try:
            value = int(scores[dimension])
        except Exception:
            errors.append(f"non_integer_score:{dimension}:{scores[dimension]}")
            continue
        if value < 0 or value > 5:
            errors.append(f"score_out_of_range:{dimension}:{value}")
    evidence = payload.get("evidence")
    if not isinstance(evidence, list):
        errors.append("evidence_must_be_list")
    return errors
