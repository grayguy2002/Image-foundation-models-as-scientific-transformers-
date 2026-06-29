from __future__ import annotations

from pathlib import Path
from typing import Any

from runtime_v4.core.io import read_json


TARGET_LEAK_KEYS = {
    "target",
    "target_image",
    "target_array",
    "target_path",
    "reference",
    "reference_image",
    "reference_array",
    "metrics",
    "rmse",
    "psnr",
    "ssim",
    "error_map",
    "target_derived_text",
}


def _walk_forbidden_keys(payload: Any, *, prefix: str = "") -> list[str]:
    hits: list[str] = []
    if isinstance(payload, dict):
        for key, value in payload.items():
            key_str = str(key)
            path = f"{prefix}.{key_str}" if prefix else key_str
            if key_str.lower() in TARGET_LEAK_KEYS:
                hits.append(path)
            hits.extend(_walk_forbidden_keys(value, prefix=path))
    elif isinstance(payload, list):
        for index, item in enumerate(payload):
            hits.extend(_walk_forbidden_keys(item, prefix=f"{prefix}[{index}]"))
    return hits


def validate_sealed_inference_file(path: str | Path) -> list[str]:
    sealed_path = Path(path).expanduser().resolve()
    errors: list[str] = []
    if not sealed_path.is_file():
        return [f"missing_sealed_inference:{sealed_path}"]
    payload = read_json(sealed_path)
    if payload.get("schema") != "runtime_v4.sealed_inference.v1":
        errors.append(f"unsupported_sealed_schema:{payload.get('schema')}")
    if payload.get("target_access_before_seal") is not False:
        errors.append("target_access_before_seal_must_be_false")
    if payload.get("oracle_visible") is True and payload.get("allowed_claim") != "upper_bound_only":
        errors.append("oracle_visible_requires_upper_bound_only")
    candidate = Path(str(payload.get("candidate_image") or "")).expanduser()
    if not candidate.is_absolute():
        candidate = sealed_path.parent / candidate
    if payload.get("status") in {"completed", "skipped_existing"} and not candidate.resolve().is_file():
        errors.append(f"missing_sealed_candidate_image:{candidate.resolve()}")
    condition_input = Path(str(payload.get("condition_input") or "")).expanduser()
    if not condition_input.is_absolute():
        condition_input = sealed_path.parent / condition_input
    if not condition_input.resolve().is_file():
        errors.append(f"missing_condition_input:{condition_input.resolve()}")
    else:
        condition_payload = read_json(condition_input.resolve())
        leaks = _walk_forbidden_keys(condition_payload)
        errors.extend(f"condition_input_forbidden_key:{item}" for item in leaks)
    leaks = _walk_forbidden_keys(payload)
    allowed_top_level = {"target_access_before_seal"}
    for leak in leaks:
        if leak not in allowed_top_level:
            errors.append(f"sealed_inference_forbidden_key:{leak}")
    return errors


def validate_run_sealed_contract(run_root: str | Path) -> dict[str, Any]:
    root = Path(run_root).expanduser().resolve()
    sealed_files = sorted(root.glob("samples/*/sealed_inference.json"))
    errors: list[str] = []
    for sealed_file in sealed_files:
        for error in validate_sealed_inference_file(sealed_file):
            errors.append(f"{sealed_file}:{error}")
    if not sealed_files:
        errors.append(f"no_sealed_inference_files:{root}")
    return {
        "schema": "runtime_v4.sealed_contract_validation.v1",
        "run_root": str(root),
        "sealed_count": len(sealed_files),
        "valid": not errors,
        "errors": errors,
    }
