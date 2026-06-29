from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from runtime_v4.core.io import read_json
from runtime_v4.core.paths import resolve_project_path


RUNTIME_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REGISTRY = RUNTIME_ROOT / "prompt_families" / "registry.json"


@dataclass(frozen=True)
class PromptFamily:
    family_id: str
    task: str
    family: str
    version: str
    path: Path
    purpose: str
    intervention: str
    text: str
    payload: dict[str, Any]


def load_prompt_registry(path: str | Path = DEFAULT_REGISTRY) -> dict[str, Any]:
    registry_path = resolve_project_path(path)
    payload = read_json(registry_path)
    if payload.get("schema") != "runtime_v4.prompt_family_registry.v1":
        raise ValueError(f"unsupported_prompt_registry_schema:{payload.get('schema')}")
    return payload


def resolve_prompt_family(family_id: str, *, registry_path: str | Path = DEFAULT_REGISTRY) -> PromptFamily:
    registry_file = resolve_project_path(registry_path)
    payload = load_prompt_registry(registry_file)
    families = payload.get("families") or {}
    entry = families.get(family_id)
    if not isinstance(entry, dict):
        raise KeyError(f"unknown_prompt_family_id:{family_id}")
    raw_path = Path(str(entry.get("path") or ""))
    prompt_path = raw_path if raw_path.is_absolute() else registry_file.parent / raw_path
    prompt_path = prompt_path.expanduser().resolve()
    if not prompt_path.is_file():
        raise FileNotFoundError(f"missing_prompt_family_file:{family_id}:{prompt_path}")
    return PromptFamily(
        family_id=family_id,
        task=str(entry.get("task") or ""),
        family=str(entry.get("family") or ""),
        version=str(entry.get("version") or ""),
        path=prompt_path,
        purpose=str(entry.get("purpose") or ""),
        intervention=str(entry.get("intervention") or ""),
        text=prompt_path.read_text(encoding="utf-8").strip(),
        payload=dict(entry),
    )


def prompt_family_summary(prompt: PromptFamily) -> dict[str, Any]:
    return {
        "prompt_family_id": prompt.family_id,
        "task": prompt.task,
        "family": prompt.family,
        "version": prompt.version,
        "path": str(prompt.path),
        "purpose": prompt.purpose,
        "intervention": prompt.intervention,
    }
