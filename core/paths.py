from __future__ import annotations

from pathlib import Path


RUNTIME_ROOT = Path(__file__).resolve().parents[1]
CODE_ROOT = RUNTIME_ROOT.parent
PROJECT_ROOT = CODE_ROOT.parent if CODE_ROOT.name == "code" else RUNTIME_ROOT.parent
DATASET_ROOT = PROJECT_ROOT / "dataset"
SESSION_ROOT = PROJECT_ROOT / "runtime_v4_sessions"

LEGACY_PROJECT_ROOTS = (
    Path("/Users/gary/Desktop/AGM"),
    Path("/Volumes/MyPassport/AGM"),
)


def resolve_project_path(path: str | Path) -> Path:
    """Resolve old absolute AGM paths to the current portable bundle layout."""
    raw = Path(path).expanduser()
    if not raw.is_absolute():
        return raw.resolve()
    if raw.exists():
        return raw.resolve()

    text = str(raw)
    for legacy_root in LEGACY_PROJECT_ROOTS:
        legacy = str(legacy_root)
        if not text.startswith(legacy + "/"):
            continue
        rel = raw.relative_to(legacy_root)
        parts = rel.parts
        if parts[:2] == ("agent_system_thinking", "runtime_v4"):
            return (RUNTIME_ROOT / Path(*parts[2:])).resolve()
        if parts[:1] == ("code",):
            return (CODE_ROOT / Path(*parts[1:])).resolve()
        if parts[:1] == ("dataset",):
            return (DATASET_ROOT / Path(*parts[1:])).resolve()
        if parts[:1] == ("runtime_v4_sessions",):
            return (PROJECT_ROOT / rel).resolve()
        if parts[:2] == ("agm-paper", "source_data"):
            return (CODE_ROOT / "source_data" / Path(*parts[2:])).resolve()
    return raw.resolve()
