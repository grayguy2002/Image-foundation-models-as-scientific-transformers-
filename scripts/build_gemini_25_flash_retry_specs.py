from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
import sys

from runtime_v4.core.io import read_json, write_json


ROOT = Path(__file__).resolve().parents[1]
COMPLETION_DIR = ROOT / "experiments" / "gemini_2_5_flash_completion"
OUT_DIR = ROOT / "experiments" / "gemini_2_5_flash_retry"

RETRY_SPECS = [
    ("ct_cvg_open_modeling", "ct_cvg_open_modeling.json", [75]),
    ("sleipner_open_timelapse", "sleipner_open_timelapse.json", [17]),
    ("fastmri_open_modeling", "fastmri_open_modeling.json", [8]),
    ("dl2sr_open_modeling", "dl2sr_open_modeling.json", [6]),
]


def main(argv: list[str] | None = None) -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, object]] = []
    for name, source_name, sample_indices in RETRY_SPECS:
        payload = deepcopy(read_json(COMPLETION_DIR / source_name))
        payload["sample_indices"] = sample_indices
        payload["limit"] = 0
        out_path = OUT_DIR / source_name
        write_json(out_path, payload)
        manifest.append(
            {
                "name": name,
                "source": str(COMPLETION_DIR / source_name),
                "output": str(out_path),
                "run_id": payload["run_id"],
                "sample_indices": sample_indices,
                "max_workers": payload.get("max_workers"),
            }
        )
    write_json(
        OUT_DIR / "manifest.json",
        {
            "schema": "runtime_v4.gemini_retry_manifest.v1",
            "active_run_count": len(manifest),
            "items": manifest,
        },
    )
    print(json.dumps({"output_dir": str(OUT_DIR), "items": manifest}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
