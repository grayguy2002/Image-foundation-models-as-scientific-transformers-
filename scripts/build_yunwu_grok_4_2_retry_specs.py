from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from runtime_v4.core.io import read_json, write_json


COMPLETION_DIR = ROOT / "experiments" / "yunwu_grok_4_2_completion"
OUT_DIR = ROOT / "experiments" / "yunwu_grok_4_2_retry"

RETRY_SPECS = [
    {
        "name": "ct_cvg_open_modeling",
        "source": "ct_cvg_open_modeling.json",
        "sample_indices": [0, 171],
    },
    {
        "name": "fastmri_open_modeling",
        "source": "fastmri_open_modeling.json",
        "sample_indices": [6, 47],
    },
    {
        "name": "openfwi_open_inversion",
        "source": "openfwi_open_inversion.json",
        "sample_indices": [60, 90],
    },
    {
        "name": "biosr_open_modeling",
        "source": "biosr_open_modeling.json",
        "sample_indices": [1, 2],
    },
    {
        "name": "dl2sr_open_modeling",
        "source": "dl2sr_open_modeling.json",
        "sample_indices": [10, 37],
    },
    {
        "name": "worldstrat_open_modeling",
        "source": "worldstrat_open_modeling.json",
        "sample_indices": [20, 21, 22, 23, 24, 25, 26, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49],
        "max_workers": 2,
    },
]


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, object]] = []
    for item in RETRY_SPECS:
        payload = deepcopy(read_json(COMPLETION_DIR / item["source"]))
        payload["sample_indices"] = item["sample_indices"]
        payload["limit"] = 0
        if "max_workers" in item:
            payload["max_workers"] = item["max_workers"]
        out_path = OUT_DIR / item["source"]
        write_json(out_path, payload)
        manifest.append(
            {
                "name": item["name"],
                "source": str(COMPLETION_DIR / item["source"]),
                "output": str(out_path),
                "run_id": payload["run_id"],
                "sample_indices": item["sample_indices"],
                "max_workers": payload.get("max_workers"),
            }
        )
    write_json(
        OUT_DIR / "manifest.json",
        {
            "schema": "runtime_v4.yunwu_retry_manifest.v1",
            "active_run_count": len(manifest),
            "items": manifest,
        },
    )
    print(json.dumps({"output_dir": str(OUT_DIR), "items": manifest}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
