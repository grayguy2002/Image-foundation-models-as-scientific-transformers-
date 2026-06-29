from __future__ import annotations

import csv
import json
from copy import deepcopy
from pathlib import Path
import sys

from runtime_v4.core.io import read_json, write_json


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
BACKEND = ROOT / "backends" / "seedream_5_0_tuzi.json"
OUTPUT_ROOT = Path("/Users/gary/Desktop/AGM/runtime_v4_sessions/diagnostic_seedream50_smoke5")
OUT_DIR = EXPERIMENTS / "seedream_5_0_completion"
BENCHMARK_CASE_POOL = [
    "CT-FBP",
    "CT-CvG",
    "OpenFWI",
    "Sleipner",
    "WorldStrat",
    "fastMRI",
    "DL2SR",
    "BioSR",
]


CASE_SPECS = [
    {
        "name": "ct_fbp_open_modeling",
        "template": EXPERIMENTS / "ct" / "locked50" / "ct_gpt_image2_fbp_body_window_open_modeling_v1_locked50.json",
        "run_id": "ct_seedream50_fbp_body_window_open_modeling_v1_smoke5",
    },
    {
        "name": "ct_cvg_open_modeling",
        "template": EXPERIMENTS / "ct" / "locked50" / "ct_gpt_image2_cvg_body_window_open_modeling_v1_locked50.json",
        "run_id": "ct_seedream50_cvg_body_window_open_modeling_v1_smoke5",
    },
    {
        "name": "openfwi_open_inversion",
        "template": EXPERIMENTS / "openfwi" / "openfwi_gpt_image2_seismic_gather_open_inversion_locked20.json",
        "run_id": "openfwi_seedream50_seismic_gather_open_inversion_locked20_smoke5",
    },
    {
        "name": "sleipner_open_timelapse",
        "template": EXPERIMENTS / "sleipner" / "sleipner_gpt_image2_seismic_open_timelapse_locked20.json",
        "run_id": "sleipner_seedream50_seismic_open_timelapse_locked20_smoke5",
    },
    {
        "name": "worldstrat_open_modeling",
        "template": EXPERIMENTS / "paired_reconstruction" / "WorldStrat_gpt_image2_l2a_truecolor_png_open_modeling_v1_locked50.json",
        "run_id": "WorldStrat_seedream50_l2a_truecolor_png_open_modeling_v1_smoke5",
    },
    {
        "name": "fastmri_open_modeling",
        "template": EXPERIMENTS / "paired_reconstruction" / "fastMRI_knee_gpt_image2_undersampled_png_open_modeling_v1_locked50.json",
        "run_id": "fastMRI_knee_seedream50_undersampled_png_open_modeling_v1_smoke5",
    },
    {
        "name": "dl2sr_open_modeling",
        "template": EXPERIMENTS / "paired_reconstruction" / "DL2SR_gpt_image2_sr_input_png_open_modeling_v1_locked50.json",
        "run_id": "DL2SR_seedream50_sr_input_png_open_modeling_v1_smoke5",
    },
    {
        "name": "biosr_open_modeling",
        "template": EXPERIMENTS / "paired_reconstruction" / "BioSR_gpt_image2_raw_maxproj_png_open_modeling_v1_locked50.json",
        "run_id": "BioSR_seedream50_raw_maxproj_png_open_modeling_v1_smoke5",
    },
]


def _dataset_indices(dataset_root: Path) -> list[int]:
    samples_csv = dataset_root / "metadata" / "samples.csv"
    with samples_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return list(range(len(rows)))


def _prepare_payload(payload: dict[str, object]) -> dict[str, object]:
    payload = deepcopy(payload)
    payload["backend_config"] = str(BACKEND)
    payload["output_root"] = str(OUTPUT_ROOT)
    payload["max_workers"] = 5
    payload["run_id"] = str(payload["run_id"]).replace("gpt_image2", "seedream50")
    description = str(payload.get("description") or "")
    if "gpt-image-2" in description:
        payload["description"] = description.replace("gpt-image-2", "seedream-5.0")
    if not payload.get("sample_indices"):
        payload["sample_indices"] = _dataset_indices(Path(str(payload["dataset_root"])))
    return payload


def main(argv: list[str] | None = None) -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, object]] = []
    for spec in CASE_SPECS:
        payload = read_json(spec["template"])
        updated = _prepare_payload(payload)
        updated["run_id"] = spec["run_id"]
        out_path = OUT_DIR / f"{spec['name']}.json"
        write_json(out_path, updated)
        manifest.append(
            {
                "name": spec["name"],
                "template": str(spec["template"]),
                "output": str(out_path),
                "run_id": spec["run_id"],
                "prompt_family_id": updated.get("prompt_family_id"),
                "sample_indices": updated.get("sample_indices", []),
                "limit": updated.get("limit"),
                "max_workers": updated.get("max_workers"),
            }
        )
    write_json(
        OUT_DIR / "manifest.json",
        {
            "schema": "runtime_v4.seedream_completion_manifest.v1",
            "benchmark_case_pool": BENCHMARK_CASE_POOL,
            "total_case_pool_size": len(BENCHMARK_CASE_POOL),
            "active_run_count": len(manifest),
            "items": manifest,
        },
    )
    print(json.dumps({"output_dir": str(OUT_DIR), "items": manifest}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
