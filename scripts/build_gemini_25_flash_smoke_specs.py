from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
import sys

from runtime_v4.core.io import read_json, write_json


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
DEFAULT_BACKEND = ROOT / "backends" / "gemini_2_5_flash_image_tuzi.json"
DEFAULT_OUTPUT_ROOT = Path("/Users/gary/Desktop/AGM/runtime_v4_sessions/diagnostic_gemini25flashimage_smoke5")
DEFAULT_OUT_DIR = EXPERIMENTS / "gemini_2_5_flash_smoke5"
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
SKIPPED_CASES: list[dict[str, object]] = []


CASE_SPECS = [
    {
        "name": "ct_fbp_open_modeling",
        "template": EXPERIMENTS / "ct" / "locked50" / "ct_gpt_image2_fbp_body_window_open_modeling_v1_locked50.json",
        "run_id": "ct_gemini25flashimage_fbp_body_window_open_modeling_v1_smoke5",
        "sample_indices": None,
    },
    {
        "name": "ct_cvg_open_modeling",
        "template": EXPERIMENTS / "ct" / "locked50" / "ct_gpt_image2_cvg_body_window_open_modeling_v1_locked50.json",
        "run_id": "ct_gemini25flashimage_cvg_body_window_open_modeling_v1_smoke5",
        "sample_indices": None,
    },
    {
        "name": "openfwi_open_inversion",
        "template": EXPERIMENTS / "openfwi" / "openfwi_gpt_image2_seismic_gather_open_inversion_locked20.json",
        "run_id": "openfwi_gemini25flashimage_seismic_gather_open_inversion_locked20_smoke5",
        "sample_indices": [0, 1, 10, 11, 20],
    },
    {
        "name": "dl2sr_open_modeling",
        "template": EXPERIMENTS / "paired_reconstruction" / "DL2SR_gpt_image2_sr_input_png_open_modeling_v1_locked50.json",
        "run_id": "DL2SR_gemini25flashimage_sr_input_png_open_modeling_v1_smoke5",
        "sample_indices": [0, 1, 2, 3, 4],
    },
    {
        "name": "fastmri_open_modeling",
        "template": EXPERIMENTS / "paired_reconstruction" / "fastMRI_knee_gpt_image2_undersampled_png_open_modeling_v1_locked50.json",
        "run_id": "fastMRI_knee_gemini25flashimage_undersampled_png_open_modeling_v1_smoke5",
        "sample_indices": [0, 1, 2, 3, 4],
    },
    {
        "name": "biosr_open_modeling",
        "template": EXPERIMENTS / "paired_reconstruction" / "BioSR_gpt_image2_raw_maxproj_png_open_modeling_v1_locked50.json",
        "run_id": "BioSR_gemini25flashimage_raw_maxproj_png_open_modeling_v1_smoke5",
        "sample_indices": [0, 1, 2, 3, 4],
    },
    {
        "name": "worldstrat_open_modeling",
        "template": EXPERIMENTS / "paired_reconstruction" / "WorldStrat_gpt_image2_l2a_truecolor_png_open_modeling_v1_locked50.json",
        "run_id": "WorldStrat_gemini25flashimage_l2a_truecolor_png_open_modeling_v1_smoke5",
        "sample_indices": [0, 1, 2, 3, 4],
    },
    {
        "name": "sleipner_open_timelapse",
        "template": EXPERIMENTS / "sleipner" / "sleipner_gpt_image2_seismic_open_timelapse_locked20.json",
        "run_id": "sleipner_gemini25flashimage_seismic_open_timelapse_locked20_smoke5",
        "sample_indices": None,
    },
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build smoke specs for the Gemini 2.5 Flash benchmark.")
    parser.add_argument("--backend-config", default=str(DEFAULT_BACKEND))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    return parser


def _trim_sample_indices(
    payload: dict[str, object],
    sample_indices: list[int] | None,
    *,
    backend: Path,
    output_root: Path,
) -> dict[str, object]:
    payload = deepcopy(payload)
    payload["backend_config"] = str(backend)
    payload["output_root"] = str(output_root)
    payload["max_workers"] = 5
    payload["run_id"] = str(payload["run_id"]).replace("gpt_image2", "gemini25flashimage")
    description = str(payload.get("description") or "")
    if "gpt-image-2" in description:
        payload["description"] = description.replace("gpt-image-2", "gemini-2.5-flash-image")
    if sample_indices is not None:
        payload["sample_indices"] = sample_indices
        payload["limit"] = 0
    elif "sample_indices" in payload:
        payload["sample_indices"] = list(payload["sample_indices"])[:5]
        payload["limit"] = 0
    else:
        payload["limit"] = 5
    return payload


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    backend = Path(args.backend_config).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, object]] = []
    for spec in CASE_SPECS:
        payload = read_json(spec["template"])
        updated = _trim_sample_indices(payload, spec["sample_indices"], backend=backend, output_root=output_root)
        updated["run_id"] = spec["run_id"]
        out_path = out_dir / f"{spec['name']}.json"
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
        out_dir / "manifest.json",
        {
            "schema": "runtime_v4.gemini_smoke_manifest.v1",
            "benchmark_case_pool": BENCHMARK_CASE_POOL,
            "total_case_pool_size": len(BENCHMARK_CASE_POOL),
            "skipped_cases": SKIPPED_CASES,
            "active_run_count": len(manifest),
            "items": manifest,
        },
    )
    print(json.dumps({"output_dir": str(out_dir), "items": manifest}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
