from __future__ import annotations

import argparse
import csv
import json
from copy import deepcopy
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from runtime_v4.core.io import read_json, write_json


EXPERIMENTS = ROOT / "experiments"
BACKEND = ROOT / "backends" / "yunwu_qwen_image_2_0_2026_03_03.json"
OUTPUT_ROOT = Path("/Users/gary/Desktop/AGM/runtime_v4_sessions/diagnostic_qwen_image_2_0_2026_03_03_yunwu_completion")
OUT_DIR = EXPERIMENTS / "qwen_image_2_0_2026_03_03_yunwu_completion"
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
        "run_id": "ct_qwen_image_2_0_2026_03_03_fbp_body_window_open_modeling_v1_completion",
    },
    {
        "name": "ct_cvg_open_modeling",
        "template": EXPERIMENTS / "ct" / "locked50" / "ct_gpt_image2_cvg_body_window_open_modeling_v1_locked50.json",
        "run_id": "ct_qwen_image_2_0_2026_03_03_cvg_body_window_open_modeling_v1_completion",
    },
    {
        "name": "openfwi_open_inversion",
        "template": EXPERIMENTS / "openfwi" / "openfwi_gpt_image2_seismic_gather_open_inversion_locked20.json",
        "run_id": "openfwi_qwen_image_2_0_2026_03_03_seismic_gather_open_inversion_locked20_completion",
    },
    {
        "name": "sleipner_open_timelapse",
        "template": EXPERIMENTS / "sleipner" / "sleipner_gpt_image2_seismic_open_timelapse_locked20.json",
        "run_id": "sleipner_qwen_image_2_0_2026_03_03_seismic_open_timelapse_locked20_completion",
    },
    {
        "name": "worldstrat_open_modeling",
        "template": EXPERIMENTS / "paired_reconstruction" / "WorldStrat_gpt_image2_l2a_truecolor_png_open_modeling_v1_locked50.json",
        "run_id": "WorldStrat_qwen_image_2_0_2026_03_03_l2a_truecolor_png_open_modeling_v1_completion",
    },
    {
        "name": "fastmri_open_modeling",
        "template": EXPERIMENTS / "paired_reconstruction" / "fastMRI_knee_gpt_image2_undersampled_png_open_modeling_v1_locked50.json",
        "run_id": "fastMRI_knee_qwen_image_2_0_2026_03_03_undersampled_png_open_modeling_v1_completion",
    },
    {
        "name": "dl2sr_open_modeling",
        "template": EXPERIMENTS / "paired_reconstruction" / "DL2SR_gpt_image2_sr_input_png_open_modeling_v1_locked50.json",
        "run_id": "DL2SR_qwen_image_2_0_2026_03_03_sr_input_png_open_modeling_v1_completion",
    },
    {
        "name": "biosr_open_modeling",
        "template": EXPERIMENTS / "paired_reconstruction" / "BioSR_gpt_image2_raw_maxproj_png_open_modeling_v1_locked50.json",
        "run_id": "BioSR_qwen_image_2_0_2026_03_03_raw_maxproj_png_open_modeling_v1_completion",
    },
]


def _prepare_payload(payload: dict[str, object]) -> dict[str, object]:
    payload = deepcopy(payload)
    payload["backend_config"] = str(BACKEND)
    payload["output_root"] = str(OUTPUT_ROOT)
    payload["max_workers"] = 5
    payload["run_id"] = str(payload["run_id"]).replace("gpt_image2", "qwen_image_2_0_2026_03_03")
    description = str(payload.get("description") or "")
    if "gpt-image-2" in description:
        payload["description"] = description.replace("gpt-image-2", "qwen-image-2.0-2026-03-03")
    return payload


def _dataset_indices(dataset_root: Path) -> list[int]:
    samples_csv = dataset_root / "metadata" / "samples.csv"
    with samples_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return list(range(len(rows)))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build qwen-image-2.0-2026-03-03 YUNWU benchmark completion specs.")
    parser.add_argument("--backend-config", default=str(BACKEND))
    parser.add_argument("--output-root", default=str(OUTPUT_ROOT))
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    backend = Path(args.backend_config).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, object]] = []
    for spec in CASE_SPECS:
        payload = read_json(spec["template"])
        updated = _prepare_payload(payload)
        updated["backend_config"] = str(backend)
        updated["output_root"] = str(output_root)
        updated["run_id"] = spec["run_id"]
        if not updated.get("sample_indices"):
            updated["sample_indices"] = _dataset_indices(Path(str(payload["dataset_root"])))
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
            "schema": "runtime_v4.qwen_completion_manifest.v1",
            "benchmark_case_pool": BENCHMARK_CASE_POOL,
            "total_case_pool_size": len(BENCHMARK_CASE_POOL),
            "active_run_count": len(manifest),
            "items": manifest,
        },
    )
    print(json.dumps({"output_dir": str(out_dir), "items": manifest}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
