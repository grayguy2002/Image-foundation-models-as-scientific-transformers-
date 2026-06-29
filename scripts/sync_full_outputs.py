from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any


SESSION_ROOT = Path("/Users/gary/Desktop/AGM/runtime_v4_sessions")
DIAGNOSTIC_ROOT = SESSION_ROOT / "diagnostic"
GEMINI_ROOT = SESSION_ROOT / "diagnostic_gemini25flashimage_smoke5"
SEEDREAM_ROOT = SESSION_ROOT / "diagnostic_seedream50_smoke5"
OUTPUT_ROOT = Path("/Users/gary/Desktop/AGM/outputs")

CT_ROOT = Path("/Users/gary/Desktop/AGM/dataset/AAPM16/ctm2d_benchmark_datasets/aapm16_test_18view_cvgdiff_default_v1")


CASE_SPECS: list[dict[str, Any]] = [
    {
        "case": "CT-CvG",
        "gpt_run": DIAGNOSTIC_ROOT / "ct_gpt_image2_cvg_body_window_open_modeling_v1_locked50",
        "gemini_run": GEMINI_ROOT / "ct_gemini25flashimage_cvg_body_window_open_modeling_v1_smoke5",
        "seedream_run": SEEDREAM_ROOT / "ct_seedream50_cvg_body_window_open_modeling_v1_smoke5",
        "target_kind": "ct",
    },
    {
        "case": "CT-FBP",
        "gpt_run": DIAGNOSTIC_ROOT / "ct_gpt_image2_fbp_body_window_open_modeling_v1_locked50",
        "gemini_run": GEMINI_ROOT / "ct_gemini25flashimage_fbp_body_window_open_modeling_v1_smoke5",
        "seedream_run": SEEDREAM_ROOT / "ct_seedream50_fbp_body_window_open_modeling_v1_smoke5",
        "target_kind": "ct",
    },
    {
        "case": "OpenFWI",
        "gpt_run": DIAGNOSTIC_ROOT / "openfwi_gpt_image2_seismic_gather_open_inversion_locked20",
        "gemini_run": GEMINI_ROOT / "openfwi_gemini25flashimage_seismic_gather_open_inversion_locked20_smoke5",
        "seedream_run": SEEDREAM_ROOT / "openfwi_seedream50_seismic_gather_open_inversion_locked20_smoke5",
        "target_kind": "openfwi",
    },
    {
        "case": "Sleipner",
        "gpt_run": DIAGNOSTIC_ROOT / "sleipner_gpt_image2_seismic_open_timelapse_locked20",
        "gemini_run": GEMINI_ROOT / "sleipner_gemini25flashimage_seismic_open_timelapse_locked20_smoke5",
        "seedream_run": SEEDREAM_ROOT / "sleipner_seedream50_seismic_open_timelapse_locked20_smoke5",
        "target_kind": "sleipner",
    },
    {
        "case": "WorldStrat",
        "gpt_run": DIAGNOSTIC_ROOT / "WorldStrat_gpt_image2_l2a_truecolor_png_open_modeling_v1_locked50",
        "gemini_run": GEMINI_ROOT / "WorldStrat_gemini25flashimage_l2a_truecolor_png_open_modeling_v1_smoke5",
        "seedream_run": SEEDREAM_ROOT / "WorldStrat_seedream50_l2a_truecolor_png_open_modeling_v1_smoke5",
        "target_kind": "worldstrat",
    },
    {
        "case": "fastMRI",
        "gpt_run": DIAGNOSTIC_ROOT / "fastMRI_knee_gpt_image2_undersampled_png_open_modeling_v1_locked50",
        "gemini_run": GEMINI_ROOT / "fastMRI_knee_gemini25flashimage_undersampled_png_open_modeling_v1_smoke5",
        "seedream_run": SEEDREAM_ROOT / "fastMRI_knee_seedream50_undersampled_png_open_modeling_v1_smoke5",
        "target_kind": "fastmri",
    },
    {
        "case": "DL2SR",
        "gpt_run": DIAGNOSTIC_ROOT / "DL2SR_gpt_image2_sr_input_png_open_modeling_v1_locked50",
        "gemini_run": GEMINI_ROOT / "DL2SR_gemini25flashimage_sr_input_png_open_modeling_v1_smoke5",
        "seedream_run": SEEDREAM_ROOT / "DL2SR_seedream50_sr_input_png_open_modeling_v1_smoke5",
        "target_kind": "dl2sr",
    },
    {
        "case": "BioSR",
        "gpt_run": DIAGNOSTIC_ROOT / "BioSR_gpt_image2_raw_maxproj_png_open_modeling_v1_locked50",
        "gemini_run": GEMINI_ROOT / "BioSR_gemini25flashimage_raw_maxproj_png_open_modeling_v1_smoke5",
        "seedream_run": SEEDREAM_ROOT / "BioSR_seedream50_raw_maxproj_png_open_modeling_v1_smoke5",
        "target_kind": "biosr",
    },
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sync full GPT/Gemini/Seedream samples into /Users/gary/Desktop/AGM/outputs.")
    parser.add_argument("--output-root", default=str(OUTPUT_ROOT))
    return parser


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"empty_rows:{path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _status_rows(run_root: Path) -> list[dict[str, str]]:
    rows = _read_csv(run_root / "status.csv")
    valid = [row for row in rows if row.get("status") in {"completed", "skipped_existing"}]
    valid.sort(key=lambda row: int(row["index"]))
    return valid


def _sample_dir(run_root: Path, index: int, sample_id: str) -> Path:
    matches = sorted((run_root / "samples").glob(f"{index:03d}_*"))
    if len(matches) == 1:
        return matches[0]
    matches = [path for path in matches if sample_id in path.name]
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(f"expected_one_sample_dir:{run_root}:{index}:{sample_id}:{len(matches)}")


def _candidate(run_root: Path, index: int, sample_id: str) -> Path:
    path = _sample_dir(run_root, index, sample_id) / "candidate.png"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _condition(row: dict[str, str]) -> Path:
    path = Path(row["condition_image"])
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _glob_single(root: Path, pattern: str) -> Path:
    matches = sorted(root.glob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected_one_match:{root}:{pattern}:{len(matches)}")
    return matches[0]


def _target(target_kind: str, index: int, sample_id: str) -> Path:
    if target_kind == "ct":
        return CT_ROOT / "targets" / "windowed_png_1024" / "window_3000_500" / f"{sample_id}.png"
    if target_kind == "openfwi":
        return _glob_single(
            Path("/Users/gary/Desktop/AGM/dataset/openfwi_velocity_100/runtime_v4_prepared/targets/velocity_rainbow_1024"),
            f"*{sample_id}*velocity_rainbow_1024.png",
        )
    if target_kind == "sleipner":
        return _glob_single(
            Path("/Users/gary/Desktop/AGM/dataset/ccs_sleipner/runtime_v4_prepared/targets/seismic_gray_1024"),
            f"{sample_id}_target_seismic_gray_1024.png",
        )
    if target_kind == "worldstrat":
        return Path("/Users/gary/Desktop/AGM/dataset/WorldStrat_50/targets/pansharpened_rgb_png") / f"{index:04d}.png"
    if target_kind == "fastmri":
        return Path("/Users/gary/Desktop/AGM/dataset/fastMRI_knee_50/targets/fully_sampled_png") / f"{index:04d}.png"
    if target_kind == "dl2sr":
        return Path("/Users/gary/Desktop/AGM/dataset/DL2SR_50/targets/sr_target_png") / f"{index:04d}.png"
    if target_kind == "biosr":
        return Path("/Users/gary/Desktop/AGM/dataset/BioSR_microtubules_50/targets/sim_gt_png") / f"{index:04d}.png"
    raise ValueError(f"unsupported_target_kind:{target_kind}")


def _copy(src: Path, dst: Path) -> None:
    if not src.is_file():
        raise FileNotFoundError(src)
    shutil.copy2(src, dst)


def _sync_case(spec: dict[str, Any], output_root: Path) -> dict[str, Any]:
    case = str(spec["case"])
    case_root = output_root / case
    case_root.mkdir(parents=True, exist_ok=True)
    for sample_dir in case_root.glob("sample_*"):
        if sample_dir.is_dir():
            shutil.rmtree(sample_dir)

    canonical_rows = _status_rows(Path(spec["seedream_run"]))
    gpt_rows = {int(row["index"]): row for row in _status_rows(Path(spec["gpt_run"]))}
    gemini_rows = {int(row["index"]): row for row in _status_rows(Path(spec["gemini_run"]))}

    manifest_rows: list[dict[str, Any]] = []
    for ordinal, row in enumerate(canonical_rows, start=1):
        index = int(row["index"])
        sample_id = row["sample_id"]
        if index not in gpt_rows or index not in gemini_rows:
            raise FileNotFoundError(f"missing_model_status:{case}:{index}:{sample_id}")

        sample_dir = case_root / f"sample_{ordinal:02d}_idx{index:03d}"
        sample_dir.mkdir(parents=True, exist_ok=True)
        files = {
            "condition_image": sample_dir / "00_condition.png",
            "gpt_image": sample_dir / "01_gpt-image-2.png",
            "gemini_image": sample_dir / "02_gemini-2.5-flash.png",
            "seedream_image": sample_dir / "03_seedream-5.0.png",
            "target_image": sample_dir / "04_target.png",
        }
        _copy(_condition(row), files["condition_image"])
        _copy(_candidate(Path(spec["gpt_run"]), index, sample_id), files["gpt_image"])
        _copy(_candidate(Path(spec["gemini_run"]), index, sample_id), files["gemini_image"])
        _copy(_candidate(Path(spec["seedream_run"]), index, sample_id), files["seedream_image"])
        _copy(_target(str(spec["target_kind"]), index, sample_id), files["target_image"])

        manifest_rows.append(
            {
                "sample_dir": sample_dir.name,
                "index": index,
                "sample_id": sample_id,
                "condition_image": str(files["condition_image"]),
                "gpt_image": str(files["gpt_image"]),
                "gemini_image": str(files["gemini_image"]),
                "seedream_image": str(files["seedream_image"]),
                "target_image": str(files["target_image"]),
            }
        )

    _write_csv(case_root / "manifest.csv", manifest_rows)
    _write_json(
        case_root / "manifest.json",
        {
            "task": case,
            "samples": manifest_rows,
            "n_samples": len(manifest_rows),
            "n_images_per_sample": 5,
            "n_images_total": len(manifest_rows) * 5,
            "models": ["GPT-image-2", "Gemini-2.5-Flash-Image", "Seedream-5.0"],
        },
    )
    return {"case": case, "n_samples": len(manifest_rows), "n_images_total": len(manifest_rows) * 5}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output_root = Path(args.output_root).expanduser().resolve()
    summaries = [_sync_case(spec, output_root) for spec in CASE_SPECS]
    print(json.dumps({"output_root": str(output_root), "cases": summaries}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
