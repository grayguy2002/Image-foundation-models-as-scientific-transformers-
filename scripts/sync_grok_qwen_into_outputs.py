from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any


OUTPUT_ROOT = Path("/Users/gary/Desktop/AGM/outputs")

SOURCE_MODELS = [
    {
        "name": "grok_image",
        "column": "grok_image",
        "filename": "05_grok-4.2-image.png",
        "root": OUTPUT_ROOT / "grok_4_2_image_completion",
    },
    {
        "name": "qwen_image",
        "column": "qwen_image",
        "filename": "06_qwen-image-2.0-2026-03-03.png",
        "root": OUTPUT_ROOT / "qwen_image_2_0_2026_03_03_completion",
    },
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Merge grok/qwen candidate PNGs into the existing outputs/<case>/sample_* folders.")
    parser.add_argument("--output-root", default=str(OUTPUT_ROOT))
    parser.add_argument("--keep-source-roots", action="store_true")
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


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _sync_case(case_root: Path, sources: list[dict[str, Any]]) -> dict[str, Any]:
    rows = _read_csv(case_root / "manifest.csv")
    updated_rows: list[dict[str, Any]] = []
    for row in rows:
        sample_dir_name = row["sample_dir"]
        dest_sample_dir = case_root / sample_dir_name
        if not dest_sample_dir.is_dir():
            raise FileNotFoundError(dest_sample_dir)
        updated: dict[str, Any] = dict(row)
        for source in sources:
            src = Path(source["root"]) / case_root.name / sample_dir_name / "01_candidate.png"
            if not src.is_file():
                raise FileNotFoundError(src)
            dst = dest_sample_dir / str(source["filename"])
            shutil.copy2(src, dst)
            updated[str(source["column"])] = str(dst)
        updated_rows.append(updated)

    _write_csv(case_root / "manifest.csv", updated_rows)
    payload = _read_json(case_root / "manifest.json")
    payload["samples"] = updated_rows
    payload["n_images_per_sample"] = 7
    payload["n_images_total"] = len(updated_rows) * 7
    payload["models"] = [
        "GPT-image-2",
        "Gemini-2.5-Flash-Image",
        "Seedream-5.0",
        "Grok-4.2-Image",
        "Qwen-Image-2.0-2026-03-03",
    ]
    _write_json(case_root / "manifest.json", payload)
    return {"case": case_root.name, "n_samples": len(updated_rows), "n_images_total": len(updated_rows) * 7}


def _update_readme(output_root: Path) -> None:
    (output_root / "README.md").write_text(
        "\n".join(
            [
                "# AGM Outputs",
                "",
                "Folder contract:",
                "",
                "- `outputs/<task>/` for each task: `CT-CvG`, `CT-FBP`, `OpenFWI`, `Sleipner`, `fastMRI`, `DL2SR`, `BioSR`, `WorldStrat`.",
                "- `outputs/<task>/sample_XX_idxYYY/` for each sample in that task.",
                "- Inside each sample folder, images are ordered and named as:",
                "  - `00_condition.png`",
                "  - `01_gpt-image-2.png`",
                "  - `02_gemini-2.5-flash.png`",
                "  - `03_seedream-5.0.png`",
                "  - `04_target.png`",
                "  - `05_grok-4.2-image.png`",
                "  - `06_qwen-image-2.0-2026-03-03.png`",
                "",
                "Each task also has a `manifest.json` and `manifest.csv` for plotting or batching.",
                "",
            ]
        ),
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output_root = Path(args.output_root).expanduser().resolve()
    sources = [{**source, "root": output_root / Path(source["root"]).name} for source in SOURCE_MODELS]
    case_roots = sorted(
        path
        for path in output_root.iterdir()
        if path.is_dir() and (path / "manifest.csv").is_file() and path.name not in {Path(source["root"]).name for source in sources}
    )
    summaries = [_sync_case(case_root, sources) for case_root in case_roots]
    _update_readme(output_root)
    if not args.keep_source_roots:
        for source in sources:
            shutil.rmtree(Path(source["root"]))
    print(json.dumps({"output_root": str(output_root), "cases": summaries}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
