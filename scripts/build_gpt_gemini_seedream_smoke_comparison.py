from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime_v4.core.io import utc_now, write_json
from runtime_v4.reports.csv import write_csv


SESSION_ROOT = Path("/Users/gary/Desktop/AGM/runtime_v4_sessions")
GPT_GEMINI_PACK = Path(__file__).resolve().parents[1] / "evidence_packs" / "gpt_gemini_smoke5_comparison_v1"
SEEDREAM_PACK = Path(__file__).resolve().parents[1] / "evidence_packs" / "seedream_50_smoke5_metrics_v1"
OUTPUT_ROOT = Path(__file__).resolve().parents[1] / "evidence_packs" / "gpt_gemini_seedream_smoke5_comparison_v1"

CASE_ORDER = [
    "CT-CvG",
    "CT-FBP",
    "RD",
    "OpenFWI",
    "Sleipner",
    "fastMRI",
    "DL2SR",
    "BioSR",
    "WorldStrat",
]

PANEL_SPECS = [
    ("CT-CvG", 0),
    ("CT-FBP", 0),
    ("OpenFWI", 0),
    ("Sleipner", 0),
    ("fastMRI", 0),
    ("DL2SR", 0),
    ("BioSR", 0),
    ("WorldStrat", 0),
]

MODEL_ORDER = ["GPT-image-2", "Gemini-2.5-Flash-Image", "Seedream-5.0"]
MODEL_LABELS = {
    "GPT-image-2": "GPT",
    "Gemini-2.5-Flash-Image": "Gemini",
    "Seedream-5.0": "Seedream",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build GPT/Gemini/Seedream matched smoke5 comparison panels.")
    parser.add_argument("--output-root", default=str(OUTPUT_ROOT))
    return parser


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _float(value: Any) -> float:
    try:
        out = float(value)
    except Exception:
        return float("nan")
    return out if math.isfinite(out) else float("nan")


def _fmt(value: Any, digits: int = 3) -> str:
    numeric = _float(value)
    return "-" if not math.isfinite(numeric) else f"{numeric:.{digits}f}"


def _font(size: int) -> ImageFont.ImageFont:
    for candidate in [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def _load_panel_image(path: str | Path, mode: str = "RGB") -> Image.Image:
    image = Image.open(path)
    if mode:
        image = image.convert(mode)
    return image


def _fit_image(
    image: Image.Image,
    size: int = 240,
    background: tuple[int, int, int] = (248, 248, 248),
) -> Image.Image:
    image = image.copy()
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), background)
    x = (size - image.width) // 2
    y = (size - image.height) // 2
    canvas.paste(image.convert("RGB"), (x, y))
    return canvas


def _draw_centered(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int],
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    x = xy[0] - (bbox[2] - bbox[0]) // 2
    draw.text((x, xy[1]), text, font=font, fill=fill)


def _sample_dir(run_root: Path, index: int, sample_id: str) -> Path:
    matches = sorted((run_root / "samples").glob(f"{index:03d}_*"))
    if len(matches) == 1:
        return matches[0]
    for match in matches:
        if sample_id and sample_id in match.name:
            return match
    raise FileNotFoundError(f"expected_one_sample_dir:{run_root}:{index}:{sample_id}:{len(matches)}")


def _case_to_run_dir(case: str) -> str:
    mapping = {
        "CT-CvG": "ct_seedream50_cvg_body_window_open_modeling_v1_smoke5",
        "CT-FBP": "ct_seedream50_fbp_body_window_open_modeling_v1_smoke5",
        "OpenFWI": "openfwi_seedream50_seismic_gather_open_inversion_locked20_smoke5",
        "Sleipner": "sleipner_seedream50_seismic_open_timelapse_locked20_smoke5",
        "fastMRI": "fastMRI_knee_seedream50_undersampled_png_open_modeling_v1_smoke5",
        "DL2SR": "DL2SR_seedream50_sr_input_png_open_modeling_v1_smoke5",
        "BioSR": "BioSR_seedream50_raw_maxproj_png_open_modeling_v1_smoke5",
        "WorldStrat": "WorldStrat_seedream50_l2a_truecolor_png_open_modeling_v1_smoke5",
    }
    if case not in mapping:
        raise KeyError(case)
    return mapping[case]


def _target_by_case_index(gpt_gemini_rows: list[dict[str, Any]]) -> dict[tuple[str, int], str]:
    out: dict[tuple[str, int], str] = {}
    for row in gpt_gemini_rows:
        case = str(row["case"])
        index = int(row["index"])
        out.setdefault((case, index), str(row["target_image"]))
    return out


def _load_gpt_gemini_rows() -> list[dict[str, Any]]:
    rows = _read_csv(GPT_GEMINI_PACK / "matched_sample_metrics.csv")
    out: list[dict[str, Any]] = []
    for row in rows:
        model = row["model"]
        if model not in {"GPT-image-2", "Gemini-2.5-Flash-Image"}:
            continue
        out.append(
            {
                "model": model,
                "case": row["case"],
                "index": int(row["index"]),
                "sample_id": row["sample_id"],
                "condition_image": row["condition_image"],
                "candidate_image": row["candidate_image"],
                "target_image": row["target_image"],
                "ssim_fidelity": _float(row["ssim_fidelity"]),
                "improvement": _float(row["improvement"]),
                "ssim_binding": _float(row["ssim_binding"]),
                "ssim_gap": _float(row["ssim_gap"]),
            }
        )
    return out


def _load_seedream_rows(target_map: dict[tuple[str, int], str]) -> list[dict[str, Any]]:
    rows = _read_csv(SEEDREAM_PACK / "seedream_sample_metrics.csv")
    out: list[dict[str, Any]] = []
    for row in rows:
        case = row["case"]
        if case == "RD":
            continue
        index = int(row["index"])
        run_dir = _case_to_run_dir(case)
        run_root = SESSION_ROOT / "diagnostic_seedream50_smoke5" / run_dir
        sample_id = row["sample_id"]
        sample_dir = _sample_dir(run_root, index, sample_id)
        condition_input = _read_json(sample_dir / "condition_input.json")
        condition_images = condition_input.get("condition_images") or []
        if not condition_images:
            raise FileNotFoundError(f"missing_condition_image:{sample_dir}")
        out.append(
            {
                "model": "Seedream-5.0",
                "case": case,
                "index": index,
                "sample_id": sample_id,
                "condition_image": str(condition_images[0]),
                "candidate_image": str(sample_dir / "candidate.png"),
                "target_image": target_map[(case, index)],
                "ssim_fidelity": _float(row["ssim_fidelity"]),
                "improvement": _float(row["improvement"]),
                "ssim_binding": _float(row["ssim_binding"]),
                "ssim_gap": _float(row["ssim_gap"]),
            }
        )
    return out


def _collect_rows() -> list[dict[str, Any]]:
    gpt_gemini_rows = _load_gpt_gemini_rows()
    target_map = _target_by_case_index(gpt_gemini_rows)
    seedream_rows = _load_seedream_rows(target_map)
    return gpt_gemini_rows + seedream_rows


def _row_lookup(rows: list[dict[str, Any]]) -> dict[tuple[str, str, int], dict[str, Any]]:
    return {(str(row["model"]), str(row["case"]), int(row["index"])): row for row in rows}


def _make_panel(rows: dict[tuple[str, str, int], dict[str, Any]], case: str, index: int, output_dir: Path) -> Path:
    gpt = rows[("GPT-image-2", case, index)]
    gemini = rows[("Gemini-2.5-Flash-Image", case, index)]
    seedream = rows[("Seedream-5.0", case, index)]
    sample_id = str(gpt["sample_id"])
    columns = [
        ("Condition", gpt["condition_image"], ""),
        (MODEL_LABELS["GPT-image-2"], gpt["candidate_image"], f"F={_fmt(gpt['ssim_fidelity'])}, I={_fmt(gpt['improvement'])}"),
        (MODEL_LABELS["Gemini-2.5-Flash-Image"], gemini["candidate_image"], f"F={_fmt(gemini['ssim_fidelity'])}, I={_fmt(gemini['improvement'])}"),
        (MODEL_LABELS["Seedream-5.0"], seedream["candidate_image"], f"F={_fmt(seedream['ssim_fidelity'])}, I={_fmt(seedream['improvement'])}"),
        ("Target", gpt["target_image"], ""),
    ]
    tile = 240
    header = 82
    label_h = 54
    pad = 18
    width = pad * 2 + tile * len(columns)
    height = header + tile + label_h + pad
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    title_font = _font(20)
    small_font = _font(14)
    draw.text((pad, 14), f"{case} sample {index:03d}", font=title_font, fill=(20, 20, 20))
    draw.text((pad, 42), sample_id[:110], font=small_font, fill=(70, 70, 70))
    for col, (label, path, sublabel) in enumerate(columns):
        x = pad + col * tile
        image = _fit_image(_load_panel_image(path), size=tile)
        canvas.paste(image, (x, header))
        _draw_centered(draw, (x + tile // 2, header + tile + 8), label, small_font, (20, 20, 20))
        if sublabel:
            _draw_centered(draw, (x + tile // 2, header + tile + 28), sublabel, small_font, (80, 80, 80))
    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / f"{case.lower().replace('-', '_')}_{index:03d}_triple.png"
    canvas.save(out)
    return out


def _make_overview(panel_paths: list[Path], output_root: Path) -> Path:
    panels = [Image.open(path).convert("RGB") for path in panel_paths]
    width = max(image.width for image in panels)
    height = sum(image.height for image in panels) + 18 * (len(panels) - 1)
    canvas = Image.new("RGB", (width, height), (245, 245, 245))
    y = 0
    for image in panels:
        canvas.paste(image, ((width - image.width) // 2, y))
        y += image.height + 18
    out = output_root / "sample_panels" / "overview_gpt_gemini_seedream.png"
    canvas.save(out)
    return out


def _markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("|" + "|".join("---" for _ in headers) + "|")
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _write_report(output_root: Path, panel_paths: list[Path]) -> None:
    rel_paths = [str(path.relative_to(output_root)) for path in panel_paths]
    lines = [
        "# GPT-image-2 vs Gemini-2.5-Flash-Image vs Seedream-5.0 Smoke5 Comparison",
        "",
        "Matched tri-model comparison on the same sample indices used by the smoke benchmarks. RD was not run in the Seedream round and remains `-` in the metrics tables.",
        "",
        "## Sample Panels",
        "",
        "Each panel shows `Condition | GPT | Gemini | Seedream | Target`.",
        "",
        *[f"- `{path}`" for path in rel_paths],
    ]
    (output_root / "comparison_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_summary(output_root: Path, panel_paths: list[Path], rows: list[dict[str, Any]]) -> None:
    active_cases = [case for case in CASE_ORDER if case != "RD"]
    summary_rows = []
    for case, index in PANEL_SPECS:
        for model in MODEL_ORDER:
            row = next(item for item in rows if item["model"] == model and item["case"] == case and int(item["index"]) == index)
            summary_rows.append(
                {
                    "model": model,
                    "case": case,
                    "index": index,
                    "sample_id": row["sample_id"],
                    "ssim_fidelity": row["ssim_fidelity"],
                    "improvement": row["improvement"],
                    "condition_image": row["condition_image"],
                    "candidate_image": row["candidate_image"],
                    "target_image": row["target_image"],
                }
            )
    write_csv(output_root / "tri_model_sample_metrics.csv", summary_rows)
    write_json(
        output_root / "comparison_summary.json",
        {
            "schema": "runtime_v4.gpt_gemini_seedream_smoke5_comparison.v1",
            "created_at_utc": utc_now(),
            "models": MODEL_ORDER,
            "active_cases": active_cases,
            "panel_specs": [{"case": case, "index": index} for case, index in PANEL_SPECS],
            "panels": [str(path) for path in panel_paths],
        },
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output_root = Path(args.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    rows = _collect_rows()
    row_lookup = _row_lookup(rows)
    panel_dir = output_root / "sample_panels"
    panel_paths = [_make_panel(row_lookup, case, index, panel_dir) for case, index in PANEL_SPECS]
    overview = _make_overview(panel_paths, output_root)
    panel_paths.append(overview)

    _write_summary(output_root, panel_paths, rows)
    _write_report(output_root, panel_paths)

    print(
        json.dumps(
            {
                "output_root": str(output_root),
                "panel_count": len(panel_paths),
                "overview": str(overview),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
