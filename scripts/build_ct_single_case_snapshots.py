from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

from runtime_v4.reports.panels import render_image_panel
from runtime_v4.tasks.ct_sparse_view.data import WINDOW_DIR, load_generated_grayscale
from runtime_v4.scripts.build_ct_representative_cases import _dataset_root_by_run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render single-sample CT snapshot strips from representative cases.")
    parser.add_argument("--evidence-pack", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-rows", type=int, default=0, help="Optional cap on the number of cases to render.")
    return parser


def _slug(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", text)
    return re.sub(r"_+", "_", text).strip("_")


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _build_item(row: dict[str, Any], dataset_root: Path) -> dict[str, Any]:
    sample_id = str(row["sample_id"])
    target = np.load(dataset_root / "targets" / "windowed_256" / WINDOW_DIR / f"{sample_id}.npy").astype(np.float32)
    condition = load_generated_grayscale(str(row["condition_image"]))
    candidate = load_generated_grayscale(str(row["candidate_image"]))
    return {
        "index": int(row["index"]),
        "target": target,
        "condition": condition,
        "candidate": candidate,
        "condition_rmse": float(row["condition_rmse"]),
        "condition_ssim": float(row["condition_ssim"]),
        "candidate_rmse": float(row["candidate_rmse"]),
        "candidate_ssim": float(row["candidate_ssim"]),
        "drift_rmse": float(row["drift_rmse"]),
        "mean_shift": float(row["drift_mean_shift"]),
    }


def _write_readme(output_dir: Path, rows: list[dict[str, Any]], snapshot_dir: Path) -> None:
    lines = [
        "# CT Single-Sample Snapshots",
        "",
        "These strips are rendered one case at a time from the sealed representative-case set.",
        "They are intended for figure planning and panel assembly, not for retuning prompts.",
        "",
        f"- Snapshot directory: `{snapshot_dir}`",
        "",
        "## Rendered Cases",
        "",
        "| Label | Condition | Prompt | Index | Snapshot |",
        "|---|---|---|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| {label} | {condition} | `{prompt}` | {index} | `{snapshot}` |".format(
                label=str(row["selection_label"]),
                condition=str(row["condition_source"]),
                prompt=str(row["prompt_family_id"]),
                index=int(row["index"]),
                snapshot=str(row["snapshot_path"]),
            )
        )
    (output_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    evidence_pack = Path(args.evidence_pack).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    snapshot_dir = output_dir / "single_snapshots"
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    payload = _load_json(evidence_pack / "representative_cases" / "representative_cases.json")
    rows = list(payload.get("rows") or [])
    if args.max_rows > 0:
        rows = rows[: int(args.max_rows)]

    dataset_roots = _dataset_root_by_run(evidence_pack)
    rendered_rows: list[dict[str, Any]] = []
    for order, row in enumerate(rows, start=1):
        run_id = str(row["run_id"])
        dataset_root = dataset_roots[run_id]
        item = _build_item(row, dataset_root)
        filename = f"{order:02d}_{_slug(str(row['selection_label']))}_{_slug(str(row['condition_source']))}_{_slug(str(row['prompt_family_id']))}_{int(row['index']):03d}.png"
        snapshot_path = snapshot_dir / filename
        render_image_panel([item], snapshot_path)
        rendered_rows.append(
            {
                "order": order,
                "selection_label": row["selection_label"],
                "condition_source": row["condition_source"],
                "prompt_family_id": row["prompt_family_id"],
                "index": row["index"],
                "sample_id": row["sample_id"],
                "snapshot_path": str(snapshot_path),
            }
        )

    with (output_dir / "single_snapshots.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rendered_rows[0].keys()) if rendered_rows else ["order"])
        writer.writeheader()
        writer.writerows(rendered_rows)
    (output_dir / "single_snapshots.json").write_text(json.dumps(rendered_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_readme(output_dir, rendered_rows, snapshot_dir)
    print(json.dumps({"output_dir": str(output_dir), "count": len(rendered_rows), "snapshot_dir": str(snapshot_dir)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
