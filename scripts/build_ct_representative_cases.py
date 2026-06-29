from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics
import sys
from typing import Any

import numpy as np

from runtime_v4.core.io import read_json, utc_now, write_json
from runtime_v4.reports.csv import write_csv
from runtime_v4.reports.panels import render_image_panel
from runtime_v4.tasks.ct_sparse_view.data import WINDOW_DIR, load_generated_grayscale


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Select and render representative CT diagnostic cases.")
    parser.add_argument("--evidence-pack", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-rows", type=int, default=12)
    return parser


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).expanduser().resolve().open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _float(row: dict[str, str], key: str) -> float:
    try:
        return float(row[key])
    except Exception:
        return float("nan")


def _finite(value: float) -> bool:
    return np.isfinite(value).item()


def _median_row(rows: list[dict[str, str]], key: str) -> dict[str, str]:
    values = sorted(_float(row, key) for row in rows if _finite(_float(row, key)))
    if not values:
        return rows[0]
    median = statistics.median(values)
    return min(rows, key=lambda row: abs(_float(row, key) - median))


def _max_row(rows: list[dict[str, str]], key: str) -> dict[str, str]:
    return max(rows, key=lambda row: _float(row, key))


def _min_row(rows: list[dict[str, str]], key: str) -> dict[str, str]:
    return min(rows, key=lambda row: _float(row, key))


def _select_cases(rows: list[dict[str, str]], max_rows: int) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault((row["condition_source"], row["prompt_family_id"]), []).append(row)

    selectors = [
        ("typical_drift", lambda group: _median_row(group, "drift_rmse")),
        ("high_drift", lambda group: _max_row(group, "drift_rmse")),
        ("best_target_rmse", lambda group: _min_row(group, "candidate_rmse")),
    ]
    for (condition_source, prompt_family_id), group in sorted(groups.items()):
        for label, selector in selectors:
            row = dict(selector(group))
            row["selection_label"] = label
            row["selection_reason"] = (
                f"{label} within {condition_source}/{prompt_family_id}; "
                "selected after sealed inference from metric/review CSV."
            )
            selected.append(row)

    # Add one targeted mismatch case if available: SSIM improves over condition
    # while RMSE worsens over condition.
    mismatch_candidates = []
    for row in rows:
        ssim_gain = _float(row, "candidate_ssim") - _float(row, "condition_ssim")
        rmse_worse = _float(row, "candidate_rmse") - _float(row, "condition_rmse")
        if ssim_gain > 0 and rmse_worse > 0:
            score = ssim_gain * rmse_worse
            mismatch_candidates.append((score, row, ssim_gain, rmse_worse))
    if mismatch_candidates:
        _, row, ssim_gain, rmse_worse = max(mismatch_candidates, key=lambda item: item[0])
        mismatch = dict(row)
        mismatch["selection_label"] = "ssim_rmse_mismatch"
        mismatch["selection_reason"] = (
            "candidate SSIM improves over condition while RMSE worsens; "
            f"ssim_gain={ssim_gain:.4f}, rmse_worse={rmse_worse:.3f}."
        )
        selected.append(mismatch)

    deduped: list[dict[str, Any]] = []
    seen: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in selected:
        key = (str(row["condition_source"]), str(row["prompt_family_id"]), str(row["sample_id"]))
        if key in seen:
            existing = seen[key]
            labels = str(existing["selection_label"]).split("+")
            if str(row["selection_label"]) not in labels:
                existing["selection_label"] = f"{existing['selection_label']}+{row['selection_label']}"
                existing["selection_reason"] = f"{existing['selection_reason']} {row['selection_reason']}"
            continue
        seen[key] = row
        deduped.append(row)
    return deduped[:max_rows]


def _dataset_root_by_run(evidence_pack: Path) -> dict[str, Path]:
    manifest = read_json(evidence_pack / "evidence_manifest.json")
    result: dict[str, Path] = {}
    for result_path in list(manifest.get("run_result_paths") or []):
        run_result = read_json(result_path)
        run_root = Path(str(run_result["run_root"])).expanduser().resolve()
        experiment = read_json(run_root / "experiment.json")
        result[run_root.name] = Path(str(experiment["dataset_root"])).expanduser().resolve()
    return result


def _panel_items(rows: list[dict[str, Any]], dataset_roots: dict[str, Path]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for row in rows:
        dataset_root = dataset_roots[str(row["run_id"])]
        sample_id = str(row["sample_id"])
        target = np.load(dataset_root / "targets" / "windowed_256" / WINDOW_DIR / f"{sample_id}.npy").astype(np.float32)
        condition = load_generated_grayscale(str(row["condition_image"]))
        candidate = load_generated_grayscale(str(row["candidate_image"]))
        items.append(
            {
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
        )
    return items


def _write_readme(path: Path, rows: list[dict[str, Any]], panel_path: Path) -> None:
    lines = [
        "# CT Representative Cases",
        "",
        "These cases are selected posthoc from the sealed locked50 evidence pack.",
        "They are for failure analysis and figure planning, not for retuning prompts.",
        "",
        f"- Panel: `{panel_path}`",
        f"- Case table: `{path.parent / 'representative_cases.csv'}`",
        "",
        "## Selected Cases",
        "",
        "| Label | Condition | Prompt | Index | RMSE | SSIM | Drift RMSE | LLM Cond | Reason |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| {label} | {condition} | `{prompt}` | {index} | {rmse:.3f} | {ssim:.4f} | {drift:.3f} | {llm} | {reason} |".format(
                label=row["selection_label"],
                condition=row["condition_source"],
                prompt=row["prompt_family_id"],
                index=int(row["index"]),
                rmse=float(row["candidate_rmse"]),
                ssim=float(row["candidate_ssim"]),
                drift=float(row["drift_rmse"]),
                llm=row.get("llm_condition_preservation", ""),
                reason=str(row["selection_reason"]).replace("|", "/"),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    evidence_pack = Path(args.evidence_pack).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = _read_csv(evidence_pack / "sample_metrics_reviews.csv")
    selected = _select_cases(rows, int(args.max_rows))
    dataset_roots = _dataset_root_by_run(evidence_pack)
    panel_path = output_dir / "representative_panel.png"
    render_image_panel(_panel_items(selected, dataset_roots), panel_path)
    write_csv(output_dir / "representative_cases.csv", selected)
    write_json(
        output_dir / "representative_cases.json",
        {
            "schema": "runtime_v4.ct_representative_cases.v1",
            "created_at_utc": utc_now(),
            "evidence_pack": str(evidence_pack),
            "panel": str(panel_path),
            "rows": selected,
        },
    )
    _write_readme(output_dir / "README.md", selected, panel_path)
    print(json.dumps({"output_dir": str(output_dir), "count": len(selected), "panel": str(panel_path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
