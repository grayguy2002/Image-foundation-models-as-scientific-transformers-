from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import statistics
import sys
from typing import Any

from runtime_v4.core.io import read_json, utc_now, write_json
from runtime_v4.reports.csv import write_csv
from runtime_v4.reviews.schema import REVIEW_DIMENSIONS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a paper-facing CT diagnostic evidence pack.")
    parser.add_argument("--run-glob", action="append", required=True, help="Glob matching locked CT run_result.json files.")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--title", default="CT Locked50 Scientific Modeling Fidelity Evidence Pack")
    return parser


def _glob_paths(pattern: str) -> list[Path]:
    if pattern.startswith("/"):
        return sorted(Path("/") .glob(pattern[1:]))
    return sorted(Path().glob(pattern))


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).expanduser().resolve().open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _float(row: dict[str, Any], key: str, default: float = float("nan")) -> float:
    try:
        return float(row[key])
    except Exception:
        return default


def _mean_int(rows: list[dict[str, Any]], key: str) -> float | str:
    values: list[int] = []
    for row in rows:
        try:
            values.append(int(row[key]))
        except Exception:
            continue
    return round(float(statistics.mean(values)), 4) if values else ""


def _format_float(value: Any, *, precision: int) -> str:
    try:
        return f"{float(value):.{precision}f}"
    except Exception:
        return ""


def _candidate_metric(metrics: list[dict[str, str]], *, index: str, candidate: str) -> dict[str, str]:
    for row in metrics:
        if row.get("index") == index and row.get("candidate") == candidate:
            return row
    return {}


def _copy_if_exists(src: str | Path, dst: str | Path) -> str:
    source = Path(src).expanduser().resolve()
    target = Path(dst).expanduser().resolve()
    if not source.is_file():
        return ""
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return str(target)


def _run_rows(run_result_path: Path, output_root: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, str]]]:
    run_result = read_json(run_result_path)
    run_root = Path(str(run_result["run_root"])).expanduser().resolve()
    experiment = read_json(run_root / "experiment.json")
    run_id = run_root.name
    candidate_name = str(run_result["candidate_name"])
    condition_source = str(experiment["condition_source"])
    prompt_family_id = str(experiment["prompt_family_id"])
    prompt_family = dict(experiment.get("prompt_family") or {})

    metrics = _read_csv(run_root / "posthoc_metrics" / "metrics_long.csv")
    drift_rows = _read_csv(run_root / "posthoc_metrics" / "condition_drift.csv")
    status_rows = _read_csv(run_root / "status.csv")
    review_summary_path = run_root / "llm_reviews" / "target_blind" / "review_summary.json"
    review_summary = read_json(review_summary_path) if review_summary_path.is_file() else {"rows": []}
    review_rows = list(review_summary.get("rows") or [])

    reviews_by_sample = {str(row.get("sample_id") or ""): row for row in review_rows}
    status_by_sample = {str(row.get("sample_id") or ""): row for row in status_rows}

    sample_rows: list[dict[str, Any]] = []
    for drift in drift_rows:
        index = str(drift.get("index") or "")
        sample_id = str(drift.get("sample_id") or "")
        condition = _candidate_metric(metrics, index=index, candidate=condition_source)
        domain = _candidate_metric(metrics, index=index, candidate="domain_cvgdiff")
        candidate = _candidate_metric(metrics, index=index, candidate=candidate_name)
        review = dict(reviews_by_sample.get(sample_id) or {})
        status = dict(status_by_sample.get(sample_id) or {})
        row: dict[str, Any] = {
            "run_id": run_id,
            "condition_source": condition_source,
            "prompt_family_id": prompt_family_id,
            "prompt_family": prompt_family.get("family") or "",
            "candidate_name": candidate_name,
            "index": int(index) if index else "",
            "sample_id": sample_id,
            "condition_rmse": _float(condition, "rmse"),
            "condition_ssim": _float(condition, "ssim"),
            "domain_cvgdiff_rmse": _float(domain, "rmse"),
            "domain_cvgdiff_ssim": _float(domain, "ssim"),
            "candidate_rmse": _float(candidate, "rmse"),
            "candidate_psnr": _float(candidate, "psnr"),
            "candidate_ssim": _float(candidate, "ssim"),
            "candidate_mean": _float(candidate, "mean"),
            "candidate_std": _float(candidate, "std"),
            "drift_rmse": _float(drift, "condition_rmse"),
            "drift_ssim": _float(drift, "condition_ssim"),
            "drift_mean_shift": _float(drift, "mean_shift"),
            "drift_p99_abs_diff": _float(drift, "p99_abs_diff"),
            "llm_condition_preservation": review.get("condition_preservation", ""),
            "llm_artifact_suppression": review.get("artifact_suppression", ""),
            "llm_over_enhancement_safe": review.get("over_enhancement_risk", ""),
            "llm_hallucination_safe": review.get("hallucination_risk", ""),
            "llm_scientific_usability": review.get("scientific_usability", ""),
            "review_path": review.get("review_path", ""),
            "condition_image": status.get("condition_image", ""),
            "candidate_image": status.get("candidate_image", ""),
        }
        sample_rows.append(row)

    candidate_summary = next(row for row in run_result["metrics_summary"] if row["candidate"] == candidate_name)
    condition_summary = next(row for row in run_result["metrics_summary"] if row["candidate"] == condition_source)
    drift_summary = run_result["condition_drift_summary"][0]
    aggregate: dict[str, Any] = {
        "run_id": run_id,
        "condition_source": condition_source,
        "prompt_family_id": prompt_family_id,
        "prompt_family": prompt_family.get("family") or "",
        "sample_count": len(sample_rows),
        "condition_mean_rmse": condition_summary.get("mean_rmse"),
        "condition_mean_ssim": condition_summary.get("mean_ssim"),
        "candidate_mean_rmse": candidate_summary.get("mean_rmse"),
        "candidate_mean_psnr": candidate_summary.get("mean_psnr"),
        "candidate_mean_ssim": candidate_summary.get("mean_ssim"),
        "drift_mean_rmse": drift_summary.get("mean_condition_rmse"),
        "drift_mean_ssim": drift_summary.get("mean_condition_ssim"),
        "drift_mean_shift": drift_summary.get("mean_mean_shift"),
        "drift_p99_abs_diff": drift_summary.get("mean_p99_abs_diff"),
        "sealed_valid": (run_result.get("sealed_contract_validation") or {}).get("valid"),
        "review_count": len(review_rows),
        "panel": _copy_if_exists(run_result.get("panel", ""), output_root / "figures" / f"{run_id}_panel_first_samples.png"),
        "run_summary": _copy_if_exists(run_result.get("metrics_markdown", ""), output_root / "run_summaries" / f"{run_id}_summary.md"),
        "run_root": str(run_root),
    }
    for dimension in REVIEW_DIMENSIONS:
        aggregate[f"mean_{dimension}"] = _mean_int(review_rows, dimension)
    return aggregate, sample_rows, status_rows


def _write_readme(path: Path, *, title: str, aggregate_rows: list[dict[str, Any]], sample_count: int) -> None:
    lines = [
        f"# {title}",
        "",
        "This evidence pack is generated from sealed target-blind CT diagnostic runs.",
        "It bundles aggregate metrics, per-sample metrics, target-blind LLM review scores, and first-sample panels.",
        "",
        "## Aggregate Table",
        "",
        "| Condition | Prompt | N | RMSE | SSIM | Drift RMSE | Drift SSIM | LLM Cond | LLM Enh-Safe | LLM Usability |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregate_rows:
        lines.append(
            "| {condition} | `{prompt}` | {n} | {rmse} | {ssim} | {drift_rmse} | {drift_ssim} | {llm_cond} | {llm_enh} | {llm_use} |".format(
                condition=row["condition_source"],
                prompt=row["prompt_family_id"],
                n=row["sample_count"],
                rmse=_format_float(row["candidate_mean_rmse"], precision=3),
                ssim=_format_float(row["candidate_mean_ssim"], precision=4),
                drift_rmse=_format_float(row["drift_mean_rmse"], precision=3),
                drift_ssim=_format_float(row["drift_mean_ssim"], precision=4),
                llm_cond=_format_float(row["mean_condition_preservation"], precision=2),
                llm_enh=_format_float(row["mean_over_enhancement_risk"], precision=2),
                llm_use=_format_float(row["mean_scientific_usability"], precision=2),
            )
        )
    lines.extend(
        [
            "",
            "## Files",
            "",
            f"- `aggregate_summary.csv/json`: one row per condition/prompt cell.",
            f"- `sample_metrics_reviews.csv`: {sample_count} sample-level rows with metrics, drift, review scores, and image paths.",
            "- `figures/`: copied first-sample diagnostic panels from each run.",
            "- `run_summaries/`: copied per-run metric summaries.",
            "- `representative_cases/`: posthoc selected typical, high-drift, best-RMSE, and SSIM/RMSE mismatch cases for failure analysis.",
            "- `framework_component_report.md/json`: diagnostic-axis report that maps the evidence pack to framework components.",
            "- `evidence_manifest.json`: source paths and generation metadata.",
            "",
            "## Interpretation Boundary",
            "",
            "This pack supports diagnostic analysis of condition faithfulness, reference fidelity, drift, and target-blind review behavior.",
            "It should not be used to claim that a foundation image model solves CT reconstruction or replaces clinical/domain expertise.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output_root = Path(args.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    run_paths: list[Path] = []
    for pattern in args.run_glob:
        run_paths.extend(path for path in _glob_paths(pattern) if path.name == "run_result.json")
    run_paths = sorted(set(path.resolve() for path in run_paths))

    aggregate_rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    for path in run_paths:
        aggregate, samples, _ = _run_rows(path, output_root)
        aggregate_rows.append(aggregate)
        sample_rows.extend(samples)

    aggregate_rows.sort(key=lambda row: (str(row["condition_source"]), str(row["prompt_family_id"])))
    sample_rows.sort(key=lambda row: (str(row["condition_source"]), str(row["prompt_family_id"]), int(row["index"])))
    write_csv(output_root / "aggregate_summary.csv", aggregate_rows)
    write_csv(output_root / "sample_metrics_reviews.csv", sample_rows)
    write_json(output_root / "aggregate_summary.json", {"schema": "runtime_v4.ct_evidence_aggregate.v1", "rows": aggregate_rows})
    manifest = {
        "schema": "runtime_v4.ct_evidence_pack.v1",
        "created_at_utc": utc_now(),
        "title": args.title,
        "run_result_paths": [str(path) for path in run_paths],
        "run_count": len(run_paths),
        "sample_row_count": len(sample_rows),
        "files": {
            "readme": str(output_root / "README.md"),
            "aggregate_csv": str(output_root / "aggregate_summary.csv"),
            "aggregate_json": str(output_root / "aggregate_summary.json"),
            "sample_csv": str(output_root / "sample_metrics_reviews.csv"),
        },
    }
    write_json(output_root / "evidence_manifest.json", manifest)
    _write_readme(output_root / "README.md", title=args.title, aggregate_rows=aggregate_rows, sample_count=len(sample_rows))
    print(json.dumps({"output_root": str(output_root), "run_count": len(run_paths), "sample_rows": len(sample_rows)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
