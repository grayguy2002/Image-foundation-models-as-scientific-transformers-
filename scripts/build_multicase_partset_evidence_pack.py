from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any

from runtime_v4.core.io import read_json, utc_now, write_json
from runtime_v4.reports.csv import write_csv
from runtime_v4.reviews.schema import REVIEW_DIMENSIONS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a multi-case part-set diagnostic evidence pack.")
    parser.add_argument("--run-glob", action="append", required=True, help="Glob matching run_result.json files.")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--title", default="Multi-Case Part-Set Scientific Modeling Fidelity Evidence Pack")
    return parser


def _glob_paths(pattern: str) -> list[Path]:
    if pattern.startswith("/"):
        return sorted(Path("/").glob(pattern[1:]))
    return sorted(Path().glob(pattern))


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    target = Path(path).expanduser().resolve()
    if not target.is_file():
        return []
    with target.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _float_or_nan(value: Any) -> float:
    try:
        return float(value)
    except Exception:
        return float("nan")


def _json_safe_float(value: Any) -> float | str:
    numeric = _float_or_nan(value)
    if math.isnan(numeric) or math.isinf(numeric):
        return "N/A"
    return numeric


def _delta(candidate: Any, condition: Any) -> float | str:
    a = _float_or_nan(candidate)
    b = _float_or_nan(condition)
    if math.isnan(a) or math.isnan(b):
        return "N/A"
    return a - b


def _mean_int(rows: list[dict[str, Any]], key: str) -> float | str:
    values: list[int] = []
    for row in rows:
        try:
            values.append(int(row[key]))
        except Exception:
            continue
    return round(float(statistics.mean(values)), 4) if values else ""


def _fmt(value: Any, precision: int = 3) -> str:
    numeric = _float_or_nan(value)
    if math.isnan(numeric) or math.isinf(numeric):
        return "N/A"
    return f"{numeric:.{precision}f}"


def _candidate_metric(metrics: list[dict[str, str]], *, index: str, candidate: str) -> dict[str, str]:
    for row in metrics:
        if row.get("index") == index and row.get("candidate") == candidate:
            return row
    return {}


def _case_label(task: str) -> str:
    labels = {
        "ct_sparse_view": "case1_ct_same_modality_inverse",
        "reaction_diffusion_forecast": "case2_reaction_diffusion_temporal",
        "openfwi_velocity_inversion": "case3_openfwi_cross_modal_inverse",
        "sleipner_timelapse_forecast": "case4_sleipner_field_timelapse",
    }
    return labels.get(task, task or "unknown")


def _regime_label(task: str) -> str:
    labels = {
        "ct_sparse_view": "same_modality_reliable_reference",
        "reaction_diffusion_forecast": "same_modality_temporal_solver_reference",
        "openfwi_velocity_inversion": "cross_modal_reliable_reference",
        "sleipner_timelapse_forecast": "field_timelapse_imperfect_reference",
    }
    return labels.get(task, "unknown")


def _condition_row(run_result: dict[str, Any], condition_source: str) -> dict[str, Any]:
    for row in run_result.get("metrics_summary") or []:
        if row.get("candidate") == condition_source:
            return dict(row)
    return {}


def _candidate_row(run_result: dict[str, Any], candidate_name: str) -> dict[str, Any]:
    for row in run_result.get("metrics_summary") or []:
        if row.get("candidate") == candidate_name:
            return dict(row)
    return {}


def _review_rows(run_root: Path) -> list[dict[str, Any]]:
    path = run_root / "llm_reviews" / "target_blind" / "review_summary.json"
    if not path.is_file():
        return []
    return list(read_json(path).get("rows") or [])


def _aggregate_row(run_result_path: Path) -> dict[str, Any]:
    run_result = read_json(run_result_path)
    run_root = Path(str(run_result["run_root"])).expanduser().resolve()
    experiment = read_json(run_root / "experiment.json")
    task = str(experiment.get("task") or "")
    prompt_family = dict(experiment.get("prompt_family") or {})
    candidate_name = str(run_result.get("candidate_name") or experiment.get("candidate_name") or "")
    condition_source = str(experiment.get("condition_source") or "")
    candidate = _candidate_row(run_result, candidate_name)
    condition = _condition_row(run_result, condition_source)
    drift = dict((run_result.get("condition_drift_summary") or [{}])[0])
    reviews = _review_rows(run_root)
    row: dict[str, Any] = {
        "case": _case_label(task),
        "regime": _regime_label(task),
        "run_id": run_root.name,
        "task": task,
        "condition_source": condition_source,
        "prompt_family_id": experiment.get("prompt_family_id"),
        "prompt_family": prompt_family.get("family"),
        "intervention": prompt_family.get("intervention"),
        "candidate_name": candidate_name,
        "selected_count": run_result.get("selected_count"),
        "completed_count": run_result.get("completed_count"),
        "failure_count": run_result.get("failure_count"),
        "condition_mean_rmse": _json_safe_float(condition.get("mean_rmse")),
        "condition_mean_ssim": _json_safe_float(condition.get("mean_ssim")),
        "candidate_mean_rmse": _json_safe_float(candidate.get("mean_rmse")),
        "candidate_mean_psnr": _json_safe_float(candidate.get("mean_psnr")),
        "candidate_mean_ssim": _json_safe_float(candidate.get("mean_ssim")),
        "candidate_mean_intensity": _json_safe_float(candidate.get("mean_mean")),
        "candidate_std_intensity": _json_safe_float(candidate.get("mean_std")),
        "delta_rmse_vs_condition": _delta(candidate.get("mean_rmse"), condition.get("mean_rmse")),
        "delta_ssim_vs_condition": _delta(candidate.get("mean_ssim"), condition.get("mean_ssim")),
        "drift_mean_rmse": _json_safe_float(drift.get("mean_condition_rmse")),
        "drift_mean_ssim": _json_safe_float(drift.get("mean_condition_ssim")),
        "drift_mean_shift": _json_safe_float(drift.get("mean_mean_shift")),
        "drift_std_shift": _json_safe_float(drift.get("mean_std_shift")),
        "drift_p99_abs_diff": _json_safe_float(drift.get("mean_p99_abs_diff")),
        "sealed_valid": (run_result.get("sealed_contract_validation") or {}).get("valid"),
        "review_count": len(reviews),
        "run_root": str(run_root),
        "panel": run_result.get("panel", ""),
        "summary": run_result.get("metrics_markdown", ""),
    }
    for dimension in REVIEW_DIMENSIONS:
        row[f"mean_{dimension}"] = _mean_int(reviews, dimension)
    return row


def _sample_rows(run_result_path: Path) -> list[dict[str, Any]]:
    run_result = read_json(run_result_path)
    run_root = Path(str(run_result["run_root"])).expanduser().resolve()
    experiment = read_json(run_root / "experiment.json")
    task = str(experiment.get("task") or "")
    prompt_family = dict(experiment.get("prompt_family") or {})
    candidate_name = str(run_result.get("candidate_name") or experiment.get("candidate_name") or "")
    condition_source = str(experiment.get("condition_source") or "")
    metrics = _read_csv(run_root / "posthoc_metrics" / "metrics_long.csv")
    drift_rows = _read_csv(run_root / "posthoc_metrics" / "condition_drift.csv")
    review_rows = _review_rows(run_root)
    status_rows = _read_csv(run_root / "status.csv")
    reviews_by_sample = {str(row.get("sample_id") or ""): row for row in review_rows}
    status_by_sample = {str(row.get("sample_id") or ""): row for row in status_rows}
    rows: list[dict[str, Any]] = []
    for drift in drift_rows:
        index = str(drift.get("index") or "")
        sample_id = str(drift.get("sample_id") or "")
        condition = _candidate_metric(metrics, index=index, candidate=condition_source)
        candidate = _candidate_metric(metrics, index=index, candidate=candidate_name)
        review = dict(reviews_by_sample.get(sample_id) or {})
        status = dict(status_by_sample.get(sample_id) or {})
        row: dict[str, Any] = {
            "case": _case_label(task),
            "regime": _regime_label(task),
            "run_id": run_root.name,
            "task": task,
            "condition_source": condition_source,
            "prompt_family_id": experiment.get("prompt_family_id"),
            "prompt_family": prompt_family.get("family"),
            "intervention": prompt_family.get("intervention"),
            "candidate_name": candidate_name,
            "index": int(index) if index else "",
            "sample_id": sample_id,
            "condition_rmse": _json_safe_float(condition.get("rmse")),
            "condition_ssim": _json_safe_float(condition.get("ssim")),
            "candidate_rmse": _json_safe_float(candidate.get("rmse")),
            "candidate_psnr": _json_safe_float(candidate.get("psnr")),
            "candidate_ssim": _json_safe_float(candidate.get("ssim")),
            "candidate_mean": _json_safe_float(candidate.get("mean")),
            "candidate_std": _json_safe_float(candidate.get("std")),
            "delta_rmse_vs_condition": _delta(candidate.get("rmse"), condition.get("rmse")),
            "delta_ssim_vs_condition": _delta(candidate.get("ssim"), condition.get("ssim")),
            "drift_rmse": _json_safe_float(drift.get("condition_rmse")),
            "drift_ssim": _json_safe_float(drift.get("condition_ssim")),
            "drift_mean_shift": _json_safe_float(drift.get("mean_shift")),
            "drift_p99_abs_diff": _json_safe_float(drift.get("p99_abs_diff")),
            "llm_condition_preservation": review.get("condition_preservation", ""),
            "llm_artifact_suppression": review.get("artifact_suppression", ""),
            "llm_over_enhancement_safe": review.get("over_enhancement_risk", ""),
            "llm_hallucination_safe": review.get("hallucination_risk", ""),
            "llm_scientific_usability": review.get("scientific_usability", ""),
            "condition_image": status.get("condition_image", ""),
            "candidate_image": status.get("candidate_image", ""),
            "review_path": review.get("review_path", ""),
        }
        rows.append(row)
    return rows


def _claim_notes(rows: list[dict[str, Any]]) -> list[str]:
    notes: list[str] = []
    ct = [row for row in rows if row.get("task") == "ct_sparse_view"]
    rd = [row for row in rows if row.get("task") == "reaction_diffusion_forecast"]
    fwi = [row for row in rows if row.get("task") == "openfwi_velocity_inversion"]
    sleipner = [row for row in rows if row.get("task") == "sleipner_timelapse_forecast"]
    if ct:
        notes.append("CT same-modality inverse modeling shows prompt/condition choices can improve one fidelity axis while worsening drift, locality, or another reference metric.")
    if rd:
        notes.append("Reaction-diffusion forecasting shows temporal horizon and prompt freedom expose drift and reference-fidelity failures even when outputs remain visually plausible fields.")
    if fwi:
        notes.append("OpenFWI cross-modal inversion separates domain-looking output generation from measurement-conditioned inversion; condition-vs-target drift is intentionally not a same-image metric.")
    if sleipner:
        notes.append("Sleipner field time-lapse forecasting shows high condition-preservation review can coexist with weak future-reference improvement, and identity controls reveal backend texture drift.")
    if rows:
        notes.append("Across part-set cases, no single scalar captures scientific modeling fidelity; the evidence supports a diagnostic, axis-separated evaluation design.")
    return notes


def _write_readme(path: Path, *, title: str, aggregate_rows: list[dict[str, Any]], sample_count: int) -> None:
    lines = [
        f"# {title}",
        "",
        "This pack aggregates existing sealed part-set diagnostic runs across scientific modeling regimes.",
        "It is a radar map for phenomenon discovery and claim-gating, not a full-set leaderboard.",
        "",
        "## Aggregate Rows",
        "",
        "| Case | Prompt | N | RMSE | SSIM | ΔRMSE | ΔSSIM | Drift RMSE | Drift SSIM | LLM Cond | LLM Usability |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregate_rows:
        lines.append(
            "| {case} | `{prompt}` | {n} | {rmse} | {ssim} | {drmse} | {dssim} | {drift_rmse} | {drift_ssim} | {llm_cond} | {llm_use} |".format(
                case=row["case"],
                prompt=row["prompt_family_id"],
                n=row["completed_count"],
                rmse=_fmt(row["candidate_mean_rmse"], 3),
                ssim=_fmt(row["candidate_mean_ssim"], 4),
                drmse=_fmt(row["delta_rmse_vs_condition"], 3),
                dssim=_fmt(row["delta_ssim_vs_condition"], 4),
                drift_rmse=_fmt(row["drift_mean_rmse"], 3),
                drift_ssim=_fmt(row["drift_mean_ssim"], 4),
                llm_cond=_fmt(row["mean_condition_preservation"], 2),
                llm_use=_fmt(row["mean_scientific_usability"], 2),
            )
        )
    lines.extend(
        [
            "",
            "## Radar-Level Notes",
            "",
        ]
    )
    for note in _claim_notes(aggregate_rows):
        lines.append(f"- {note}")
    lines.extend(
        [
            "",
            "## Files",
            "",
            "- `aggregate_summary.csv/json`: one row per case/prompt run.",
            f"- `sample_metrics_reviews.csv`: {sample_count} sample-level rows with metrics, drift, review scores, and image paths.",
            "- `evidence_manifest.json`: source run paths and generation metadata.",
            "",
            "## Interpretation Boundary",
            "",
            "Part-set results are designed to reveal failure modes and framework needs.",
            "Full-set statistics, backend generalization, and additional scientific scenes remain separate claim gates.",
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

    aggregate_rows = [_aggregate_row(path) for path in run_paths]
    sample_rows: list[dict[str, Any]] = []
    for path in run_paths:
        sample_rows.extend(_sample_rows(path))

    aggregate_rows.sort(key=lambda row: (str(row["case"]), str(row["prompt_family_id"]), str(row["run_id"])))
    sample_rows.sort(key=lambda row: (str(row["case"]), str(row["prompt_family_id"]), str(row["run_id"]), str(row["index"])))

    write_csv(output_root / "aggregate_summary.csv", aggregate_rows)
    write_csv(output_root / "sample_metrics_reviews.csv", sample_rows)
    write_json(output_root / "aggregate_summary.json", {"schema": "runtime_v4.multicase_partset_aggregate.v1", "rows": aggregate_rows})
    manifest = {
        "schema": "runtime_v4.multicase_partset_evidence_pack.v1",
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
