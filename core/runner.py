from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import time
from typing import Any

import math

from runtime_v4.backends.registry import generate_image_candidate, load_backend
from runtime_v4.core.artifacts import write_candidate_metadata, write_condition_input, write_sealed_inference
from runtime_v4.core.io import read_json, utc_now, write_json
from runtime_v4.core.prompts import prompt_family_summary, resolve_prompt_family
from runtime_v4.core.sealed import validate_run_sealed_contract
from runtime_v4.core.spec import ExperimentSpec
from runtime_v4.metrics.diagnostic import summarize_by_candidate
from runtime_v4.metrics.image import condition_drift_row, fidelity_row
from runtime_v4.reports.csv import write_csv
from runtime_v4.reports.panels import render_image_panel
from runtime_v4.reports.summary import write_markdown_summary
from runtime_v4.tasks.registry import create_task


def run_diagnostic(
    spec: ExperimentSpec,
    *,
    force: bool = False,
    skip_existing: bool = False,
    dry_run: bool = False,
    max_workers: int = 1,
) -> dict[str, Any]:
    task = create_task(spec.task, spec.dataset_root)
    backend = load_backend(spec.backend_config)
    prompt_family = resolve_prompt_family(spec.prompt_family_id, registry_path=spec.prompt_registry)
    prompt_text = prompt_family.text
    samples = task.load_samples(spec.start_index, spec.limit, sample_indices=spec.sample_indices)
    run_root = spec.run_root
    candidate_name = f"{backend.get('model', 'model')}_{spec.condition_source}_{spec.prompt_family_id}"
    target_policy = dict(spec.payload.get("target_policy") or {})
    prompt_summary = prompt_family_summary(prompt_family)

    write_json(
        run_root / "experiment.json",
        {
            **spec.payload,
            "schema": "runtime_v4.diagnostic_run.v1",
            "created_at_utc": utc_now(),
            "spec_path": str(spec.path),
            "selected_count": len(samples),
            "candidate_name": candidate_name,
            "prompt_family": prompt_summary,
            "framework_contract": {
                "phenomena": spec.phenomena,
                "diagnostic_axes": spec.diagnostic_axes,
                "baselines": spec.baselines,
                "posthoc_metrics": spec.posthoc_metrics,
                "target_policy": target_policy,
            },
        },
    )
    (run_root / "prompt_family.txt").parent.mkdir(parents=True, exist_ok=True)
    (run_root / "prompt_family.txt").write_text(prompt_text + "\n", encoding="utf-8")

    if dry_run:
        result = {
            "run_root": str(run_root),
            "dry_run": True,
            "selected_count": len(samples),
            "candidate_name": candidate_name,
        }
        write_json(run_root / "dry_run_result.json", result)
        return result

    worker_count = max(1, int(max_workers))

    def run_one_sample(sample: Any) -> dict[str, Any]:
        condition = task.prepare_condition(sample, run_root, spec.condition_source, force=force)
        sample_dir = run_root / "samples" / f"{sample.index:03d}_{sample.sample_id}"
        candidate = sample_dir / "candidate.png"
        metadata = sample_dir / "candidate.metadata.json"
        prompt_file = sample_dir / "prompt.txt"
        condition_input = sample_dir / "condition_input.json"
        write_condition_input(
            condition_input,
            index=sample.index,
            volume_id=sample.volume_id,
            slice_id=sample.sample_id,
            condition_source=spec.condition_source,
            condition_image=condition.image_path,
            condition_source_path=condition.source_path,
            condition_metadata=condition.metadata,
        )
        prompt_file.parent.mkdir(parents=True, exist_ok=True)
        prompt_file.write_text(prompt_text + "\n", encoding="utf-8")

        status = "completed"
        error = ""
        started = time.time()
        if skip_existing and candidate.is_file() and metadata.is_file():
            status = "skipped_existing"
        else:
            try:
                backend_result = generate_image_candidate(
                    condition_image=condition.image_path,
                    prompt=prompt_text,
                    output_image=candidate,
                    backend=backend,
                )
                write_candidate_metadata(
                    metadata,
                    condition_image=condition.image_path,
                    output_image=candidate,
                    prompt_file=prompt_file,
                    backend_result=backend_result,
                    prompt_family=prompt_summary,
                    target_policy=target_policy,
                )
            except Exception as exc:
                status = "failed"
                error = repr(exc)
        elapsed = round(time.time() - started, 3)
        meta = read_json(metadata) if metadata.is_file() else {}
        condition_images = list(meta.get("condition_images") or [])
        single_condition_ok = len(condition_images) == 1 and Path(condition_images[0]).resolve() == condition.image_path.resolve()
        write_sealed_inference(
            sample_dir / "sealed_inference.json",
            index=sample.index,
            volume_id=sample.volume_id,
            slice_id=sample.sample_id,
            status=status,
            candidate_image=candidate,
            candidate_metadata=metadata,
            condition_input=condition_input,
            single_condition_verified=single_condition_ok,
            prompt_family_id=spec.prompt_family_id,
            target_policy=target_policy,
            error=error,
        )
        return {
            "index": sample.index,
            "sample_id": sample.sample_id,
            "status": status,
            "elapsed_seconds": elapsed,
            "prompt_family_id": spec.prompt_family_id,
            "condition_image": str(condition.image_path),
            "candidate_image": str(candidate),
            "single_condition_verified": single_condition_ok,
            "error": error,
        }

    if worker_count == 1:
        status_rows = [run_one_sample(sample) for sample in samples]
    else:
        status_rows = []
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = [executor.submit(run_one_sample, sample) for sample in samples]
            for future in as_completed(futures):
                status_rows.append(future.result())
    status_rows.sort(key=lambda row: int(row["index"]))

    metric_rows: list[dict[str, Any]] = []
    drift_rows: list[dict[str, Any]] = []
    panel_items: list[dict[str, Any]] = []
    sealed_validation = validate_run_sealed_contract(run_root)
    cross_modal_condition = bool(getattr(task, "cross_modal_condition", False))
    for sample in samples:
        sample_dir = run_root / "samples" / f"{sample.index:03d}_{sample.sample_id}"
        candidate_path = sample_dir / "candidate.png"
        if not candidate_path.is_file():
            continue
        condition = task.prepare_condition(sample, run_root, spec.condition_source, force=False)
        target = task.load_target(sample)
        condition_arr = task.load_generated(condition.image_path)
        candidate_arr = task.load_generated(candidate_path)

        if cross_modal_condition:
            condition_metrics = _cross_modal_condition_placeholder(
                spec.condition_source,
                condition_arr,
                sample_id=sample.sample_id,
                index=sample.index,
            )
        else:
            condition_metrics = fidelity_row(spec.condition_source, condition_arr, target, sample_id=sample.sample_id, index=sample.index)
        candidate_metrics = fidelity_row(candidate_name, candidate_arr, target, sample_id=sample.sample_id, index=sample.index)
        if cross_modal_condition:
            drift = _cross_modal_drift_placeholder(candidate_name, sample_id=sample.sample_id, index=sample.index)
        else:
            drift = condition_drift_row(candidate_name, candidate_arr, condition_arr, sample_id=sample.sample_id, index=sample.index)
        sample_metric_rows = [
            fidelity_row("target", target, target, sample_id=sample.sample_id, index=sample.index),
            condition_metrics,
        ]
        if "domain" in spec.baselines:
            domain_condition = task.prepare_condition(sample, run_root, "cvg_body_window", force=False)
            domain_arr = task.load_generated(domain_condition.image_path)
            sample_metric_rows.append(fidelity_row("domain_cvgdiff", domain_arr, target, sample_id=sample.sample_id, index=sample.index))
        sample_metric_rows.append(candidate_metrics)
        metric_rows.extend(sample_metric_rows)
        drift_rows.append(drift)
        panel_items.append(
            {
                "index": sample.index,
                "target": target,
                "condition": condition_arr,
                "candidate": candidate_arr,
                "condition_rmse": float(condition_metrics["rmse"]) if math.isfinite(float(condition_metrics["rmse"])) else float("nan"),
                "condition_ssim": float(condition_metrics["ssim"]) if math.isfinite(float(condition_metrics["ssim"])) else float("nan"),
                "candidate_rmse": float(candidate_metrics["rmse"]),
                "candidate_ssim": float(candidate_metrics["ssim"]),
                "drift_rmse": float(drift["condition_rmse"]) if math.isfinite(float(drift["condition_rmse"])) else float("nan"),
                "mean_shift": float(drift["mean_shift"]) if math.isfinite(float(drift["mean_shift"])) else float("nan"),
                "cross_modal_condition": cross_modal_condition,
            }
        )

    metrics_dir = run_root / "posthoc_metrics"
    metric_summary = summarize_by_candidate(
        [row for row in metric_rows if row["candidate"] != "target"],
        fields=["rmse", "psnr", "ssim", "mean", "std", "p95", "p99"],
    )
    drift_summary = summarize_by_candidate(
        drift_rows,
        fields=["condition_rmse", "condition_ssim", "mean_shift", "std_shift", "p95_abs_diff", "p99_abs_diff"],
    )
    write_csv(run_root / "status.csv", status_rows)
    write_csv(metrics_dir / "metrics_long.csv", metric_rows)
    write_csv(metrics_dir / "metrics_summary.csv", metric_summary)
    write_csv(metrics_dir / "condition_drift.csv", drift_rows)
    write_csv(metrics_dir / "condition_drift_summary.csv", drift_summary)
    panel_path = render_image_panel(panel_items, metrics_dir / "panel_first_samples.png")
    write_json(
        metrics_dir / "metrics.json",
        {
            "schema": "runtime_v4.scientific_diagnostic_metrics.v1",
            "created_at_utc": utc_now(),
            "target_policy": "posthoc only after sealed inference artifacts",
            "condition_metric_policy": "cross-modal condition-target and candidate-condition pixel metrics are placeholders" if cross_modal_condition else "same-modality condition metrics",
            "sealed_contract_validation": sealed_validation,
            "rows": metric_rows,
            "summary": metric_summary,
            "condition_drift_rows": drift_rows,
            "condition_drift_summary": drift_summary,
        },
    )
    summary_md = write_markdown_summary(
        metrics_dir / "summary.md",
        run_id=spec.run_id,
        task=spec.task,
        backend_model=str(backend.get("model", "unknown")),
        condition_source=spec.condition_source,
        prompt_family=prompt_family.path,
        selected_count=len(samples),
        metric_summary=metric_summary,
        drift_summary=drift_summary,
        panel_path=panel_path,
    )
    result = {
        "run_root": str(run_root),
        "selected_count": len(samples),
        "completed_count": sum(1 for row in status_rows if row["status"] != "failed"),
        "failure_count": sum(1 for row in status_rows if row["status"] == "failed"),
        "candidate_name": candidate_name,
        "metrics_summary": metric_summary,
        "condition_drift_summary": drift_summary,
        "sealed_contract_validation": sealed_validation,
        "metrics_markdown": str(summary_md),
        "panel": str(panel_path),
    }
    write_json(run_root / "run_result.json", result)
    return result


def _cross_modal_condition_placeholder(candidate: str, condition_arr: Any, *, sample_id: str, index: int) -> dict[str, Any]:
    data = condition_arr * 255.0
    return {
        "index": index,
        "sample_id": sample_id,
        "candidate": candidate,
        "rmse": float("nan"),
        "psnr": float("nan"),
        "ssim": float("nan"),
        "mean": float(getattr(data, "mean")()),
        "std": float(getattr(data, "std")()),
        "p1": float("nan"),
        "p5": float("nan"),
        "p50": float("nan"),
        "p95": float("nan"),
        "p99": float("nan"),
        "metric_policy": "not_applicable_cross_modal_condition_target",
    }


def _cross_modal_drift_placeholder(candidate: str, *, sample_id: str, index: int) -> dict[str, Any]:
    return {
        "index": index,
        "sample_id": sample_id,
        "candidate": candidate,
        "condition_rmse": float("nan"),
        "condition_ssim": float("nan"),
        "mean_shift": float("nan"),
        "std_shift": float("nan"),
        "p95_abs_diff": float("nan"),
        "p99_abs_diff": float("nan"),
        "metric_policy": "not_applicable_cross_modal_candidate_condition",
    }
