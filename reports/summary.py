from __future__ import annotations

from pathlib import Path
import math
from typing import Any


def _fmt(value: Any, digits: int = 4) -> str:
    try:
        number = float(value)
    except Exception:
        return "N/A"
    if not math.isfinite(number):
        return "N/A"
    return f"{number:.{digits}f}"


def write_markdown_summary(
    path: str | Path,
    *,
    run_id: str,
    task: str,
    backend_model: str,
    condition_source: str,
    prompt_family: Path,
    selected_count: int,
    metric_summary: list[dict[str, Any]],
    drift_summary: list[dict[str, Any]],
    panel_path: Path,
) -> Path:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Scientific Diagnostic Run",
        "",
        f"- Run id: `{run_id}`",
        f"- Task: `{task}`",
        f"- Backend: `{backend_model}`",
        f"- Condition source: `{condition_source}`",
        f"- Prompt family: `{prompt_family}`",
        f"- Selected samples: `{selected_count}`",
        "",
        "## Target Metrics",
        "",
        "| Candidate | Count | Mean RMSE | Mean PSNR | Mean SSIM | Mean | Std | P95 | P99 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in metric_summary:
        lines.append(
            f"| {row['candidate']} | {row['count']} | {_fmt(row['mean_rmse'])} | {_fmt(row['mean_psnr'])} | "
            f"{_fmt(row['mean_ssim'], 6)} | {_fmt(row['mean_mean'])} | {_fmt(row['mean_std'])} | "
            f"{_fmt(row['mean_p95'])} | {_fmt(row['mean_p99'])} |"
        )
    lines.extend(["", "## Condition Drift", "", "| Candidate | Count | Mean Cond RMSE | Mean Cond SSIM | Mean Shift | P99 Abs Diff |", "|---|---:|---:|---:|---:|---:|"])
    for row in drift_summary:
        lines.append(
            f"| {row['candidate']} | {row['count']} | {_fmt(row['mean_condition_rmse'])} | "
            f"{_fmt(row['mean_condition_ssim'], 6)} | {_fmt(row['mean_mean_shift'])} | {_fmt(row['mean_p99_abs_diff'])} |"
        )
    lines.extend(["", "## Files", "", f"- Panel: `{panel_path}`"])
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target
