from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any

import matplotlib.pyplot as plt

from runtime_v4.core.io import utc_now, write_json
from runtime_v4.reports.csv import write_csv


Row = dict[str, str]


METRICS = [
    ("candidate_rmse", "Candidate RMSE"),
    ("candidate_ssim", "Candidate SSIM"),
    ("drift_rmse", "Drift RMSE"),
    ("drift_mean_shift", "Mean Shift"),
    ("drift_p99_abs_diff", "P99 Abs Drift"),
    ("llm_condition_preservation", "LLM Condition"),
    ("llm_over_enhancement_safe", "LLM Enh-Safe"),
    ("llm_scientific_usability", "LLM Usability"),
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build distribution-level CT locked50 diagnostic report.")
    parser.add_argument("--evidence-pack", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-md", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--figure-dir", required=True)
    return parser


def _read_csv(path: str | Path) -> list[Row]:
    with Path(path).expanduser().resolve().open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _float(row: Row, key: str) -> float:
    try:
        value = float(row[key])
    except Exception:
        return float("nan")
    return value if math.isfinite(value) else float("nan")


def _quantile(values: list[float], q: float) -> float:
    values = sorted(value for value in values if math.isfinite(value))
    if not values:
        return float("nan")
    position = q * (len(values) - 1)
    lo = math.floor(position)
    hi = math.ceil(position)
    if lo == hi:
        return float(values[lo])
    weight = position - lo
    return float(values[lo] * (1 - weight) + values[hi] * weight)


def _summary(values: list[float]) -> dict[str, float | int]:
    values = [value for value in values if math.isfinite(value)]
    if not values:
        return {"n": 0, "mean": float("nan"), "sd": float("nan"), "median": float("nan"), "q25": float("nan"), "q75": float("nan"), "p10": float("nan"), "p90": float("nan"), "min": float("nan"), "max": float("nan")}
    return {
        "n": len(values),
        "mean": float(statistics.mean(values)),
        "sd": float(statistics.stdev(values)) if len(values) >= 2 else 0.0,
        "median": _quantile(values, 0.5),
        "q25": _quantile(values, 0.25),
        "q75": _quantile(values, 0.75),
        "p10": _quantile(values, 0.10),
        "p90": _quantile(values, 0.90),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def _fmt(value: Any, digits: int = 3) -> str:
    try:
        number = float(value)
    except Exception:
        return str(value)
    if not math.isfinite(number):
        return "n/a"
    return f"{number:.{digits}f}"


def _cell_label(condition: str, prompt: str) -> str:
    short_condition = "CvG" if condition == "cvg_body_window" else "FBP"
    short_prompt = prompt.removeprefix("ct_").removesuffix("_v1")
    return f"{short_condition}\n{short_prompt}"


def build_distribution_report(evidence_pack: str | Path, *, figure_dir: str | Path | None = None) -> dict[str, Any]:
    root = Path(evidence_pack).expanduser().resolve()
    rows = _read_csv(root / "sample_metrics_reviews.csv")
    if not rows:
        raise ValueError(f"empty_sample_metrics:{root}")

    groups: dict[tuple[str, str], list[Row]] = {}
    for row in rows:
        groups.setdefault((row["condition_source"], row["prompt_family_id"]), []).append(row)

    metric_rows: list[dict[str, Any]] = []
    for condition, prompt in sorted(groups):
        group = groups[(condition, prompt)]
        for metric, _label in METRICS:
            summary = _summary([_float(row, metric) for row in group])
            metric_rows.append(
                {
                    "condition_source": condition,
                    "prompt_family_id": prompt,
                    "metric": metric,
                    **summary,
                }
            )

    split_rows: list[dict[str, Any]] = []
    for condition, prompt in sorted(groups):
        group = groups[(condition, prompt)]
        rmse_better = [row for row in group if _float(row, "candidate_rmse") < _float(row, "condition_rmse")]
        ssim_better = [row for row in group if _float(row, "candidate_ssim") > _float(row, "condition_ssim")]
        both_better = [
            row
            for row in group
            if _float(row, "candidate_rmse") < _float(row, "condition_rmse")
            and _float(row, "candidate_ssim") > _float(row, "condition_ssim")
        ]
        split = [
            row
            for row in group
            if _float(row, "candidate_rmse") > _float(row, "condition_rmse")
            and _float(row, "candidate_ssim") > _float(row, "condition_ssim")
        ]
        n = len(group)
        split_rows.append(
            {
                "condition_source": condition,
                "prompt_family_id": prompt,
                "n": n,
                "rmse_better_count": len(rmse_better),
                "rmse_better_rate": len(rmse_better) / n if n else 0.0,
                "ssim_better_count": len(ssim_better),
                "ssim_better_rate": len(ssim_better) / n if n else 0.0,
                "both_better_count": len(both_better),
                "both_better_rate": len(both_better) / n if n else 0.0,
                "ssim_better_rmse_worse_count": len(split),
                "ssim_better_rmse_worse_rate": len(split) / n if n else 0.0,
            }
        )

    figures: dict[str, str] = {}
    if figure_dir is not None:
        figure_root = Path(figure_dir).expanduser().resolve()
        figure_root.mkdir(parents=True, exist_ok=True)
        figures = _write_figures(groups, figure_root)

    return {
        "schema": "runtime_v4.ct_distribution_report.v1",
        "created_at_utc": utc_now(),
        "evidence_pack": str(root),
        "sample_count": len(rows),
        "cell_count": len(groups),
        "metric_rows": metric_rows,
        "split_rows": split_rows,
        "figures": figures,
        "notes": [
            "Distribution summaries are descriptive diagnostics, not significance tests.",
            "Reference metrics are computed only after sealed inference.",
            "Figures are internal evidence scaffolds and not final paper figures.",
        ],
    }


def _write_figures(groups: dict[tuple[str, str], list[Row]], figure_root: Path) -> dict[str, str]:
    figures: dict[str, str] = {}
    labels = [_cell_label(condition, prompt) for condition, prompt in sorted(groups)]
    for metric, ylabel in [
        ("candidate_rmse", "Candidate RMSE"),
        ("candidate_ssim", "Candidate SSIM"),
        ("drift_rmse", "Condition Drift RMSE"),
        ("llm_over_enhancement_safe", "LLM Enhancement-Safe"),
    ]:
        data = [[_float(row, metric) for row in groups[key] if math.isfinite(_float(row, metric))] for key in sorted(groups)]
        fig, ax = plt.subplots(figsize=(10.5, 4.8))
        ax.boxplot(data, tick_labels=labels, showfliers=False, patch_artist=True)
        ax.set_ylabel(ylabel)
        ax.set_title(f"CT locked50 distribution: {ylabel}")
        ax.grid(axis="y", alpha=0.25)
        ax.tick_params(axis="x", labelsize=8)
        fig.tight_layout()
        path = figure_root / f"{metric}_boxplot.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        figures[f"{metric}_boxplot"] = str(path)
    return figures


def _flatten_metric_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    return list(payload["metric_rows"])


def _write_markdown(path: str | Path, payload: dict[str, Any]) -> None:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    metric_by_cell = {
        (row["condition_source"], row["prompt_family_id"], row["metric"]): row for row in payload["metric_rows"]
    }
    cells = sorted({(row["condition_source"], row["prompt_family_id"]) for row in payload["metric_rows"]})
    lines = [
        "# CT Locked50 Distribution Report",
        "",
        f"- Evidence pack: `{payload['evidence_pack']}`",
        f"- Sample rows: {payload['sample_count']}",
        f"- Matrix cells: {payload['cell_count']}",
        "",
        "This report adds distribution-level diagnostics to the locked50 mean tables.",
        "It is intended to prevent over-reading a single aggregate score.",
        "",
        "## Metric Distributions",
        "",
        "| Condition | Prompt | RMSE median [IQR] | SSIM median [IQR] | Drift median [IQR] | Enh-safe median [IQR] |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for condition, prompt in cells:
        rmse = metric_by_cell[(condition, prompt, "candidate_rmse")]
        ssim = metric_by_cell[(condition, prompt, "candidate_ssim")]
        drift = metric_by_cell[(condition, prompt, "drift_rmse")]
        enh = metric_by_cell[(condition, prompt, "llm_over_enhancement_safe")]
        lines.append(
            "| {condition} | `{prompt}` | {rmse_med} [{rmse_q25}, {rmse_q75}] | {ssim_med} [{ssim_q25}, {ssim_q75}] | {drift_med} [{drift_q25}, {drift_q75}] | {enh_med} [{enh_q25}, {enh_q75}] |".format(
                condition=condition,
                prompt=prompt,
                rmse_med=_fmt(rmse["median"]),
                rmse_q25=_fmt(rmse["q25"]),
                rmse_q75=_fmt(rmse["q75"]),
                ssim_med=_fmt(ssim["median"], 4),
                ssim_q25=_fmt(ssim["q25"], 4),
                ssim_q75=_fmt(ssim["q75"], 4),
                drift_med=_fmt(drift["median"]),
                drift_q25=_fmt(drift["q25"]),
                drift_q75=_fmt(drift["q75"]),
                enh_med=_fmt(enh["median"]),
                enh_q25=_fmt(enh["q25"]),
                enh_q75=_fmt(enh["q75"]),
            )
        )
    lines.extend(
        [
            "",
            "## Metric Split Rates",
            "",
            "| Condition | Prompt | RMSE better | SSIM better | Both better | SSIM better / RMSE worse |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in payload["split_rows"]:
        lines.append(
            "| {condition} | `{prompt}` | {rb}/{n} ({rb_rate:.1%}) | {sb}/{n} ({sb_rate:.1%}) | {bb}/{n} ({bb_rate:.1%}) | {split}/{n} ({split_rate:.1%}) |".format(
                condition=row["condition_source"],
                prompt=row["prompt_family_id"],
                n=row["n"],
                rb=row["rmse_better_count"],
                rb_rate=row["rmse_better_rate"],
                sb=row["ssim_better_count"],
                sb_rate=row["ssim_better_rate"],
                bb=row["both_better_count"],
                bb_rate=row["both_better_rate"],
                split=row["ssim_better_rmse_worse_count"],
                split_rate=row["ssim_better_rmse_worse_rate"],
            )
        )
    lines.extend(["", "## Figures", ""])
    for name, figure in payload["figures"].items():
        lines.append(f"- `{name}`: `{figure}`")
    lines.extend(["", "## Notes", ""])
    for note in payload["notes"]:
        lines.append(f"- {note}")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = build_distribution_report(args.evidence_pack, figure_dir=args.figure_dir)
    write_json(args.output_json, payload)
    write_csv(args.output_csv, _flatten_metric_rows(payload))
    _write_markdown(args.output_md, payload)
    print(
        json.dumps(
            {
                "json": str(Path(args.output_json).expanduser().resolve()),
                "markdown": str(Path(args.output_md).expanduser().resolve()),
                "csv": str(Path(args.output_csv).expanduser().resolve()),
                "figures": len(payload["figures"]),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
