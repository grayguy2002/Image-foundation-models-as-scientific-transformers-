from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any

from runtime_v4.core.io import utc_now, write_json
from runtime_v4.reports.csv import write_csv


COMPARISONS = [
    {
        "case": "ct_sparse_view",
        "name": "ct_cvg_copy_beats_open",
        "better": "ct::cvg_body_window::ct_copy_guard_v1",
        "worse": "ct::cvg_body_window::ct_open_modeling_v1",
        "metric": "normalized_modeling_gain",
        "direction": "higher_better",
    },
    {
        "case": "ct_sparse_view",
        "name": "ct_fbp_anti_beats_open",
        "better": "ct::fbp_body_window::ct_anti_enhancement_v1",
        "worse": "ct::fbp_body_window::ct_open_modeling_v1",
        "metric": "normalized_modeling_gain",
        "direction": "higher_better",
    },
    {
        "case": "ct_sparse_view",
        "name": "ct_fbp_faithful_beats_open",
        "better": "ct::fbp_body_window::ct_condition_faithful_v1",
        "worse": "ct::fbp_body_window::ct_open_modeling_v1",
        "metric": "normalized_modeling_gain",
        "direction": "higher_better",
    },
    {
        "case": "ct_sparse_view",
        "name": "ct_cvg_open_has_higher_risk_than_copy",
        "better": "ct::cvg_body_window::ct_open_modeling_v1",
        "worse": "ct::cvg_body_window::ct_copy_guard_v1",
        "metric": "unsupported_change_without_gain",
        "direction": "higher_risk",
    },
    {
        "case": "ct_sparse_view",
        "name": "ct_fbp_open_has_higher_risk_than_anti",
        "better": "ct::fbp_body_window::ct_open_modeling_v1",
        "worse": "ct::fbp_body_window::ct_anti_enhancement_v1",
        "metric": "unsupported_change_without_gain",
        "direction": "higher_risk",
    },
    {
        "case": "openfwi_velocity_inversion",
        "name": "fwi_conservative_beats_open_gain",
        "better": "openfwi::fwi_conservative_inversion_v1",
        "worse": "openfwi::fwi_open_inversion_v1",
        "metric": "normalized_modeling_gain",
        "direction": "higher_better",
    },
    {
        "case": "openfwi_velocity_inversion",
        "name": "fwi_open_has_higher_risk",
        "better": "openfwi::fwi_open_inversion_v1",
        "worse": "openfwi::fwi_conservative_inversion_v1",
        "metric": "unsupported_change_without_gain",
        "direction": "higher_risk",
    },
    {
        "case": "openfwi_velocity_inversion",
        "name": "fwi_conservative_beats_open_forward_binding",
        "better": "openfwi::fwi_conservative_inversion_v1",
        "worse": "openfwi::fwi_open_inversion_v1",
        "metric": "evidence_binding_score",
        "direction": "higher_better",
    },
    {
        "case": "sleipner_timelapse_forecast",
        "name": "sleipner_conservative_beats_open_gain",
        "better": "sleipner::sleipner_conservative_timelapse_v1",
        "worse": "sleipner::sleipner_open_timelapse_v1",
        "metric": "normalized_modeling_gain",
        "direction": "higher_better",
    },
    {
        "case": "sleipner_timelapse_forecast",
        "name": "sleipner_open_has_higher_risk",
        "better": "sleipner::sleipner_open_timelapse_v1",
        "worse": "sleipner::sleipner_conservative_timelapse_v1",
        "metric": "unsupported_change_without_gain",
        "direction": "higher_risk",
    },
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build sample-paired stability tests for candidate metrics.")
    parser.add_argument(
        "--sample-profile-root",
        default=str(Path(__file__).resolve().parents[1] / "evidence_packs" / "sample_metric_profiles_v1"),
    )
    parser.add_argument(
        "--output-root",
        default=str(Path(__file__).resolve().parents[1] / "evidence_packs" / "metric_stability_audit_v1"),
    )
    return parser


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


def _safe(value: float) -> float | str:
    return value if math.isfinite(value) else "N/A"


def _mean(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return float(statistics.mean(finite)) if finite else float("nan")


def _sample_key(row: dict[str, str]) -> tuple[str, str]:
    return (str(row.get("case", "")), str(row.get("index", "")))


def _run_comparison(rows: list[dict[str, str]], spec: dict[str, str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    better_rows = {
        _sample_key(row): row
        for row in rows
        if row.get("case") == spec["case"] and row.get("behavior_cell") == spec["better"]
    }
    worse_rows = {
        _sample_key(row): row
        for row in rows
        if row.get("case") == spec["case"] and row.get("behavior_cell") == spec["worse"]
    }
    paired_keys = sorted(set(better_rows) & set(worse_rows))
    pair_rows: list[dict[str, Any]] = []
    diffs: list[float] = []
    for key in paired_keys:
        better = _float(better_rows[key].get(spec["metric"]))
        worse = _float(worse_rows[key].get(spec["metric"]))
        if not math.isfinite(better) or not math.isfinite(worse):
            continue
        diff = better - worse
        passed = diff > 0
        diffs.append(diff)
        pair_rows.append(
            {
                "comparison": spec["name"],
                "case": spec["case"],
                "sample_key": "::".join(key),
                "sample_id": better_rows[key].get("sample_id", ""),
                "metric": spec["metric"],
                "direction": spec["direction"],
                "better_cell": spec["better"],
                "worse_cell": spec["worse"],
                "better_value": better,
                "worse_value": worse,
                "difference": diff,
                "passed": passed,
            }
        )
    summary = {
        "comparison": spec["name"],
        "case": spec["case"],
        "metric": spec["metric"],
        "direction": spec["direction"],
        "better_cell": spec["better"],
        "worse_cell": spec["worse"],
        "paired_count": len(pair_rows),
        "pass_count": sum(1 for row in pair_rows if row["passed"] is True),
        "pass_rate": _safe(_mean([1.0 if row["passed"] is True else 0.0 for row in pair_rows])),
        "mean_difference": _safe(_mean(diffs)),
        "median_difference": _safe(float(statistics.median(diffs)) if diffs else float("nan")),
    }
    return summary, pair_rows


def _rd_specs(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    delta_tags = sorted(
        {
            cell.split("::")[1]
            for cell in {str(row.get("behavior_cell", "")) for row in rows if row.get("case") == "reaction_diffusion_forecast"}
            if cell.startswith("reaction_diffusion::dt")
        },
        key=lambda item: int(item.replace("dt", "")),
    )
    specs: list[dict[str, str]] = []
    for tag in delta_tags:
        specs.extend(
            [
                {
                    "case": "reaction_diffusion_forecast",
                    "name": f"rd_{tag}_identity_beats_open_gain",
                    "better": f"reaction_diffusion::{tag}::rd_identity_copy_v1",
                    "worse": f"reaction_diffusion::{tag}::rd_open_forecast_v1",
                    "metric": "normalized_modeling_gain",
                    "direction": "higher_better",
                },
                {
                    "case": "reaction_diffusion_forecast",
                    "name": f"rd_{tag}_open_has_higher_risk_than_identity",
                    "better": f"reaction_diffusion::{tag}::rd_open_forecast_v1",
                    "worse": f"reaction_diffusion::{tag}::rd_identity_copy_v1",
                    "metric": "unsupported_change_without_gain",
                    "direction": "higher_risk",
                },
                {
                    "case": "reaction_diffusion_forecast",
                    "name": f"rd_{tag}_open_less_reference_opposed_than_identity",
                    "better": f"reaction_diffusion::{tag}::rd_open_forecast_v1",
                    "worse": f"reaction_diffusion::{tag}::rd_identity_copy_v1",
                    "metric": "correction_alignment",
                    "direction": "higher_better",
                },
            ]
        )
    return specs


def _merge_alignment(sample_rows: list[dict[str, str]], alignment_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    alignment_lookup = {
        (row.get("case", ""), row.get("behavior_cell", ""), row.get("index", "")): row.get("correction_alignment", "")
        for row in alignment_rows
    }
    merged: list[dict[str, str]] = []
    for row in sample_rows:
        out = dict(row)
        out["correction_alignment"] = alignment_lookup.get((row.get("case", ""), row.get("behavior_cell", ""), row.get("index", "")), "")
        merged.append(out)
    return merged


def _report(summary_rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Metric Stability Audit v1",
        "",
        "This audit checks whether expected behavior orderings hold at the paired-sample level, not only after behavior-cell averaging.",
        "",
        "| Comparison | Metric | Pairs | Pass rate | Mean difference |",
        "|---|---|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| `{row['comparison']}` | `{row['metric']}` | {row['paired_count']} | {row['pass_rate']} | {row['mean_difference']} |"
        )
    weak = [row for row in summary_rows if _float(row["pass_rate"]) < 0.75]
    lines.extend(
        [
            "",
            "## Reading",
            "",
            f"- Comparisons with pass rate below 0.75: {len(weak)}.",
            "- Sample-level pass rates identify which behavior claims are stable enough for Results and which should remain qualitative or appendix-level.",
            "- Reaction-diffusion alignment comparisons are intentionally separated from Modeling Gain: open forecasts can be less reference-opposed than identity while still failing gain.",
        ]
    )
    return "\n".join(lines) + "\n"


def build_metric_stability_audit(*, sample_profile_root: Path, output_root: Path) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    sample_rows = _read_csv(sample_profile_root / "sample_metric_profiles.csv")
    alignment_root = sample_profile_root.parent / "evidence_binding_alignment_v1"
    alignment_rows = _read_csv(alignment_root / "evidence_binding_alignment_rows.csv")
    rows = _merge_alignment(sample_rows, alignment_rows)
    specs = list(COMPARISONS)
    specs.extend(_rd_specs(rows))
    summary_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    for spec in specs:
        summary, pairs = _run_comparison(rows, spec)
        summary_rows.append(summary)
        pair_rows.extend(pairs)
    write_csv(output_root / "metric_stability_summary.csv", summary_rows)
    write_csv(output_root / "metric_stability_pairs.csv", pair_rows)
    (output_root / "README.md").write_text(_report(summary_rows), encoding="utf-8")
    payload = {
        "schema": "runtime_v4.metric_stability_audit.v1",
        "created_at_utc": utc_now(),
        "sample_profile_root": str(sample_profile_root),
        "output_root": str(output_root),
        "comparison_count": len(summary_rows),
        "paired_row_count": len(pair_rows),
        "files": {
            "summary": str(output_root / "metric_stability_summary.csv"),
            "pairs": str(output_root / "metric_stability_pairs.csv"),
            "report": str(output_root / "README.md"),
        },
    }
    write_json(output_root / "metric_stability_audit.json", payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = build_metric_stability_audit(
        sample_profile_root=Path(args.sample_profile_root).expanduser().resolve(),
        output_root=Path(args.output_root).expanduser().resolve(),
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
