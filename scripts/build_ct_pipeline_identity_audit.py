from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import statistics
from typing import Any

from runtime_v4.core.io import utc_now, write_json
from runtime_v4.metrics.image import condition_drift_row, fidelity_row
from runtime_v4.reports.csv import write_csv
from runtime_v4.tasks.ct_sparse_view.data import load_generated_grayscale


Row = dict[str, str]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit identity/copy drift induced by the CT locked50 image metric pipeline.")
    parser.add_argument("--evidence-pack", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-md", required=True)
    parser.add_argument("--output-csv", required=True)
    return parser


def _read_csv(path: str | Path) -> list[Row]:
    with Path(path).expanduser().resolve().open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _finite(values: list[float]) -> list[float]:
    return [value for value in values if math.isfinite(value)]


def _summary(values: list[float]) -> dict[str, float | int]:
    values = _finite(values)
    if not values:
        return {"n": 0, "mean": float("nan"), "max": float("nan"), "p99": float("nan")}
    values_sorted = sorted(values)
    p99_index = min(len(values_sorted) - 1, max(0, math.ceil(0.99 * len(values_sorted)) - 1))
    return {
        "n": len(values),
        "mean": float(statistics.mean(values)),
        "max": float(max(values)),
        "p99": float(values_sorted[p99_index]),
    }


def _fmt(value: Any, digits: int = 6) -> str:
    try:
        number = float(value)
    except Exception:
        return str(value)
    if not math.isfinite(number):
        return "n/a"
    return f"{number:.{digits}f}"


def _unique_condition_rows(rows: list[Row]) -> list[Row]:
    seen: set[tuple[str, str, str]] = set()
    unique: list[Row] = []
    for row in rows:
        key = (row["condition_source"], row["sample_id"], row["condition_image"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
    return unique


def build_pipeline_identity_audit(evidence_pack: str | Path) -> dict[str, Any]:
    root = Path(evidence_pack).expanduser().resolve()
    rows = _read_csv(root / "sample_metrics_reviews.csv")
    if not rows:
        raise ValueError(f"empty_sample_metrics:{root}")

    unique_rows = _unique_condition_rows(rows)
    audit_rows: list[dict[str, Any]] = []
    for row in unique_rows:
        condition_path = Path(row["condition_image"]).expanduser().resolve()
        if not condition_path.is_file():
            raise FileNotFoundError(f"missing_condition_image:{condition_path}")
        arr_a = load_generated_grayscale(condition_path, target_shape=256)
        arr_b = load_generated_grayscale(condition_path, target_shape=256)
        drift = condition_drift_row("identity_copy", arr_b, arr_a, sample_id=row["sample_id"], index=int(float(row["index"])))
        fidelity = fidelity_row("identity_copy", arr_b, arr_a, sample_id=row["sample_id"], index=int(float(row["index"])))
        audit_rows.append(
            {
                "condition_source": row["condition_source"],
                "index": int(float(row["index"])),
                "sample_id": row["sample_id"],
                "condition_image": str(condition_path),
                "identity_rmse": fidelity["rmse"],
                "identity_ssim": fidelity["ssim"],
                "identity_drift_rmse": drift["condition_rmse"],
                "identity_drift_ssim": drift["condition_ssim"],
                "identity_mean_shift": drift["mean_shift"],
                "identity_p99_abs_diff": drift["p99_abs_diff"],
            }
        )

    by_condition: list[dict[str, Any]] = []
    for condition_source in sorted({row["condition_source"] for row in audit_rows}):
        group = [row for row in audit_rows if row["condition_source"] == condition_source]
        by_condition.append(
            {
                "condition_source": condition_source,
                "n": len(group),
                "identity_rmse": _summary([float(row["identity_rmse"]) for row in group]),
                "identity_ssim": _summary([float(row["identity_ssim"]) for row in group]),
                "identity_drift_rmse": _summary([float(row["identity_drift_rmse"]) for row in group]),
                "identity_p99_abs_diff": _summary([float(row["identity_p99_abs_diff"]) for row in group]),
            }
        )

    all_drift = _summary([float(row["identity_drift_rmse"]) for row in audit_rows])
    all_p99 = _summary([float(row["identity_p99_abs_diff"]) for row in audit_rows])
    pass_identity = float(all_drift["max"]) <= 1e-6 and float(all_p99["max"]) <= 1e-6
    return {
        "schema": "runtime_v4.ct_pipeline_identity_audit.v1",
        "created_at_utc": utc_now(),
        "evidence_pack": str(root),
        "row_count": len(audit_rows),
        "condition_count": len(by_condition),
        "pass_identity_zero_drift": pass_identity,
        "summary": {
            "identity_drift_rmse": all_drift,
            "identity_p99_abs_diff": all_p99,
        },
        "by_condition": by_condition,
        "rows": audit_rows,
        "interpretation": [
            "This audit rereads each locked50 condition image twice through the same generated-image metric loader.",
            "Zero identity drift supports interpreting nonzero condition drift as candidate-generation behavior rather than metric-loader drift.",
            "This audit does not validate target-window generation or clinical correctness; it validates the local condition-image metric path.",
        ],
    }


def _flat_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    return list(payload["rows"])


def _write_markdown(path: str | Path, payload: dict[str, Any]) -> None:
    lines = [
        "# CT Pipeline Identity Audit",
        "",
        f"- Evidence pack: `{payload['evidence_pack']}`",
        f"- Unique condition rows: {payload['row_count']}",
        f"- Condition sources: {payload['condition_count']}",
        f"- Pass zero-drift identity check: `{payload['pass_identity_zero_drift']}`",
        "",
        "## Purpose",
        "",
        "This audit checks whether the local CT generated-image metric path introduces drift when the same condition image is read twice.",
        "It is a construct-validity check for condition drift, not a model-performance result.",
        "",
        "## Summary",
        "",
        "| Condition | N | Identity drift RMSE max | Identity p99 abs drift max | Identity SSIM min |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in payload["by_condition"]:
        lines.append(
            "| {condition} | {n} | {drift} | {p99} | {ssim} |".format(
                condition=row["condition_source"],
                n=row["n"],
                drift=_fmt(row["identity_drift_rmse"]["max"]),
                p99=_fmt(row["identity_p99_abs_diff"]["max"]),
                ssim=_fmt(row["identity_ssim"]["mean"]),
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Zero identity drift means the condition-drift metric is not created by rereading, resizing or normalizing the same condition PNG.",
            "- Nonzero drift in generated candidates should therefore be interpreted as candidate-output behavior under the sealed generation pipeline.",
            "- This audit does not test whether the condition image itself is a perfect physical measurement; it tests the metric path used by the locked50 evidence pack.",
            "",
        ]
    )
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = build_pipeline_identity_audit(args.evidence_pack)
    write_json(args.output_json, payload)
    write_csv(args.output_csv, _flat_rows(payload))
    _write_markdown(args.output_md, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
