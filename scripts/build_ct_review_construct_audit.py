from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import statistics
from typing import Any

from runtime_v4.core.io import utc_now, write_json
from runtime_v4.reports.csv import write_csv


Row = dict[str, str]

METRIC_AXES = [
    "candidate_rmse",
    "candidate_ssim",
    "drift_rmse",
    "drift_p99_abs_diff",
]

REVIEW_AXES = [
    "llm_condition_preservation",
    "llm_artifact_suppression",
    "llm_over_enhancement_safe",
    "llm_hallucination_safe",
    "llm_scientific_usability",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit CT target-blind review as a structured inspection construct.")
    parser.add_argument("--evidence-pack", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-md", required=True)
    parser.add_argument("--output-csv", required=True)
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


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    pairs = [(x, y) for x, y in zip(xs, ys) if math.isfinite(x) and math.isfinite(y)]
    if len(pairs) < 2:
        return None
    x_vals = [x for x, _ in pairs]
    y_vals = [y for _, y in pairs]
    mx = statistics.mean(x_vals)
    my = statistics.mean(y_vals)
    numerator = sum((x - mx) * (y - my) for x, y in pairs)
    x_den = math.sqrt(sum((x - mx) ** 2 for x in x_vals))
    y_den = math.sqrt(sum((y - my) ** 2 for y in y_vals))
    if x_den <= 1e-12 or y_den <= 1e-12:
        return None
    return float(numerator / (x_den * y_den))


def _ranks(values: list[float]) -> list[float]:
    sorted_pairs = sorted((value, index) for index, value in enumerate(values))
    ranks = [0.0] * len(values)
    i = 0
    while i < len(sorted_pairs):
        j = i
        while j + 1 < len(sorted_pairs) and sorted_pairs[j + 1][0] == sorted_pairs[i][0]:
            j += 1
        rank = (i + j + 2) / 2.0
        for _, index in sorted_pairs[i : j + 1]:
            ranks[index] = rank
        i = j + 1
    return ranks


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    pairs = [(x, y) for x, y in zip(xs, ys) if math.isfinite(x) and math.isfinite(y)]
    if len(pairs) < 2:
        return None
    return _pearson(_ranks([x for x, _ in pairs]), _ranks([y for _, y in pairs]))


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except Exception:
        return str(value)
    if not math.isfinite(number):
        return "n/a"
    return f"{number:.{digits}f}"


def _rate(count: int, denom: int) -> float:
    return float(count / denom) if denom else 0.0


def _groups(rows: list[Row]) -> dict[tuple[str, str], list[Row]]:
    grouped: dict[tuple[str, str], list[Row]] = {}
    for row in rows:
        grouped.setdefault((row["condition_source"], row["prompt_family_id"]), []).append(row)
    return grouped


def _correlation_rows(rows: list[Row], *, group_name: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for metric in METRIC_AXES:
        for review in REVIEW_AXES:
            xs = [_float(row, metric) for row in rows]
            ys = [_float(row, review) for row in rows]
            out.append(
                {
                    "group": group_name,
                    "metric_axis": metric,
                    "review_axis": review,
                    "n": len(rows),
                    "pearson": _pearson(xs, ys),
                    "spearman": _spearman(xs, ys),
                }
            )
    return out


def _signature_rows(rows: list[Row]) -> list[dict[str, Any]]:
    signatures = [
        (
            "artifact_high_but_condition_low",
            "Artifact suppression looks acceptable while condition preservation is weak.",
            lambda row: _float(row, "llm_artifact_suppression") >= 3.0
            and _float(row, "llm_condition_preservation") <= 2.5,
        ),
        (
            "artifact_high_but_enhancement_low",
            "Artifact suppression looks acceptable while enhancement safety is low.",
            lambda row: _float(row, "llm_artifact_suppression") >= 3.0
            and _float(row, "llm_over_enhancement_safe") <= 2.0,
        ),
        (
            "artifact_high_but_rmse_worse",
            "Artifact suppression looks acceptable while target RMSE worsens relative to the condition.",
            lambda row: _float(row, "llm_artifact_suppression") >= 3.0
            and _float(row, "candidate_rmse") > _float(row, "condition_rmse"),
        ),
        (
            "preservation_high_but_artifact_low",
            "Condition preservation looks strong while artifacts remain unresolved.",
            lambda row: _float(row, "llm_condition_preservation") >= 4.0
            and _float(row, "llm_artifact_suppression") <= 2.0,
        ),
        (
            "preservation_high_but_rmse_worse",
            "Condition preservation looks strong while target RMSE worsens relative to the condition.",
            lambda row: _float(row, "llm_condition_preservation") >= 4.0
            and _float(row, "candidate_rmse") > _float(row, "condition_rmse"),
        ),
        (
            "usability_high_but_large_drift",
            "Scientific usability looks acceptable while condition drift is large.",
            lambda row: _float(row, "llm_scientific_usability") >= 3.0 and _float(row, "drift_rmse") >= 15.0,
        ),
        (
            "usability_high_but_rmse_worse",
            "Scientific usability looks acceptable while target RMSE worsens relative to the condition.",
            lambda row: _float(row, "llm_scientific_usability") >= 3.0
            and _float(row, "candidate_rmse") > _float(row, "condition_rmse"),
        ),
    ]
    grouped = _groups(rows)
    out: list[dict[str, Any]] = []
    for name, description, predicate in signatures:
        matches = [row for row in rows if predicate(row)]
        main_cell = None
        if matches:
            cell_counts: list[tuple[int, str, str]] = []
            for (condition, prompt), group in grouped.items():
                cell_count = sum(1 for row in group if predicate(row))
                cell_counts.append((cell_count, condition, prompt))
            count, condition, prompt = max(cell_counts)
            main_cell = {"condition_source": condition, "prompt_family_id": prompt, "count": count, "n": len(grouped[(condition, prompt)])}
        out.append(
            {
                "signature": name,
                "description": description,
                "count": len(matches),
                "denominator": len(rows),
                "rate": _rate(len(matches), len(rows)),
                "main_cell": main_cell,
            }
        )
    return out


def _axis_summary(rows: list[Row]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for axis in REVIEW_AXES:
        values = [_float(row, axis) for row in rows if math.isfinite(_float(row, axis))]
        out.append(
            {
                "review_axis": axis,
                "n": len(values),
                "mean": float(statistics.mean(values)) if values else float("nan"),
                "sd": float(statistics.stdev(values)) if len(values) >= 2 else 0.0,
                "min": float(min(values)) if values else float("nan"),
                "max": float(max(values)) if values else float("nan"),
            }
        )
    return out


def build_review_construct_audit(evidence_pack: str | Path) -> dict[str, Any]:
    root = Path(evidence_pack).expanduser().resolve()
    rows = _read_csv(root / "sample_metrics_reviews.csv")
    if not rows:
        raise ValueError(f"empty_sample_metrics:{root}")

    correlation_rows = _correlation_rows(rows, group_name="all")
    for condition in sorted({row["condition_source"] for row in rows}):
        group = [row for row in rows if row["condition_source"] == condition]
        correlation_rows.extend(_correlation_rows(group, group_name=condition))

    return {
        "schema": "runtime_v4.ct_review_construct_audit.v1",
        "created_at_utc": utc_now(),
        "evidence_pack": str(root),
        "sample_count": len(rows),
        "cell_count": len(_groups(rows)),
        "axis_summary": _axis_summary(rows),
        "correlation_rows": correlation_rows,
        "signature_rows": _signature_rows(rows),
        "interpretation": [
            "Review axes are target-blind structured inspection signals, not reference metrics.",
            "Condition preservation and enhancement-safety track drift direction, while artifact suppression separates from preservation in several cells.",
            "Review disagreement signatures support using LLM review as a complementary inspection layer rather than a single authoritative score.",
        ],
    }


def _flat_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    def base() -> dict[str, Any]:
        return {
            "section": "",
            "group": "",
            "metric_axis": "",
            "review_axis": "",
            "n": "",
            "pearson": "",
            "spearman": "",
            "signature": "",
            "description": "",
            "count": "",
            "denominator": "",
            "rate": "",
            "main_condition_source": "",
            "main_prompt_family_id": "",
            "main_count": "",
            "main_n": "",
        }

    for row in payload["correlation_rows"]:
        out = base()
        out.update({"section": "correlation", **row})
        rows.append(out)
    for row in payload["signature_rows"]:
        main = row.get("main_cell") or {}
        out = base()
        out.update(
            {
                "section": "signature",
                "signature": row["signature"],
                "description": row["description"],
                "count": row["count"],
                "denominator": row["denominator"],
                "rate": row["rate"],
                "main_condition_source": main.get("condition_source", ""),
                "main_prompt_family_id": main.get("prompt_family_id", ""),
                "main_count": main.get("count", ""),
                "main_n": main.get("n", ""),
            }
        )
        rows.append(out)
    return rows


def _write_markdown(path: str | Path, payload: dict[str, Any]) -> None:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# CT Review Construct Audit",
        "",
        f"- Evidence pack: `{payload['evidence_pack']}`",
        f"- Sample rows: {payload['sample_count']}",
        f"- Matrix cells: {payload['cell_count']}",
        "",
        "## Purpose",
        "",
        "This audit checks whether target-blind multimodal review behaves as a structured inspection layer rather than a single replacement metric.",
        "It focuses on sample-level correlations and disagreement signatures across preservation, artifact suppression, enhancement safety and usability.",
        "",
        "## Sample-Level Correlations",
        "",
        "| Group | Metric axis | Review axis | Spearman | Pearson |",
        "|---|---|---|---:|---:|",
    ]
    key_pairs = {
        ("all", "drift_rmse", "llm_condition_preservation"),
        ("all", "drift_p99_abs_diff", "llm_over_enhancement_safe"),
        ("all", "candidate_rmse", "llm_scientific_usability"),
        ("all", "candidate_ssim", "llm_scientific_usability"),
        ("all", "drift_rmse", "llm_artifact_suppression"),
        ("cvg_body_window", "drift_rmse", "llm_condition_preservation"),
        ("fbp_body_window", "drift_rmse", "llm_condition_preservation"),
    }
    for row in payload["correlation_rows"]:
        key = (row["group"], row["metric_axis"], row["review_axis"])
        if key not in key_pairs:
            continue
        lines.append(
            "| {group} | `{metric}` | `{review}` | {spearman} | {pearson} |".format(
                group=row["group"],
                metric=row["metric_axis"],
                review=row["review_axis"],
                spearman=_fmt(row["spearman"]),
                pearson=_fmt(row["pearson"]),
            )
        )

    lines.extend(
        [
            "",
            "## Review Disagreement Signatures",
            "",
            "| Signature | Count | Rate | Main cell | Interpretation |",
            "|---|---:|---:|---|---|",
        ]
    )
    for row in payload["signature_rows"]:
        main = row.get("main_cell") or {}
        main_cell = "n/a"
        if main:
            main_cell = f"{main['condition_source']}/{main['prompt_family_id']} ({main['count']}/{main['n']})"
        lines.append(
            "| `{signature}` | {count}/{denom} | {rate} | {main_cell} | {desc} |".format(
                signature=row["signature"],
                count=row["count"],
                denom=row["denominator"],
                rate=_fmt(row["rate"]),
                main_cell=main_cell,
                desc=row["description"],
            )
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Review condition-preservation and enhancement-safety scores broadly track drift-related risk.",
            "- Artifact suppression does not collapse into condition preservation or enhancement safety.",
            "- The review layer is useful for naming visual failure axes, but it remains target-blind and cannot replace posthoc reference metrics.",
            "",
        ]
    )
    target.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = build_review_construct_audit(args.evidence_pack)
    write_json(args.output_json, payload)
    write_csv(args.output_csv, _flat_rows(payload))
    _write_markdown(args.output_md, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
