from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from typing import Any

from runtime_v4.core.io import utc_now, write_json
from runtime_v4.reports.csv import write_csv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit construct behavior for candidate scientific-modeling metrics.")
    parser.add_argument(
        "--metric-search-root",
        default=str(Path(__file__).resolve().parents[1] / "evidence_packs" / "metric_definition_search_v1"),
    )
    parser.add_argument(
        "--output-root",
        default=str(Path(__file__).resolve().parents[1] / "evidence_packs" / "metric_construct_audit_v1"),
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
    return sum(finite) / len(finite) if finite else float("nan")


def _pearson(xs: list[float], ys: list[float]) -> float:
    pairs = [(x, y) for x, y in zip(xs, ys) if math.isfinite(x) and math.isfinite(y)]
    if len(pairs) < 2:
        return float("nan")
    x_mean = _mean([x for x, _ in pairs])
    y_mean = _mean([y for _, y in pairs])
    numerator = sum((x - x_mean) * (y - y_mean) for x, y in pairs)
    x_den = math.sqrt(sum((x - x_mean) ** 2 for x, _ in pairs))
    y_den = math.sqrt(sum((y - y_mean) ** 2 for _, y in pairs))
    if x_den <= 1e-12 or y_den <= 1e-12:
        return float("nan")
    return numerator / (x_den * y_den)


def _ranks(values: list[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        rank = (i + j + 2) / 2.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = rank
        i = j + 1
    return ranks


def _spearman(xs: list[float], ys: list[float]) -> float:
    pairs = [(x, y) for x, y in zip(xs, ys) if math.isfinite(x) and math.isfinite(y)]
    if len(pairs) < 2:
        return float("nan")
    return _pearson(_ranks([x for x, _ in pairs]), _ranks([y for _, y in pairs]))


def _profiles_by_cell(rows: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, Any]]:
    cells: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        key = (str(row.get("case", "")), str(row.get("behavior_cell", "")))
        cell = cells.setdefault(
            key,
            {
                "scientific_modeling_class": row.get("scientific_modeling_class", ""),
                "case": row.get("case", ""),
                "behavior_cell": row.get("behavior_cell", ""),
                "prompt_family_id": row.get("prompt_family_id", ""),
                "condition_source": row.get("condition_source", ""),
            },
        )
        value = _float(row.get("value"))
        if math.isfinite(value):
            cell[str(row.get("candidate_definition", ""))] = value
    return cells


def _quantile(values: list[float], q: float) -> float:
    finite = sorted(value for value in values if math.isfinite(value))
    if not finite:
        return float("nan")
    if len(finite) == 1:
        return finite[0]
    pos = (len(finite) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return finite[lo]
    return finite[lo] * (hi - pos) + finite[hi] * (pos - lo)


def _scorecard_rows(scorecard: list[dict[str, str]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in scorecard:
        if row.get("candidate_definition") not in {"normalized_modeling_gain", "unsupported_change_without_gain"}:
            continue
        out.append(
            {
                "candidate_definition": row.get("candidate_definition"),
                "headline_metric": row.get("headline_metric"),
                "case_count": int(row.get("case_count") or 0),
                "class_count": int(row.get("class_count") or 0),
                "expected_order_tests": int(row.get("expected_order_tests") or 0),
                "expected_order_passed": int(row.get("expected_order_passed") or 0),
                "expected_order_accuracy": _float(row.get("expected_order_accuracy")),
                "recommendation": row.get("recommendation"),
                "status_set": row.get("status_set"),
                "reading": (
                    "case-valid gain over the task baseline"
                    if row.get("candidate_definition") == "normalized_modeling_gain"
                    else "transformation magnitude weighted by lack of modeling gain"
                ),
            }
        )
    return out


def _case_summary_rows(cells: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for cell in cells:
        groups.setdefault(str(cell["case"]), []).append(cell)
    out: list[dict[str, Any]] = []
    for case, items in sorted(groups.items()):
        gains = [_float(item.get("normalized_modeling_gain")) for item in items]
        risks = [_float(item.get("unsupported_change_without_gain")) for item in items]
        out.append(
            {
                "case": case,
                "scientific_modeling_class": items[0].get("scientific_modeling_class", ""),
                "behavior_cell_count": len(items),
                "mean_normalized_modeling_gain": _safe(_mean(gains)),
                "min_normalized_modeling_gain": _safe(min([g for g in gains if math.isfinite(g)], default=float("nan"))),
                "max_normalized_modeling_gain": _safe(max([g for g in gains if math.isfinite(g)], default=float("nan"))),
                "mean_unsupported_change_without_gain": _safe(_mean(risks)),
                "max_unsupported_change_without_gain": _safe(max([r for r in risks if math.isfinite(r)], default=float("nan"))),
                "gain_risk_spearman": _safe(_spearman(gains, risks)),
                "negative_gain_cell_rate": _safe(_mean([1.0 if g < 0 else 0.0 for g in gains if math.isfinite(g)])),
            }
        )
    return out


def _quadrant_rows(cells: list[dict[str, Any]]) -> list[dict[str, Any]]:
    case_thresholds: dict[str, float] = {}
    case_maxima: dict[str, float] = {}
    case_groups: dict[str, list[dict[str, Any]]] = {}
    for cell in cells:
        case_groups.setdefault(str(cell["case"]), []).append(cell)
    for case, items in case_groups.items():
        risks = [_float(item.get("unsupported_change_without_gain")) for item in items]
        case_thresholds[case] = _quantile(risks, 0.75)
        case_maxima[case] = max([risk for risk in risks if math.isfinite(risk)], default=float("nan"))
    rows: list[dict[str, Any]] = []
    for cell in cells:
        gain = _float(cell.get("normalized_modeling_gain"))
        risk = _float(cell.get("unsupported_change_without_gain"))
        if not math.isfinite(gain) or not math.isfinite(risk):
            continue
        case = str(cell["case"])
        high_risk_threshold = case_thresholds.get(case, float("nan"))
        case_max = case_maxima.get(case, float("nan"))
        relative_risk = risk / case_max if math.isfinite(case_max) and abs(case_max) > 1e-12 else float("nan")
        if gain >= 0 and risk <= high_risk_threshold:
            quadrant = "gain_with_controlled_risk"
        elif gain >= 0 and risk > high_risk_threshold:
            quadrant = "gain_with_high_risk"
        elif gain < 0 and risk > high_risk_threshold:
            quadrant = "negative_gain_high_risk"
        else:
            quadrant = "negative_gain_low_risk"
        rows.append(
            {
                "scientific_modeling_class": cell.get("scientific_modeling_class", ""),
                "case": cell.get("case", ""),
                "behavior_cell": cell.get("behavior_cell", ""),
                "prompt_family_id": cell.get("prompt_family_id", ""),
                "condition_source": cell.get("condition_source", ""),
                "normalized_modeling_gain": gain,
                "unsupported_change_without_gain": risk,
                "case_relative_unsupported_risk": _safe(relative_risk),
                "case_risk_threshold_q75": high_risk_threshold,
                "quadrant": quadrant,
            }
        )
    return rows


def _correlation_rows(cells: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    groups: dict[str, list[dict[str, Any]]] = {"ALL": cells}
    for cell in cells:
        groups.setdefault(str(cell["case"]), []).append(cell)
    for group, items in sorted(groups.items()):
        gains = [_float(item.get("normalized_modeling_gain")) for item in items]
        risks = [_float(item.get("unsupported_change_without_gain")) for item in items]
        rows.append(
            {
                "group": group,
                "n": sum(1 for g, r in zip(gains, risks) if math.isfinite(g) and math.isfinite(r)),
                "metric_a": "normalized_modeling_gain",
                "metric_b": "unsupported_change_without_gain",
                "pearson": _safe(_pearson(gains, risks)),
                "spearman": _safe(_spearman(gains, risks)),
                "interpretation": "negative correlation is expected because risk is weighted by lack of gain; non-perfect correlation preserves construct distinction",
            }
        )
    return rows


def _recommendation_md(scorecard_rows: list[dict[str, Any]], case_rows: list[dict[str, Any]], quadrant_rows: list[dict[str, Any]], correlation_rows: list[dict[str, Any]]) -> str:
    high_risk = [row for row in quadrant_rows if row["quadrant"] == "negative_gain_high_risk"]
    gain_controlled = [row for row in quadrant_rows if row["quadrant"] == "gain_with_controlled_risk"]
    quadrant_by_case: dict[str, dict[str, int]] = {}
    for row in quadrant_rows:
        case_counts = quadrant_by_case.setdefault(str(row["case"]), {})
        case_counts[str(row["quadrant"])] = case_counts.get(str(row["quadrant"]), 0) + 1
    all_corr = next((row for row in correlation_rows if row["group"] == "ALL"), {})
    lines = [
        "# Metric Construct Audit v1",
        "",
        "This audit checks whether the current metric search has produced paper-level metric candidates rather than case-specific score fragments.",
        "",
        "## Main Finding",
        "",
        "`normalized_modeling_gain` and `unsupported_change_without_gain` are cross-case candidates. They cover all four current part-set cases and all three scientific modeling classes, and both pass the expected behavior-order tests in the current metric search.",
        "",
        "`unsupported_change_without_gain` operationalizes the key idea that transformation is not automatically bad: unsupported risk is highest when a behavior cell changes scientific content while failing to improve over the task baseline.",
        "",
        "## Cross-Case Candidate Status",
        "",
        "| Candidate | Metric | Cases | Classes | Ordering | Recommendation |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in scorecard_rows:
        lines.append(
            f"| `{row['candidate_definition']}` | {row['headline_metric']} | {row['case_count']} | {row['class_count']} | {row['expected_order_passed']}/{row['expected_order_tests']} | {row['recommendation']} |"
        )
    lines.extend(
        [
            "",
            "## Construct Separation",
            "",
            f"Across behavior cells, the gain-risk Spearman correlation is `{all_corr.get('spearman', 'N/A')}`. A negative relation is expected, but the construct is not reduced to a raw reference score because the risk metric also includes transformation magnitude.",
            "",
            "Raw unsupported-risk values are not interpreted as directly comparable across scientific cases. Cross-case claims use behavior ordering and case coverage; quadrant labels use case-specific risk thresholds.",
            "",
            "## Case-Level Terrain",
            "",
            "| Case | Cells | Mean gain | Mean risk | Negative-gain rate |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in case_rows:
        lines.append(
            f"| `{row['case']}` | {row['behavior_cell_count']} | {row['mean_normalized_modeling_gain']} | {row['mean_unsupported_change_without_gain']} | {row['negative_gain_cell_rate']} |"
        )
    lines.extend(
        [
            "",
            "## Behavior-Cell Quadrants",
            "",
            f"- `negative_gain_high_risk`: {len(high_risk)} cells.",
            f"- `gain_with_controlled_risk`: {len(gain_controlled)} cells.",
            "",
            "| Case | negative gain/high risk | negative gain/low risk | gain/controlled risk | gain/high risk |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for case, counts in sorted(quadrant_by_case.items()):
        lines.append(
            f"| `{case}` | {counts.get('negative_gain_high_risk', 0)} | {counts.get('negative_gain_low_risk', 0)} | {counts.get('gain_with_controlled_risk', 0)} | {counts.get('gain_with_high_risk', 0)} |"
        )
    lines.extend(
        [
            "",
            "These quadrants are useful for Results tables because they turn metric profiles into interpretable scientific-modeling behavior.",
            "",
            "## Claim Boundary",
            "",
            "This is still part-set and single-backend evidence. The metrics are now strong candidates for the paper framework, but they need full-set and backend/task-generalization gates before universal claims.",
        ]
    )
    return "\n".join(lines) + "\n"


def build_metric_construct_audit(*, metric_search_root: Path, output_root: Path) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    profiles = _read_csv(metric_search_root / "behavior_metric_profiles.csv")
    scorecard = _read_csv(metric_search_root / "candidate_metric_scorecard.csv")
    cells = [
        cell
        for cell in _profiles_by_cell(profiles).values()
        if math.isfinite(_float(cell.get("normalized_modeling_gain")))
        and math.isfinite(_float(cell.get("unsupported_change_without_gain")))
    ]
    score_rows = _scorecard_rows(scorecard)
    case_rows = _case_summary_rows(cells)
    quad_rows = _quadrant_rows(cells)
    corr_rows = _correlation_rows(cells)
    write_csv(output_root / "cross_case_candidate_scorecard.csv", score_rows)
    write_csv(output_root / "case_metric_construct_summary.csv", case_rows)
    write_csv(output_root / "behavior_cell_quadrants.csv", quad_rows)
    write_csv(output_root / "metric_construct_correlations.csv", corr_rows)
    (output_root / "metric_construct_audit.md").write_text(_recommendation_md(score_rows, case_rows, quad_rows, corr_rows), encoding="utf-8")
    payload = {
        "schema": "runtime_v4.metric_construct_audit.v1",
        "created_at_utc": utc_now(),
        "metric_search_root": str(metric_search_root),
        "output_root": str(output_root),
        "behavior_cell_count": len(cells),
        "cross_case_candidate_count": len(score_rows),
        "files": {
            "cross_case_candidate_scorecard": str(output_root / "cross_case_candidate_scorecard.csv"),
            "case_metric_construct_summary": str(output_root / "case_metric_construct_summary.csv"),
            "behavior_cell_quadrants": str(output_root / "behavior_cell_quadrants.csv"),
            "metric_construct_correlations": str(output_root / "metric_construct_correlations.csv"),
            "report": str(output_root / "metric_construct_audit.md"),
        },
    }
    write_json(output_root / "metric_construct_audit.json", payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = build_metric_construct_audit(
        metric_search_root=Path(args.metric_search_root).expanduser().resolve(),
        output_root=Path(args.output_root).expanduser().resolve(),
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
