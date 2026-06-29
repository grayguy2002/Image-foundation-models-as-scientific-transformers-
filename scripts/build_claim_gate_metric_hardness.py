from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import random
import statistics
import sys
from typing import Any

_RUNTIME_PARENT = Path(__file__).resolve().parents[2]
if str(_RUNTIME_PARENT) not in sys.path:
    sys.path.insert(0, str(_RUNTIME_PARENT))

from runtime_v4.core.io import utc_now, write_json
from runtime_v4.reports.csv import write_csv


METRICS = [
    "normalized_modeling_gain",
    "evidence_binding_score",
    "unsupported_change_without_gain",
    "reference_error",
    "transformation_magnitude",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build claim-gated metric hardness audit tables.")
    parser.add_argument(
        "--evidence-root",
        default=str(Path(__file__).resolve().parents[1] / "evidence_packs"),
        help="runtime_v4 evidence_packs root.",
    )
    parser.add_argument(
        "--output-root",
        default=str(Path(__file__).resolve().parents[1] / "evidence_packs" / "claim_gate_metric_hardness_v1"),
    )
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=17)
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


def _finite(values: list[float]) -> list[float]:
    return [value for value in values if math.isfinite(value)]


def _mean(values: list[float]) -> float:
    values = _finite(values)
    return float(statistics.mean(values)) if values else float("nan")


def _median(values: list[float]) -> float:
    values = _finite(values)
    return float(statistics.median(values)) if values else float("nan")


def _quantile(values: list[float], q: float) -> float:
    values = sorted(_finite(values))
    if not values:
        return float("nan")
    if len(values) == 1:
        return values[0]
    position = q * (len(values) - 1)
    lo = math.floor(position)
    hi = math.ceil(position)
    if lo == hi:
        return values[lo]
    weight = position - lo
    return float(values[lo] * (1.0 - weight) + values[hi] * weight)


def _bootstrap_ci(values: list[float], *, iterations: int, rng: random.Random) -> tuple[float, float]:
    values = _finite(values)
    if not values:
        return float("nan"), float("nan")
    if len(values) == 1 or iterations <= 0:
        return values[0], values[0]
    draws: list[float] = []
    n = len(values)
    for _ in range(iterations):
        draws.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    return _quantile(draws, 0.025), _quantile(draws, 0.975)


def _sign_test_pvalue(differences: list[float]) -> float:
    values = [value for value in differences if math.isfinite(value) and abs(value) > 1e-12]
    n = len(values)
    if n == 0:
        return float("nan")
    wins = sum(1 for value in values if value > 0)
    extreme = min(wins, n - wins)
    cdf = sum(math.comb(n, k) for k in range(extreme + 1)) / (2**n)
    return float(min(1.0, 2.0 * cdf))


def _claim_gate_from_ci(mean: float, ci_low: float, ci_high: float, *, direction: str) -> str:
    if not all(math.isfinite(value) for value in [mean, ci_low, ci_high]):
        return "not_evaluable"
    if direction == "higher_better":
        if ci_low > 0:
            return "passed"
        if ci_high <= 0:
            return "failed"
    elif direction == "lower_better":
        if ci_high < 0:
            return "passed"
        if ci_low >= 0:
            return "failed"
    return "exploratory"


def _case_rows(rows: list[dict[str, str]], *, iterations: int, rng: random.Random) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault((row.get("scientific_modeling_class", ""), row.get("case", "")), []).append(row)
    out: list[dict[str, Any]] = []
    for (scientific_class, case), items in sorted(grouped.items()):
        for metric in METRICS:
            values = [_float(item.get(metric)) for item in items]
            finite = _finite(values)
            if not finite:
                continue
            ci_low, ci_high = _bootstrap_ci(finite, iterations=iterations, rng=rng)
            direction = "lower_better" if metric in {"reference_error", "unsupported_change_without_gain", "transformation_magnitude"} else "higher_better"
            mean = _mean(finite)
            out.append(
                {
                    "scientific_modeling_class": scientific_class,
                    "case": case,
                    "metric": metric,
                    "direction": direction,
                    "count": len(finite),
                    "mean": _safe(mean),
                    "median": _safe(_median(finite)),
                    "ci95_low": _safe(ci_low),
                    "ci95_high": _safe(ci_high),
                    "positive_rate": _safe(_mean([1.0 if value > 0 else 0.0 for value in finite])),
                    "negative_rate": _safe(_mean([1.0 if value < 0 else 0.0 for value in finite])),
                    "claim_gate": _claim_gate_from_ci(mean, ci_low, ci_high, direction=direction),
                }
            )
    return out


def _contrast_rows(pair_rows: list[dict[str, str]], *, iterations: int, rng: random.Random) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in pair_rows:
        grouped.setdefault(row.get("comparison", ""), []).append(row)
    out: list[dict[str, Any]] = []
    for comparison, items in sorted(grouped.items()):
        diffs = [_float(item.get("difference")) for item in items]
        finite = _finite(diffs)
        if not finite:
            continue
        ci_low, ci_high = _bootstrap_ci(finite, iterations=iterations, rng=rng)
        mean = _mean(finite)
        pass_rate = _mean([1.0 if value > 0 else 0.0 for value in finite])
        pvalue = _sign_test_pvalue(finite)
        direction = items[0].get("direction", "higher_better") if items else "higher_better"
        gate = _claim_gate_from_ci(mean, ci_low, ci_high, direction="higher_better")
        if gate == "passed" and pass_rate < 0.75:
            gate = "exploratory"
        out.append(
            {
                "comparison": comparison,
                "case": items[0].get("case", "") if items else "",
                "metric": items[0].get("metric", "") if items else "",
                "direction": direction,
                "better_cell": items[0].get("better_cell", "") if items else "",
                "worse_cell": items[0].get("worse_cell", "") if items else "",
                "count": len(finite),
                "mean_difference": _safe(mean),
                "median_difference": _safe(_median(finite)),
                "ci95_low": _safe(ci_low),
                "ci95_high": _safe(ci_high),
                "paired_pass_rate": _safe(pass_rate),
                "sign_test_pvalue": _safe(pvalue),
                "claim_gate": gate,
            }
        )
    return out


def _gate_summary(case_rows: list[dict[str, Any]], contrast_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for source, items in [("case_metric", case_rows), ("paired_contrast", contrast_rows)]:
        counts: dict[str, int] = {}
        for item in items:
            counts[str(item.get("claim_gate", ""))] = counts.get(str(item.get("claim_gate", "")), 0) + 1
        for gate, count in sorted(counts.items()):
            rows.append({"source": source, "claim_gate": gate, "count": count})
    return rows


def _write_readme(output_root: Path, case_rows: list[dict[str, Any]], contrast_rows: list[dict[str, Any]]) -> None:
    passed_contrasts = [row for row in contrast_rows if row.get("claim_gate") == "passed"]
    exploratory_contrasts = [row for row in contrast_rows if row.get("claim_gate") == "exploratory"]
    lines = [
        "# Claim-Gate Metric Hardness v1",
        "",
        "This evidence pack tests whether manuscript-level metric claims survive sample-level uncertainty rather than only behavior-cell averaging.",
        "",
        "## Gate rules",
        "",
        "- case metrics use bootstrap 95% confidence intervals against the natural zero boundary for signed metrics.",
        "- paired contrasts use bootstrap confidence intervals on paired differences plus a sign-test p-value.",
        "- paired contrasts are downgraded to `exploratory` when the pass rate is below 0.75 even if the mean difference is positive.",
        "",
        "## Summary",
        "",
        f"- case-metric rows: {len(case_rows)}",
        f"- paired-contrast rows: {len(contrast_rows)}",
        f"- passed paired contrasts: {len(passed_contrasts)}",
        f"- exploratory paired contrasts: {len(exploratory_contrasts)}",
        "",
        "Use `passed` rows for Results-level claims. Use `exploratory` rows only in Analysis or as motivation for additional experiments.",
    ]
    output_root.joinpath("README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_claim_gate_metric_hardness(*, evidence_root: Path, output_root: Path, iterations: int, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    sample_rows = _read_csv(evidence_root / "sample_metric_profiles_v1" / "sample_metric_profiles.csv")
    pair_rows = _read_csv(evidence_root / "metric_stability_audit_v1" / "metric_stability_pairs.csv")
    case_rows = _case_rows(sample_rows, iterations=iterations, rng=rng)
    contrast_rows = _contrast_rows(pair_rows, iterations=iterations, rng=rng)
    summary_rows = _gate_summary(case_rows, contrast_rows)
    output_root.mkdir(parents=True, exist_ok=True)
    write_csv(output_root / "claim_gate_case_metric_hardness.csv", case_rows)
    write_csv(output_root / "claim_gate_paired_contrast_hardness.csv", contrast_rows)
    write_csv(output_root / "claim_gate_summary.csv", summary_rows)
    payload = {
        "schema": "runtime_v4.claim_gate_metric_hardness.v1",
        "created_at_utc": utc_now(),
        "evidence_root": str(evidence_root),
        "bootstrap_iterations": int(iterations),
        "seed": int(seed),
        "case_metric_rows": len(case_rows),
        "paired_contrast_rows": len(contrast_rows),
        "summary": summary_rows,
    }
    write_json(output_root / "claim_gate_metric_hardness.json", payload)
    _write_readme(output_root, case_rows, contrast_rows)
    return payload


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = build_claim_gate_metric_hardness(
        evidence_root=Path(args.evidence_root).expanduser().resolve(),
        output_root=Path(args.output_root).expanduser().resolve(),
        iterations=int(args.bootstrap),
        seed=int(args.seed),
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
