from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import sys
from itertools import combinations
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime_v4.core.io import utc_now, write_json
from runtime_v4.reports.csv import write_csv


CASE_ORDER = [
    "ct_sparse_view",
    "openfwi_velocity_inversion",
    "reaction_diffusion_forecast",
    "sleipner_timelapse_forecast",
]

CASE_LABELS = {
    "ct_sparse_view": "CT same-modality reconstruction",
    "openfwi_velocity_inversion": "OpenFWI dual-modal inversion",
    "reaction_diffusion_forecast": "Reaction-diffusion forecasting",
    "sleipner_timelapse_forecast": "Sleipner time-lapse forecasting",
}

CASE_CONDITION_SOURCE = {
    "ct_sparse_view": "mixed",
    "openfwi_velocity_inversion": "seismic_gather_gray_1024",
    "reaction_diffusion_forecast": "state_rgb",
    "sleipner_timelapse_forecast": "seismic_gray_1024",
}

METRIC_FIELDS = [
    "condition_binding_score",
    "condition_change_cost",
    "target_fidelity_score",
    "target_gain_score",
]

PAIRWISE_METRICS = {
    "condition_binding_score": "higher_better",
    "condition_change_cost": "lower_better",
    "target_fidelity_score": "higher_better",
    "target_gain_score": "higher_better",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a large-scale condition-target relation audit from local evidence packs.")
    parser.add_argument(
        "--sample-profile-root",
        default=str(Path(__file__).resolve().parents[1] / "evidence_packs" / "sample_metric_profiles_v1"),
        help="Directory containing sample_metric_profiles.csv.",
    )
    parser.add_argument(
        "--output-root",
        default=str(Path(__file__).resolve().parents[1] / "evidence_packs" / "condition_target_relation_v1"),
        help="Directory for the derived relation audit outputs.",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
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


def _median(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return float(statistics.median(finite)) if finite else float("nan")


def _sd(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return float(statistics.stdev(finite)) if len(finite) >= 2 else float("nan")


def _pearson(xs: list[float], ys: list[float]) -> float:
    pairs = [(x, y) for x, y in zip(xs, ys) if math.isfinite(x) and math.isfinite(y)]
    if len(pairs) < 2:
        return float("nan")
    x_vals = [x for x, _ in pairs]
    y_vals = [y for _, y in pairs]
    x_mean = statistics.mean(x_vals)
    y_mean = statistics.mean(y_vals)
    numerator = sum((x - x_mean) * (y - y_mean) for x, y in pairs)
    x_den = math.sqrt(sum((x - x_mean) ** 2 for x in x_vals))
    y_den = math.sqrt(sum((y - y_mean) ** 2 for y in y_vals))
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


def _exact_binomial_pvalue(successes: int, trials: int) -> float:
    if trials <= 0:
        return float("nan")
    cutoff = min(successes, trials - successes)
    extreme = sum(math.comb(trials, k) for k in range(0, cutoff + 1))
    return min(1.0, 2.0 * extreme / (2**trials))


def _bootstrap_mean_ci(values: list[float], *, samples: int = 2000, seed: int = 7) -> tuple[float, float]:
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return float("nan"), float("nan")
    if len(finite) == 1:
        return finite[0], finite[0]
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(samples):
        sample = [finite[rng.randrange(len(finite))] for _ in range(len(finite))]
        draws.append(statistics.mean(sample))
    draws.sort()
    low = draws[int(0.025 * (len(draws) - 1))]
    high = draws[int(0.975 * (len(draws) - 1))]
    return low, high


def _group(rows: list[dict[str, Any]], keys: list[str]) -> dict[tuple[str, ...], list[dict[str, Any]]]:
    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(tuple(str(row.get(key, "")) for key in keys), []).append(row)
    return grouped


def _condition_binding_score(row: dict[str, Any]) -> float:
    case = str(row.get("case", ""))
    raw = _float(row.get("evidence_binding_score"))
    if case == "openfwi_velocity_inversion":
        return -abs(raw)
    return raw


def _condition_change_cost(row: dict[str, Any]) -> float:
    return _float(row.get("transformation_magnitude"))


def _target_fidelity_score(row: dict[str, Any]) -> float:
    return _float(row.get("reference_fidelity_score"))


def _target_gain_score(row: dict[str, Any]) -> float:
    return _float(row.get("normalized_modeling_gain"))


def _sample_rows(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        case = str(row.get("case", ""))
        condition_binding = _condition_binding_score(row)
        condition_cost = _condition_change_cost(row)
        target_fidelity = _target_fidelity_score(row)
        target_gain = _target_gain_score(row)
        out.append(
            {
                "scientific_modeling_class": row.get("scientific_modeling_class", ""),
                "case": case,
                "case_label": CASE_LABELS.get(case, case),
                "condition_source": row.get("condition_source", ""),
                "prompt_family_id": row.get("prompt_family_id", ""),
                "behavior_cell": row.get("behavior_cell", ""),
                "sample_id": row.get("sample_id", ""),
                "index": row.get("index", ""),
                "condition_binding_score": _safe(condition_binding),
                "condition_change_cost": _safe(condition_cost),
                "target_fidelity_score": _safe(target_fidelity),
                "target_gain_score": _safe(target_gain),
                "condition_binding_z": "N/A",
                "condition_change_cost_z": "N/A",
                "target_fidelity_z": "N/A",
                "target_gain_z": "N/A",
                "joint_high_class": "",
                "condition_axis_definition": "Condition binding or proxy binding; higher is better",
                "condition_cost_definition": "Condition change cost; lower is better",
                "target_axis_definition": "Target fidelity; higher is better",
                "target_gain_definition": "Target gain over the condition baseline; higher is better",
            }
        )
    return out


def _attach_within_case_zscores(rows: list[dict[str, Any]]) -> None:
    groups = _group(rows, ["case"])
    for _, items in groups.items():
        for field, z_field in [
            ("condition_binding_score", "condition_binding_z"),
            ("condition_change_cost", "condition_change_cost_z"),
            ("target_fidelity_score", "target_fidelity_z"),
            ("target_gain_score", "target_gain_z"),
        ]:
            values = [_float(row.get(field)) for row in items]
            mean = _mean(values)
            sd = _sd(values)
            if not math.isfinite(sd) or sd <= 1e-12:
                for row in items:
                    row[z_field] = 0.0 if math.isfinite(_float(row.get(field))) else "N/A"
                continue
            for row in items:
                value = _float(row.get(field))
                row[z_field] = _safe((value - mean) / sd) if math.isfinite(value) else "N/A"

        for row in items:
            cbz = _float(row.get("condition_binding_z"))
            tgz = _float(row.get("target_gain_z"))
            if math.isfinite(cbz) and math.isfinite(tgz):
                if cbz >= 0 and tgz >= 0:
                    label = "high_binding_high_gain"
                elif cbz >= 0 and tgz < 0:
                    label = "high_binding_low_gain"
                elif cbz < 0 and tgz >= 0:
                    label = "low_binding_high_gain"
                else:
                    label = "low_binding_low_gain"
            else:
                label = "undefined"
            row["joint_high_class"] = label


def _correlation_payload(xs: list[float], ys: list[float]) -> dict[str, Any]:
    pairs = [(x, y) for x, y in zip(xs, ys) if math.isfinite(x) and math.isfinite(y)]
    return {
        "n": len(pairs),
        "pearson": _safe(_pearson(xs, ys)),
        "spearman": _safe(_spearman(xs, ys)),
    }


def _summary_rows(rows: list[dict[str, Any]], keys: list[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for group_key, items in sorted(_group(rows, keys).items()):
        record: dict[str, Any] = {name: value for name, value in zip(keys, group_key)}
        record["n"] = len(items)
        for field in METRIC_FIELDS + ["condition_binding_z", "condition_change_cost_z", "target_fidelity_z", "target_gain_z"]:
            values = [_float(row.get(field)) for row in items]
            record[f"mean_{field}"] = _safe(_mean(values))
            record[f"median_{field}"] = _safe(_median(values))
        record.update(
            {
                "binding_vs_target_fidelity_pearson": _correlation_payload(
                    [_float(row.get("condition_binding_score")) for row in items],
                    [_float(row.get("target_fidelity_score")) for row in items],
                )["pearson"],
                "binding_vs_target_fidelity_spearman": _correlation_payload(
                    [_float(row.get("condition_binding_score")) for row in items],
                    [_float(row.get("target_fidelity_score")) for row in items],
                )["spearman"],
                "binding_vs_target_gain_pearson": _correlation_payload(
                    [_float(row.get("condition_binding_score")) for row in items],
                    [_float(row.get("target_gain_score")) for row in items],
                )["pearson"],
                "binding_vs_target_gain_spearman": _correlation_payload(
                    [_float(row.get("condition_binding_score")) for row in items],
                    [_float(row.get("target_gain_score")) for row in items],
                )["spearman"],
                "cost_vs_target_fidelity_pearson": _correlation_payload(
                    [_float(row.get("condition_change_cost")) for row in items],
                    [_float(row.get("target_fidelity_score")) for row in items],
                )["pearson"],
                "cost_vs_target_fidelity_spearman": _correlation_payload(
                    [_float(row.get("condition_change_cost")) for row in items],
                    [_float(row.get("target_fidelity_score")) for row in items],
                )["spearman"],
                "cost_vs_target_gain_pearson": _correlation_payload(
                    [_float(row.get("condition_change_cost")) for row in items],
                    [_float(row.get("target_gain_score")) for row in items],
                )["pearson"],
                "cost_vs_target_gain_spearman": _correlation_payload(
                    [_float(row.get("condition_change_cost")) for row in items],
                    [_float(row.get("target_gain_score")) for row in items],
                )["spearman"],
            }
        )
        binding_high = sum(1 for row in items if math.isfinite(_float(row.get("condition_binding_z"))) and _float(row.get("condition_binding_z")) >= 0)
        gain_high = sum(1 for row in items if math.isfinite(_float(row.get("target_gain_z"))) and _float(row.get("target_gain_z")) >= 0)
        cost_low = sum(1 for row in items if math.isfinite(_float(row.get("condition_change_cost_z"))) and _float(row.get("condition_change_cost_z")) <= 0)
        joint_high = sum(
            1
            for row in items
            if math.isfinite(_float(row.get("condition_binding_z")))
            and math.isfinite(_float(row.get("target_gain_z")))
            and _float(row.get("condition_binding_z")) >= 0
            and _float(row.get("target_gain_z")) >= 0
        )
        efficient_high = sum(
            1
            for row in items
            if math.isfinite(_float(row.get("condition_change_cost_z")))
            and math.isfinite(_float(row.get("target_gain_z")))
            and _float(row.get("condition_change_cost_z")) <= 0
            and _float(row.get("target_gain_z")) >= 0
        )
        out_counts = {
            "binding_high_rate": binding_high / len(items) if items else float("nan"),
            "target_gain_high_rate": gain_high / len(items) if items else float("nan"),
            "cost_low_rate": cost_low / len(items) if items else float("nan"),
            "joint_high_rate": joint_high / len(items) if items else float("nan"),
            "efficient_high_rate": efficient_high / len(items) if items else float("nan"),
            "high_binding_high_gain_count": sum(1 for row in items if row["joint_high_class"] == "high_binding_high_gain"),
            "high_binding_low_gain_count": sum(1 for row in items if row["joint_high_class"] == "high_binding_low_gain"),
            "low_binding_high_gain_count": sum(1 for row in items if row["joint_high_class"] == "low_binding_high_gain"),
            "low_binding_low_gain_count": sum(1 for row in items if row["joint_high_class"] == "low_binding_low_gain"),
        }
        for key, value in out_counts.items():
            record[key] = _safe(float(value)) if isinstance(value, (int, float)) else value
        out.append(record)
    return out


def _pairwise_summary(rows: list[dict[str, Any]], *, bootstrap_samples: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    grouped = _group(rows, ["case", "condition_source"])
    for (case, condition_source), items in sorted(grouped.items()):
        prompt_map = _group(items, ["prompt_family_id"])
        prompt_families = sorted(prompt_map)
        for left_key, right_key in combinations(prompt_families, 2):
            left_prompt = left_key[0]
            right_prompt = right_key[0]
            left_rows = {str(row.get("sample_id", "")): row for row in prompt_map[left_key] if str(row.get("sample_id", ""))}
            right_rows = {str(row.get("sample_id", "")): row for row in prompt_map[right_key] if str(row.get("sample_id", ""))}
            paired_ids = sorted(left_rows.keys() & right_rows.keys())
            if not paired_ids:
                continue
            for metric, direction in PAIRWISE_METRICS.items():
                diffs: list[float] = []
                for sample_id in paired_ids:
                    left_value = _float(left_rows[sample_id].get(metric))
                    right_value = _float(right_rows[sample_id].get(metric))
                    if not math.isfinite(left_value) or not math.isfinite(right_value):
                        continue
                    diff = right_value - left_value
                    oriented = diff if direction == "higher_better" else -diff
                    diffs.append(oriented)
                if not diffs:
                    continue
                right_wins = sum(1 for value in diffs if value > 0)
                mean_diff = _mean(diffs)
                median_diff = _median(diffs)
                sd_diff = _sd(diffs)
                ci_low, ci_high = _bootstrap_mean_ci(diffs, samples=bootstrap_samples, seed=11)
                out.append(
                    {
                        "case": case,
                        "case_label": CASE_LABELS.get(case, case),
                        "condition_source": condition_source,
                        "left_prompt_family_id": left_prompt,
                        "right_prompt_family_id": right_prompt,
                        "metric_name": metric,
                        "direction": direction,
                        "paired_count": len(diffs),
                        "right_win_count": right_wins,
                        "right_win_rate": right_wins / len(diffs) if diffs else float("nan"),
                        "oriented_mean_difference": _safe(mean_diff),
                        "oriented_median_difference": _safe(median_diff),
                        "cohens_dz": _safe(mean_diff / sd_diff if math.isfinite(mean_diff) and math.isfinite(sd_diff) and abs(sd_diff) > 1e-12 else float("nan")),
                        "exact_binomial_p": _safe(_exact_binomial_pvalue(right_wins, len(diffs))),
                        "bootstrap_ci95_low": _safe(ci_low),
                        "bootstrap_ci95_high": _safe(ci_high),
                    }
                )
    return out


def _report_markdown(
    *,
    overall_summary: list[dict[str, Any]],
    case_summary: list[dict[str, Any]],
    pairwise_rows: list[dict[str, Any]],
) -> str:
    best_binding = max(case_summary, key=lambda row: _float(row.get("binding_vs_target_gain_spearman")))
    best_joint = max(case_summary, key=lambda row: _float(row.get("joint_high_rate")))
    lines = [
        "# Condition-Target Relation Audit",
        "",
        "This audit quantifies two coupled pairs on the current sealed evidence:",
        "",
        "- `condition_binding_score` and `condition_change_cost` for the condition-generation side.",
        "- `target_fidelity_score` and `target_gain_score` for the target-generation side.",
        "",
        "OpenFWI uses a proxy binding score because the condition is indirect; the other regimes use same-space evidence binding directly.",
        "",
        "## Overall Summary",
        "",
        "| case | n | binding vs target gain (Spearman) | cost vs target gain (Spearman) | joint high rate | efficient high rate |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in overall_summary:
        lines.append(
            f"| {row.get('case_label', row.get('case', ''))} | {row.get('n', '')} | {row.get('binding_vs_target_gain_spearman', 'N/A')} | {row.get('cost_vs_target_gain_spearman', 'N/A')} | {row.get('joint_high_rate', 'N/A')} | {row.get('efficient_high_rate', 'N/A')} |"
        )
    lines.extend(
        [
            "",
            "## Case Reading",
            "",
            f"- Strongest binding-target coupling: {best_binding.get('case_label', best_binding.get('case', ''))}.",
            f"- Highest balanced success rate: {best_joint.get('case_label', best_joint.get('case', ''))}.",
            "",
            "## Pairwise Controls",
            "",
            "| case | left prompt | right prompt | metric | direction | paired n | right win rate | oriented mean diff |",
            "|---|---|---|---|---|---:|---:|---:|",
        ]
    )
    for row in pairwise_rows[:24]:
        lines.append(
            f"| {row.get('case_label', row.get('case', ''))} | `{row.get('left_prompt_family_id', '')}` | `{row.get('right_prompt_family_id', '')}` | `{row.get('metric_name', '')}` | {row.get('direction', '')} | {row.get('paired_count', '')} | {row.get('right_win_rate', '')} | {row.get('oriented_mean_difference', '')} |"
        )
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            "These results are part-set only. They quantify the current evidence packs; they do not support backend-general or full-set claims.",
        ]
    )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    sample_root = Path(args.sample_profile_root).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    sample_rows_raw = _read_csv(sample_root / "sample_metric_profiles.csv")
    if not sample_rows_raw:
        raise ValueError(f"empty_sample_profile:{sample_root}")

    sample_rows = _sample_rows(sample_rows_raw)
    _attach_within_case_zscores(sample_rows)

    case_prompt_summary = _summary_rows(sample_rows, ["case", "condition_source", "prompt_family_id"])
    case_summary = _summary_rows(sample_rows, ["case"])
    overall_summary = _summary_rows(sample_rows, ["case"])
    pairwise_rows = _pairwise_summary(sample_rows, bootstrap_samples=args.bootstrap_samples)

    write_csv(output_root / "condition_target_relation_sample_panel.csv", sample_rows)
    write_csv(output_root / "condition_target_relation_case_prompt_summary.csv", case_prompt_summary)
    write_csv(output_root / "condition_target_relation_case_summary.csv", case_summary)
    write_csv(output_root / "condition_target_relation_pairwise_controls.csv", pairwise_rows)

    report_text = _report_markdown(
        overall_summary=overall_summary,
        case_summary=case_summary,
        pairwise_rows=pairwise_rows,
    )
    (output_root / "condition_target_relation_report.md").write_text(report_text, encoding="utf-8")

    payload = {
        "schema": "runtime_v4.condition_target_relation.v1",
        "created_at_utc": utc_now(),
        "sample_profile_root": str(sample_root),
        "output_root": str(output_root),
        "row_count": len(sample_rows),
        "case_count": len(case_summary),
        "case_prompt_count": len(case_prompt_summary),
        "pairwise_count": len(pairwise_rows),
        "files": {
            "sample_panel": str(output_root / "condition_target_relation_sample_panel.csv"),
            "case_prompt_summary": str(output_root / "condition_target_relation_case_prompt_summary.csv"),
            "case_summary": str(output_root / "condition_target_relation_case_summary.csv"),
            "pairwise_controls": str(output_root / "condition_target_relation_pairwise_controls.csv"),
            "report": str(output_root / "condition_target_relation_report.md"),
        },
        "definitions": {
            "condition_binding_score": "Case-oriented binding score for the generated candidate versus the supplied condition evidence; higher is better.",
            "condition_change_cost": "Magnitude of the condition change induced by generation; lower is better.",
            "target_fidelity_score": "Closeness of the generated candidate to the sealed target; higher is better.",
            "target_gain_score": "Improvement over the condition baseline; higher is better.",
        },
    }
    write_json(output_root / "condition_target_relation.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
