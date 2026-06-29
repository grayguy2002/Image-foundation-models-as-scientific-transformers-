from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import statistics
from typing import Any, Mapping

from runtime_v4.backends.openai_review import create_responses_review, parse_json_object
from runtime_v4.core.io import ensure_dir, read_json, utc_now, write_json
from runtime_v4.reports.csv import write_csv
from runtime_v4.reviews.prompts import TARGET_BLIND_CT_REVIEW_INSTRUCTIONS
from runtime_v4.reviews.schema import REVIEW_DIMENSIONS, validate_review_payload


Row = dict[str, str]

REVIEW_COLUMN_BY_DIMENSION = {
    "condition_preservation": "llm_condition_preservation",
    "artifact_suppression": "llm_artifact_suppression",
    "over_enhancement_risk": "llm_over_enhancement_safe",
    "hallucination_risk": "llm_hallucination_safe",
    "scientific_usability": "llm_scientific_usability",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a target-blind CT review repeatability probe on locked evidence.")
    parser.add_argument("--locked-pack", required=True)
    parser.add_argument("--backend-config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--indices", default="0,13,26,39,49")
    parser.add_argument("--positions", default="", help="Optional zero-based positions within the locked sample list.")
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    return parser


def _read_csv(path: str | Path) -> list[Row]:
    with Path(path).expanduser().resolve().open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _float(value: Any) -> float:
    try:
        number = float(value)
    except Exception:
        return float("nan")
    return number if math.isfinite(number) else float("nan")


def _score(review: Mapping[str, Any], dimension: str) -> int | None:
    scores = dict(review.get("scores") or {})
    try:
        value = int(scores.get(dimension))
    except Exception:
        return None
    return value if 0 <= value <= 5 else None


def _score_from_row(row: Row, dimension: str) -> int | None:
    try:
        value = int(float(row[REVIEW_COLUMN_BY_DIMENSION[dimension]]))
    except Exception:
        return None
    return value if 0 <= value <= 5 else None


def _prompt_short(prompt: str) -> str:
    return prompt.removeprefix("ct_").removesuffix("_v1")


def _condition_short(condition: str) -> str:
    if condition.startswith("cvg"):
        return "CvG"
    if condition.startswith("fbp"):
        return "FBP"
    return condition


def _selected_rows(rows: list[Row], indices: list[int]) -> list[Row]:
    selected = []
    index_set = {int(index) for index in indices}
    for row in rows:
        try:
            index = int(float(row["index"]))
        except Exception:
            continue
        if index in index_set:
            selected.append(row)
    return sorted(selected, key=lambda row: (int(float(row["index"])), row["condition_source"], row["prompt_family_id"]))


def _indices_from_positions(rows: list[Row], positions: list[int]) -> list[int]:
    unique_indices = sorted({int(float(row["index"])) for row in rows})
    out = []
    for position in positions:
        if position < 0 or position >= len(unique_indices):
            raise ValueError(f"ct_review_repeatability_position_out_of_range:{position}:n={len(unique_indices)}")
        out.append(unique_indices[position])
    return out


def _packet_for_model(row: Row) -> dict[str, Any]:
    return {
        "schema": "runtime_v4.review_repeatability_probe.v1",
        "review_mode": "target_blind",
        "task_description": "Sparse-view CT scientific modeling output review.",
        "sample_id": row["sample_id"],
        "candidate_id": row["candidate_name"],
        "condition_source": row["condition_source"],
        "prompt_family_id": row["prompt_family_id"],
        "prompt_family": row["prompt_family"],
        "target_policy": "target/reference is hidden during generation and review",
        "image_order": ["condition_image", "candidate_image"],
        "forbidden_inputs": ["target image", "reference metrics", "posthoc target scores"],
        "repeatability_probe": "This is an independent repeat review of a previously sealed output.",
    }


def _review_one(row: Row, *, backend: Mapping[str, Any], review_root: Path, force: bool) -> dict[str, Any]:
    index = int(float(row["index"]))
    condition = row["condition_source"]
    prompt = row["prompt_family_id"]
    safe_sample = row["sample_id"].replace("/", "_")
    output_path = review_root / f"{index:03d}_{condition}_{prompt}_{safe_sample}_repeat_review.json"
    if output_path.exists() and not force:
        review = read_json(output_path)
    else:
        response_meta = create_responses_review(
            instructions=TARGET_BLIND_CT_REVIEW_INSTRUCTIONS,
            user_payload=_packet_for_model(row),
            image_paths=[Path(row["condition_image"]), Path(row["candidate_image"])],
            backend=backend,
        )
        raw_text = str(response_meta.get("raw_output_text") or "")
        try:
            review = parse_json_object(raw_text)
            parse_status = "passed"
        except Exception as exc:
            review = {
                "schema": "runtime_v4.llm_review.v1",
                "review_mode": "target_blind",
                "reviewer_model": str(backend.get("model") or ""),
                "sample_id": row["sample_id"],
                "candidate_id": row["candidate_name"],
                "scores": {},
                "evidence": [],
                "summary": "",
                "claim_boundary": "technical scientific image review, not clinical diagnosis",
                "parse_error": f"{exc.__class__.__name__}: {exc}",
                "raw_output_text": raw_text,
            }
            parse_status = "failed"
        review.setdefault("schema", "runtime_v4.llm_review.v1")
        review.setdefault("review_mode", "target_blind")
        review.setdefault("reviewer_model", str(backend.get("model") or ""))
        review.setdefault("sample_id", row["sample_id"])
        review.setdefault("candidate_id", row["candidate_name"])
        review.setdefault("claim_boundary", "technical scientific image review, not clinical diagnosis")
        validation_errors = validate_review_payload(review)
        review = {
            **review,
            "runtime_v4_review_metadata": {
                "created_at_utc": utc_now(),
                "parse_status": parse_status,
                "validation_errors": validation_errors,
                "backend": {key: value for key, value in backend.items() if "key" not in str(key).lower()},
                "response_meta": response_meta,
                "source_row": row,
            },
        }
        write_json(output_path, review)
    scores = dict(review.get("scores") or {})
    metadata = dict(review.get("runtime_v4_review_metadata") or {})
    out: dict[str, Any] = {
        "index": index,
        "sample_id": row["sample_id"],
        "condition_source": row["condition_source"],
        "condition": _condition_short(row["condition_source"]),
        "prompt_family_id": row["prompt_family_id"],
        "prompt": _prompt_short(row["prompt_family_id"]),
        "candidate_name": row["candidate_name"],
        "review_path": str(output_path),
        "parse_status": str(metadata.get("parse_status") or ""),
        "validation_errors": ";".join(str(item) for item in list(metadata.get("validation_errors") or [])),
    }
    for dimension in REVIEW_DIMENSIONS:
        out[f"original_{dimension}"] = _score_from_row(row, dimension)
        out[f"repeat_{dimension}"] = _score({"scores": scores}, dimension)
    return out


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


def _dimension_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for dimension in REVIEW_DIMENSIONS:
        pairs: list[tuple[int, int]] = []
        for row in rows:
            original = row.get(f"original_{dimension}")
            repeat = row.get(f"repeat_{dimension}")
            if isinstance(original, int) and isinstance(repeat, int):
                pairs.append((original, repeat))
        diffs = [abs(a - b) for a, b in pairs]
        exact = sum(1 for a, b in pairs if a == b)
        within_one = sum(1 for a, b in pairs if abs(a - b) <= 1)
        out.append(
            {
                "dimension": dimension,
                "n": len(pairs),
                "exact_agreement_rate": exact / len(pairs) if pairs else "",
                "within_one_agreement_rate": within_one / len(pairs) if pairs else "",
                "mean_absolute_difference": float(statistics.mean(diffs)) if diffs else "",
                "max_absolute_difference": max(diffs) if diffs else "",
                "spearman": _spearman([a for a, _ in pairs], [b for _, b in pairs]) if pairs else "",
                "original_mean": float(statistics.mean([a for a, _ in pairs])) if pairs else "",
                "repeat_mean": float(statistics.mean([b for _, b in pairs])) if pairs else "",
                "mean_shift_repeat_minus_original": float(statistics.mean([b - a for a, b in pairs])) if pairs else "",
            }
        )
    return out


def _write_markdown(path: str | Path, payload: dict[str, Any]) -> None:
    target = Path(path).expanduser().resolve()
    lines = [
        "# CT Target-Blind Review Repeatability Probe",
        "",
        "This probe repeats target-blind multimodal reviews for a deterministic locked50 subset.",
        "It tests review-axis stability; it does not recalibrate review against clinical experts.",
        "",
        "## Scope",
        "",
        f"- locked pack: `{payload['locked_pack']}`",
        f"- selected indices: `{','.join(str(i) for i in payload['selected_indices'])}`",
        f"- rows reviewed: {payload['review_count']}",
        f"- reviewer backend: `{payload['reviewer_model']}`",
        "",
        "## Dimension Summary",
        "",
        "| Dimension | N | Exact | Within 1 | Mean abs diff | Max diff | Spearman | Mean shift |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["dimension_summary_rows"]:
        lines.append(
            f"| `{row['dimension']}` | {row['n']} | {_fmt(row['exact_agreement_rate'])} | "
            f"{_fmt(row['within_one_agreement_rate'])} | {_fmt(row['mean_absolute_difference'])} | "
            f"{row['max_absolute_difference']} | {_fmt(row['spearman'])} | {_fmt(row['mean_shift_repeat_minus_original'])} |"
        )
    lines.extend(
        [
            "",
            "## Reading",
            "",
            "Repeatability is interpreted as construct support for target-blind structured review when within-one agreement is high and mean shifts remain modest.",
            "The review axis remains an inspection layer and is not treated as a ground-truth metric.",
            "",
        ]
    )
    target.write_text("\n".join(lines), encoding="utf-8")


def _fmt(value: Any, digits: int = 3) -> str:
    try:
        number = float(value)
    except Exception:
        return "n/a" if value in {"", None} else str(value)
    if not math.isfinite(number):
        return "n/a"
    return f"{number:.{digits}f}"


def run_probe(
    *,
    locked_pack: str | Path,
    backend_config: str | Path,
    output_dir: str | Path,
    indices: list[int],
    max_workers: int,
    force: bool,
) -> dict[str, Any]:
    locked_root = Path(locked_pack).expanduser().resolve()
    out_root = ensure_dir(output_dir)
    review_root = ensure_dir(out_root / "repeat_reviews")
    backend = read_json(backend_config)
    rows = _selected_rows(_read_csv(locked_root / "sample_metrics_reviews.csv"), indices)
    if not rows:
        raise ValueError(f"ct_review_repeatability_no_rows:{locked_root}:{indices}")

    completed: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as executor:
        futures = [_review_one_async(executor, row, backend=backend, review_root=review_root, force=force) for row in rows]
        for future in as_completed(futures):
            completed.append(future.result())
    completed.sort(key=lambda row: (int(row["index"]), str(row["condition_source"]), str(row["prompt_family_id"])))

    payload = {
        "schema": "runtime_v4.ct_review_repeatability_probe.v1",
        "created_at_utc": utc_now(),
        "locked_pack": str(locked_root),
        "backend_config": str(Path(backend_config).expanduser().resolve()),
        "reviewer_model": str(backend.get("model") or ""),
        "selected_indices": indices,
        "sample_count": len(set(row["sample_id"] for row in completed)),
        "review_count": len(completed),
        "rows": completed,
        "dimension_summary_rows": _dimension_summary(completed),
        "boundary": [
            "single-backend repeat review",
            "target-blind technical inspection, not clinical diagnosis",
            "supports review stability only, not expert calibration",
        ],
    }
    write_json(out_root / "review_repeatability_probe.json", payload)
    write_csv(out_root / "review_repeatability_rows.csv", completed)
    write_csv(out_root / "review_repeatability_dimension_summary.csv", payload["dimension_summary_rows"])
    _write_markdown(out_root / "review_repeatability_probe.md", payload)
    return payload


def _review_one_async(executor: ThreadPoolExecutor, row: Row, *, backend: Mapping[str, Any], review_root: Path, force: bool):
    return executor.submit(_review_one, row, backend=backend, review_root=review_root, force=force)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    source_rows = _read_csv(Path(args.locked_pack).expanduser().resolve() / "sample_metrics_reviews.csv")
    if str(args.positions).strip():
        positions = [int(part.strip()) for part in str(args.positions).split(",") if part.strip()]
        indices = _indices_from_positions(source_rows, positions)
    else:
        indices = [int(part.strip()) for part in str(args.indices).split(",") if part.strip()]
    payload = run_probe(
        locked_pack=args.locked_pack,
        backend_config=args.backend_config,
        output_dir=args.output_dir,
        indices=indices,
        max_workers=int(args.max_workers),
        force=bool(args.force),
    )
    print(
        json.dumps(
            {
                "output_dir": str(Path(args.output_dir).expanduser().resolve()),
                "review_count": payload["review_count"],
                "sample_count": payload["sample_count"],
                "reviewer_model": payload["reviewer_model"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
