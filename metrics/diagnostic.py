from __future__ import annotations

import math
from typing import Any

import numpy as np


def mean(values: list[float]) -> float:
    return float(np.mean(np.asarray(values, dtype=np.float64))) if values else float("nan")


def summarize_by_candidate(rows: list[dict[str, Any]], *, fields: list[str]) -> list[dict[str, Any]]:
    by_candidate: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_candidate.setdefault(str(row["candidate"]), []).append(row)

    summary: list[dict[str, Any]] = []
    for candidate, items in sorted(by_candidate.items()):
        out: dict[str, Any] = {"candidate": candidate, "count": len(items)}
        for field in fields:
            values = [float(item[field]) for item in items if field in item and math.isfinite(float(item[field]))]
            out[f"mean_{field}"] = mean(values)
            out[f"median_{field}"] = float(np.median(values)) if values else float("nan")
        summary.append(out)
    return summary

