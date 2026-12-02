"""Confidence scores and the precision-vs-coverage curve.

Confidence = mean token log-probability of the answer span (length-normalised).
Pure stdlib: the caller supplies already-computed log-probs, so this is testable
without torch. Used by ``src/confidence.py`` and ``demo.py`` (same numbers).
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence


def mean_answer_logprob(token_logprobs: Sequence[float]) -> float:
    """Mean log-prob of the answer tokens (higher = more confident)."""
    vals = [float(x) for x in token_logprobs if x is not None]
    if not vals:
        return float("nan")
    return sum(vals) / len(vals)


def perplexity_from_logprob(mean_logprob: float) -> float:
    """exp(-mean logprob); reported for intuition next to the logprob."""
    return float("nan") if math.isnan(mean_logprob) else math.exp(-mean_logprob)


def sweep_thresholds(items: Iterable[dict]) -> list[dict]:
    """Sweep confidence high -> low, recording coverage/precision at each step.

    Each item needs ``confidence`` (float), ``correct`` (bool) and optionally
    ``safe`` (bool, default True). Returns points with ``threshold``, ``coverage``,
    ``precision`` and ``safety_precision``; always includes a coverage-0 point.
    """
    rows = sorted(
        (item for item in items if item.get("confidence") is not None
         and not math.isnan(float(item["confidence"]))),
        key=lambda x: float(x["confidence"]),
        reverse=True,
    )
    n = len(rows)
    if n == 0:
        return [{"threshold": float("inf"), "coverage": 0.0,
                 "precision": 0.0, "safety_precision": 0.0}]

    curve: list[dict] = []
    correct = safe = 0
    for i, item in enumerate(rows, 1):
        correct += 1 if item.get("correct") else 0
        safe += 1 if item.get("safe", True) else 0
        curve.append({
            "threshold": float(item["confidence"]),
            "coverage": i / n,
            "precision": correct / i,
            "safety_precision": safe / i,
        })
    curve.append({"threshold": float("inf"), "coverage": 0.0,
                  "precision": 0.0, "safety_precision": 0.0})
    return curve


def coverage_at_precision(curve: Sequence[dict], target: float = 0.95) -> float:
    """Largest coverage whose precision is still >= target (0.0 if none)."""
    ok = [float(p["coverage"]) for p in curve if float(p["precision"]) >= target]
    return max(ok) if ok else 0.0


def precision_at_coverage(curve: Sequence[dict], coverage: float) -> float:
    """Precision at the smallest evaluated coverage >= the requested one."""
    pts = sorted(curve, key=lambda p: float(p["coverage"]))
    for p in pts:
        if float(p["coverage"]) >= coverage:
            return float(p["precision"])
    return float(pts[-1]["precision"]) if pts else 0.0


def aurc(curve: Sequence[dict]) -> float:
    """Area under the risk-coverage curve (lower is better).

    Integrated as a step function over ascending coverage; the coverage-0 point
    is dropped and risk is ``1 - precision``.
    """
    pts = sorted((float(p["coverage"]), 1.0 - float(p["precision"]))
                 for p in curve if float(p["coverage"]) > 0)
    if not pts:
        return 0.0
    area = 0.0
    prev_cov = 0.0
    for cov, risk in pts:
        area += (cov - prev_cov) * risk
        prev_cov = cov
    return area


def summarise(items: Sequence[dict], target_precision: float = 0.95) -> dict:
    """Full result block written to ``results/confidence.json``."""
    curve = sweep_thresholds(items)
    confs = [float(i["confidence"]) for i in items if i.get("confidence") is not None]
    return {
        "metric": "mean_answer_token_logprob",
        "n_items": len(items),
        "mean_confidence": (sum(confs) / len(confs)) if confs else 0.0,
        "operating_point": {
            "coverage_at_95pct_precision": coverage_at_precision(curve, target_precision),
            "precision_at_95pct_coverage": precision_at_coverage(curve, target_precision),
        },
        "aurc": aurc(curve),
        "curves": curve,
    }
