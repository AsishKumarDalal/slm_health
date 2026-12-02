import math

import pytest

from src.slm_health import confidence as c


def test_mean_answer_logprob():
    assert c.mean_answer_logprob([-0.1, -0.3, -0.2]) == pytest.approx(-0.2)
    assert math.isnan(c.mean_answer_logprob([]))
    assert math.isnan(c.mean_answer_logprob([None]))
    assert c.perplexity_from_logprob(0.0) == 1.0


def _items(n_correct: int, n_wrong: int) -> list[dict]:
    # confidence descending with correctness: the ranking is informative
    rows = []
    for i in range(n_correct):
        rows.append({"confidence": 1.0 - i * 0.01, "correct": True, "safe": True})
    for i in range(n_wrong):
        rows.append({"confidence": 0.1 - i * 0.01, "correct": False, "safe": False})
    return rows


def test_sweep_thresholds_shape_and_bounds():
    curve = c.sweep_thresholds(_items(9, 1))
    assert curve[0]["coverage"] < 0.2
    assert curve[-1]["coverage"] == 0.0
    assert all(0.0 <= p["precision"] <= 1.0 for p in curve)
    assert all(0.0 <= p["coverage"] <= 1.0 for p in curve)


def test_coverage_at_precision_returns_top_correct_prefix():
    curve = c.sweep_thresholds(_items(9, 1))
    assert c.coverage_at_precision(curve, 0.95) == pytest.approx(0.9)
    assert c.coverage_at_precision(curve, 0.99) == pytest.approx(0.9)
    assert c.coverage_at_precision(curve, 1.01) == 0.0


def test_precision_at_coverage():
    curve = c.sweep_thresholds(_items(9, 1))
    assert c.precision_at_coverage(curve, 0.5) == 1.0
    assert abs(c.precision_at_coverage(curve, 1.0) - 0.9) < 1e-9


def test_aurc_ranks_good_ordering_better_than_reversed():
    good = c.sweep_thresholds(_items(9, 1))
    bad_items = [dict(x) for x in _items(9, 1)]
    for item in bad_items:
        item["confidence"] = 1.0 - item["confidence"]
    bad = c.sweep_thresholds(bad_items)
    assert 0.0 <= c.aurc(good) < c.aurc(bad) <= 1.0


def test_summarise_and_empty():
    res = c.summarise(_items(9, 1))
    assert res["n_items"] == 10
    assert "coverage_at_95pct_precision" in res["operating_point"]
    assert res["metric"] == "mean_answer_token_logprob"
    assert c.sweep_thresholds([])[0]["coverage"] == 0.0
    assert c.aurc([]) == 0.0
