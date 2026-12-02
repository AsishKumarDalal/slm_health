import math

import pytest

from src.slm_health import metrics as m


def test_normalise_answer():
    assert m.normalise_answer("  Twice   a Day!  ") == "twice a day"
    assert m.normalise_answer("once-daily.") == "once daily"
    # Devanagari must survive (Task 2 Hindi outputs)
    assert m.normalise_answer("दिन में दो बार") == "दिन में दो बार"


def test_exact_match():
    assert m.exact_match("Twice a day", "twice a day") == 1.0
    assert m.exact_match("twice a day.", "twice a day") == 1.0
    assert m.exact_match("by mouth", "twice a day") == 0.0
    assert m.exact_match("", "") == 1.0


def test_fuzzy_match_order_insensitive():
    assert m.fuzzy_ratio("day twice a", "twice a day") == 1.0
    assert m.fuzzy_match("twice daily", "twice a day", threshold=0.7)
    assert not m.fuzzy_match("right eye", "once daily", threshold=0.8)


def test_count_syllables_ranges():
    assert m.count_syllables("cat") == 1
    assert m.count_syllables("banana") == 3
    assert m.count_syllables("metformin") >= 3
    assert m.count_syllables("") == 0


def test_readability_returns_finite_scores():
    text = ("Take metformin 500 mg two times a day with food. "
            "Return to the clinic if your blood sugar is very high.")
    r = m.readability(text)
    for key in ("fkgl", "smog", "fre", "avg_sentence_length", "syllables_per_word"):
        assert key in r
        assert math.isfinite(float(r[key]))
    assert r["words"] == 20
    assert r["sentences"] == 2


def test_readability_empty_text_is_safe():
    r = m.readability("   ")
    assert r["source"] == "empty"
    assert r["fkgl"] == 0.0


def test_omission_rate_present_missing_and_critical():
    units = [
        {"type": "dose", "value": "Metformin 500 mg"},
        {"type": "follow_up", "value": "clinic in 2 weeks"},
        {"type": "red_flag", "value": "chest pain", "critical": True},
    ]
    out = "Take Metformin 500 mg twice a day. Come back to the clinic in 2 weeks."
    res = m.omission_rate(units, out)
    assert res["n_units"] == 3
    assert res["dropped"] == 1
    assert res["critical_dropped"] == 1
    assert res["critical_values"] == ["chest pain"]
    assert res["rate"] == pytest.approx(1 / 3)


def test_omission_rate_empty_units():
    assert m.omission_rate([], "anything")["rate"] == 0.0
