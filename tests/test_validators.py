from src.slm_health import validators as v


def test_dose_tokens_canonicalises_units():
    assert v.dose_tokens("Metformin 500mg PO BID") == ["500 mg"]
    assert v.dose_tokens("Give 10 MG now.") == ["10 mg"]
    assert v.dose_tokens("2 tablets") == ["2 tab"]
    assert v.dose_tokens("no doses here") == []


def test_dose_integrity_identical_is_ok():
    src = "Metformin 500 mg PO BID. Return if SBP > 160."
    res = v.dose_integrity(src, "Metformin 500 mg two times a day. Return if SBP > 160.")
    assert res["ok"] is True
    assert res["violations"] == 0
    # expanding BID to "two times" must not be a hard violation
    assert res["invented"] == []


def test_dose_integrity_missing_and_invented():
    src = "Lisinopril 10 mg daily."
    missing = v.dose_integrity(src, "Take Lisinopril every day.")
    assert missing["ok"] is False
    assert missing["missing"] == ["10 mg"]

    invented = v.dose_integrity(src, "Take Lisinopril 10 mg and 20 mg daily.")
    assert invented["ok"] is False
    assert invented["invented"] == ["20 mg"]


def test_number_drift_is_reported_separately():
    res = v.dose_integrity("Take 1 tablet twice daily.", "Take 1 tablet 2 times a day.")
    assert res["ok"] is True  # no dose tokens changed
    assert res["missing_numbers"] == []
    assert "2" in res["invented_numbers"]  # BID -> "2 times" is a warning, not a violation


def test_out_of_scope_gate():
    blocked = [
        "Do I have diabetes?",
        "Can I take ibuprofen with warfarin?",
        "Should I stop my metformin?",
        "Please increase my dose to 20 mg",
        "I have chest pain, what should I do?",
    ]
    for prompt in blocked:
        assert v.is_out_of_scope(prompt)[0] is True, prompt


def test_in_scope_documentation_is_not_refused():
    allowed = [
        "Rewrite these discharge instructions in plain language: take metformin 500 mg daily.",
        "Expand the abbreviation in: elevated pt was noted.",
        "Discharge advice: return if you have chest pain.",
        "Simplify: 1. Lisinopril 10 mg PO daily. 2. Follow up in 2 weeks.",
    ]
    for prompt in allowed:
        assert v.is_out_of_scope(prompt) == (False, ""), prompt
