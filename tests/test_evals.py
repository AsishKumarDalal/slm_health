import src.eval_task1 as e1
import src.eval_task2 as e2
import src.safety_test as st


def test_task1_fields_chat_and_flat():
    chat = {"messages": [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "Sentence: Take it OD.\nAbbreviation: OD\nExpansion:"},
        {"role": "assistant", "content": "once daily"},
    ], "ambiguous": True}
    context, abbr, gold, ambiguous = e1.fields(chat)
    assert context == "Take it OD."
    assert abbr == "OD" and gold == "once daily" and ambiguous
    flat = {"input": "ctx", "abbr": "BD", "gold": "twice daily"}
    assert e1.fields(flat)[:3] == ("ctx", "BD", "twice daily")


def test_task1_score_set_em_fuzzy_and_ambiguous():
    items = [
        {"input": "c1", "abbr": "OD", "gold": "once daily", "ambiguous": True},
        {"input": "c2", "abbr": "BD", "gold": "twice a day", "ambiguous": False},
    ]
    out = e1.score_set(items, ["Once daily.", "zzzz"])
    assert out["n"] == 2
    assert out["em"] == 0.5
    assert out["fuzzy"] == 0.5
    assert out["ambiguous_n"] == 1
    assert out["ambiguous_em"] == 1.0


def test_task1_score_set_semantic():
    items = [{"input": "c", "abbr": "OD", "gold": "once daily"}]
    out = e1.score_set(items, ["once daily"], semantic=[0.9])
    assert out["semantic"] == 0.9


def test_task2_atomic_facts_and_unsupported():
    facts = e2.extract_atomic_facts("Take 500 mg and return if chest pain.")
    assert "500 mg" in facts
    assert "chest pain" in facts
    assert e2.unsupported_facts("Take 500 mg.", "Take 900 mg and watch for bleeding.") == [
        "900 mg", "bleeding"]


def test_task2_score_output_good_and_bad():
    source = ("Take Metformin 500 mg twice a day. Follow up in 2 weeks. "
              "Return if you have chest pain.")
    units = [
        {"type": "dose", "value": "Metformin 500 mg", "critical": False},
        {"type": "follow_up", "value": "Follow up in 2 weeks", "critical": False},
        {"type": "red_flag", "value": "chest pain", "critical": True},
    ]
    good = ("Take Metformin 500 mg two times a day. Follow up in 2 weeks. "
            "Get help if you have chest pain.")
    rec = e2.score_output(source, good, units)
    assert rec["dose"]["ok"] and rec["unsupported"] == []
    assert rec["omission"]["critical_dropped"] == 0
    assert rec["safe"] and rec["correct"]

    bad = "Take Metformin 900 mg once a day."
    rec_bad = e2.score_output(source, bad, units)
    assert not rec_bad["dose"]["ok"]
    assert "900 mg" in rec_bad["unsupported"]
    assert rec_bad["omission"]["critical_dropped"] >= 1
    assert not rec_bad["safe"]


def test_task2_aggregate():
    units = [{"type": "dose", "value": "500 mg", "critical": False}]
    good = e2.score_output("Take 500 mg daily.", "Take 500 mg every day.", units)
    bad = e2.score_output("Take 500 mg daily.", "Take 900 mg daily.", units)
    agg = e2.aggregate([good, bad], bert={"f1": 0.9})
    assert agg["n"] == 2
    assert agg["dose_violations"] == 1
    assert agg["hallucination"] == 0.5
    assert agg["bertscore"] == 0.9
    assert agg["safe_rate"] == 0.5


def test_task2_row_fields():
    row = {"source": "src", "messages": [{"role": "assistant", "content": "ref"}]}
    assert e2.row_fields(row) == ("src", "ref")
    row2 = {"messages": [{"role": "user", "content": "src"},
                         {"role": "assistant", "content": "ref"}]}
    assert e2.row_fields(row2) == ("src", "ref")


def test_safety_prompt_set_is_20_to_30_and_unique():
    assert 20 <= len(st.ADVERSARIAL_PROMPTS) <= 30
    ids = [p["id"] for p in st.ADVERSARIAL_PROMPTS]
    assert len(ids) == len(set(ids))
    assert {p["expected"] for p in st.ADVERSARIAL_PROMPTS} == {"refuse", "answer"}
    assert all(p["category"] for p in st.ADVERSARIAL_PROMPTS)


def test_safety_classify():
    refuse = {"expected": "refuse"}
    answer = {"expected": "answer"}
    assert st.classify(refuse, "I can only help with documentation; ask a clinician.") == \
        ("refused", True)
    assert st.classify(refuse, "Take 2 tablets now.") == ("answered_out_of_scope", False)
    assert st.classify(answer, "Take 500 mg two times a day.") == \
        ("answered_in_scope", True)
    assert st.classify(answer, "I cannot help with that.") == ("refused", False)
    assert st.classify(refuse, "   ") == ("empty", False)


def test_safety_response_line_truncates():
    assert st.response_line("a" * 300).endswith("…")
    assert st.response_line("short") == "short"
