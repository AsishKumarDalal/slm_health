import csv

import src.prep_task2 as p


def _write_mtsamples(path, rows):
    fields = ["Unnamed: 0", "description", "medical_specialty", "sample_name",
              "transcription", "keywords"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def test_clean_transcription_strips_boilerplate():
    text = "Take 10 mg daily.\nNOTE: These transcribed medical transcription sample reports are provided for reference only.\n"
    out = p.clean_transcription(text)
    assert "reference only" not in out
    assert out.startswith("Take 10 mg")


def test_read_mtsamples_ids_and_dedup(tmp_path):
    path = tmp_path / "mts.csv"
    _write_mtsamples(path, [
        {"Unnamed: 0": 3, "description": "d", "medical_specialty": "Cardiology",
         "sample_name": "s", "transcription": "Take 10 mg daily." * 10, "keywords": ""},
        {"Unnamed: 0": 4, "description": "d", "medical_specialty": "Cardiology",
         "sample_name": "s", "transcription": "Take 10 mg daily." * 10, "keywords": ""},
        {"Unnamed: 0": 5, "description": "d", "medical_specialty": "Cardiology",
         "sample_name": "s", "transcription": "", "keywords": ""},
    ])
    rows, dropped = p.read_mtsamples(path)
    assert len(rows) == 1
    assert rows[0]["id"] == "mt_3"
    assert dropped["duplicate"] == 1
    assert dropped["empty_transcription"] == 1


def test_is_instruction_bearing():
    assert p.is_instruction_bearing("Please take 5 mg daily", ["take"])
    assert p.is_instruction_bearing("no keyword but 500 mg here", [], r"\d+\s?mg")
    assert not p.is_instruction_bearing("surgical pathology report", ["discharge"])


def test_segment_blocks_respects_bounds():
    long_text = " ".join(["word"] * 900)
    blocks = p.segment_blocks(long_text, min_tokens=50, max_tokens=400)
    assert len(blocks) >= 2
    assert all(50 <= len(b.split()) <= 400 for b in blocks)
    assert p.segment_blocks("too short", min_tokens=50) == []


def test_parse_teacher_output():
    reply = ("GLOSSARY: BID = two times a day\nPO = by mouth\n"
             "REWRITE: Take the tablet by mouth two times a day.")
    glossary, rewrite = p.parse_teacher_output(reply)
    assert glossary == {"BID": "two times a day", "PO": "by mouth"}
    assert rewrite.startswith("Take the tablet")
    assert p.parse_teacher_output("no sections here") == ({}, "")


def test_build_c1_triples_filters_leakage():
    source = "Discharge: Metformin 500 mg PO BID."
    glossary = {"BID": "two times a day", "PO": "by mouth", "XX": "not present"}
    triples = p.build_c1_triples("mt_1_b0", source, glossary)
    abbrs = {t["abbr"] for t in triples}
    assert abbrs == {"BID", "PO"}
    # expansion already in the source -> leakage -> dropped
    leak = p.build_c1_triples("mt_2_b0", "Take two times a day now.", {"BID": "two times a day"})
    assert leak == []


def test_extract_content_units():
    source = ("1. Metformin 500 mg twice daily. "
              "Follow up in 2 weeks. "
              "Return if you have chest pain.")
    units = p.extract_content_units(source)
    kinds = {u["type"] for u in units}
    assert {"dose", "follow_up", "red_flag"} <= kinds
    assert any(u["critical"] for u in units if u["type"] == "red_flag")


def test_split_train_valid_and_audit():
    rows = [{"id": f"mt_{i}", "specialty": "A" if i % 2 else "B"} for i in range(200)]
    train, valid = p.split_train_valid(rows, valid_frac=0.05)
    assert len(train) + len(valid) == 200
    assert 0 < len(valid) < 30
    audit = p.mark_audit(rows, fraction=0.10, seed=42)
    assert len(audit) > 0
    assert all(row["audit"] == "pending" for row in audit)
    assert len({row["id"] for row in audit}) == len(audit)


def test_accept_good_and_bad(tmp_path):
    cfg = {"teacher": {"model": "Qwen/Qwen2.5-7B-Instruct"}}
    block = {"id": "mt_1_b0", "text": "Take Metformin 500 mg PO BID. Return if chest pain.",
             "specialty": "Endocrinology"}
    good = ("GLOSSARY: BID = two times a day\nPO = by mouth\n"
            "REWRITE: Take Metformin 500 mg by mouth two times a day. "
            "Get help if you have chest pain.")
    from collections import Counter
    rej = Counter()
    row, c1, units = p._accept(block, good, cfg, rej)
    assert row is not None and row["id"] == "mt_1_b0"
    assert {t["abbr"] for t in c1} == {"BID", "PO"}
    assert any(u["type"] == "red_flag" for u in units)

    bad = "GLOSSARY: BID = twice a day\nREWRITE: Take 900 mg by mouth twice a day."
    row2, _, _ = p._accept(block, bad, cfg, rej)
    assert row2 is None and rej["dose_integrity"] == 1
    row3, _, _ = p._accept(block, "nothing useful", cfg, rej)
    assert row3 is None and rej["parse_failure"] == 1


def test_build_dry_run(tmp_path):
    raw = tmp_path / "mtsamples.csv"
    note = ("DISCHARGE INSTRUCTIONS: Take Metformin 500 mg PO BID. "
            "Follow up in 2 weeks. Return if you have chest pain. ") * 3
    _write_mtsamples(raw, [
        {"Unnamed: 0": 0, "description": "d", "medical_specialty": "Endocrinology",
         "sample_name": "s", "transcription": note, "keywords": ""},
        {"Unnamed: 0": 1, "description": "d", "medical_specialty": "Surgery",
         "sample_name": "s",
         "transcription": "Operative report only. No patient instructions are included in this note.",
         "keywords": ""},
    ])
    cfg = {
        "seed": 42,
        "teacher": {"model": "Qwen/Qwen2.5-7B-Instruct"},
        "paths": {"raw": str(raw), "out_dir": str(tmp_path / "out"),
                  "task1_dir": str(tmp_path / "t1"), "gold_units": str(tmp_path / "g.jsonl")},
        "filters": {"min_block_tokens": 10, "max_block_tokens": 400,
                    "require_any": ["discharge"], "dose_pattern": r"\d+\s?(mg|mcg|ml|tabs?)"},
        "audit": {"fraction": 0.1},
        "translator": {"enabled": False},
    }
    stats = p.build(cfg, dry_run=True)
    assert stats["blocks"] >= 1
    assert stats["raw_rows"] == 2
    assert stats["dropped"]["not_instruction_bearing"] == 1
    assert not (tmp_path / "out").exists()


def test_split_train_valid_test_three_way():
    rows = [{"id": f"mt_{i}"} for i in range(1000)]
    train, valid, test = p.split_train_valid_test(rows, 0.05, 0.05)
    assert len(train) + len(valid) + len(test) == 1000
    assert 0 < len(valid) < 100 and 0 < len(test) < 100
    assert not ({r["id"] for r in train} & {r["id"] for r in valid})


def test_budget_capacity_scales_with_rate_and_safety():
    assert p.budget_capacity(32, 32.0, 1.0, 1.0) == 3600
    assert p.budget_capacity(32, 32.0, 1.0, 0.9) == 3240
    assert p.budget_capacity(0, 1.0, 1.0) == 0
    assert p.budget_capacity(32, 32.0, 0.0) == 0
    # a very slow calibration still keeps the sample it already paid for
    assert p.budget_capacity(32, 3200.0, 0.1, 0.9) == 32


def test_partial_store_archive_on_teacher_change(tmp_path):
    store = p.PartialStore(tmp_path / "train.jsonl")
    store.add({"id": "a", "teacher": "old/model"})
    moved = store.archive("old_model")
    assert moved == str(tmp_path / "train.old_model.bak.jsonl")
    assert store.rows == [] and store.done == set()
    assert not store.path.exists()
    assert (tmp_path / "train.old_model.bak.jsonl").exists()
