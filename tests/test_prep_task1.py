import csv
import json

import src.prep_task1 as p


def _write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["text", "location", "label"])
        writer.writeheader()
        writer.writerows(rows)


def _mixed_rows():
    return [
        {"text": "the patient took pt for rehab", "location": 3,
         "label": "physical therapy"},
        {"text": "elevated pt was noted", "location": 1,
         "label": "prothrombin time"},
        {"text": "she has dhf now", "location": 2,
         "label": "dengue hemorrhagic fever"},
        {"text": "bad location", "location": 99, "label": "x"},
        {"text": "", "location": 0, "label": "x"},
        {"text": "text", "location": 0, "label": ""},
    ]


def test_read_medal_csv_drops_bad_rows(tmp_path):
    path = tmp_path / "train.csv"
    _write_csv(path, _mixed_rows())
    rows, dropped = p.read_medal_csv(path)
    assert len(rows) == 3
    assert dropped["bad_location"] == 1
    assert dropped["empty_text"] == 1
    assert dropped["empty_label"] == 1
    assert rows[0]["abbr"] == "pt"


def test_read_medal_csv_accepts_official_uppercase_header(tmp_path):
    path = tmp_path / "train.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["ABSTRACT_ID", "TEXT", "LOCATION", "LABEL"])
        writer.writeheader()
        writer.writerow({
            "ABSTRACT_ID": 1, "TEXT": "the patient took pt for rehab",
            "LOCATION": 3, "LABEL": "physical therapy",
        })

    rows, dropped = p.read_medal_csv(path)
    assert dropped == {}
    assert rows == [{
        "text": "the patient took pt for rehab", "location": 3,
        "label": "physical therapy", "abbr": "pt",
    }]


def test_ambiguity_map_and_filter(tmp_path):
    path = tmp_path / "train.csv"
    _write_csv(path, _mixed_rows())
    rows, _ = p.read_medal_csv(path)
    ambiguous = p.ambiguity_map(rows)
    assert set(ambiguous) == {"pt"}
    kept = p.filter_ambiguous(rows, ambiguous)
    assert {r["abbr"] for r in kept} == {"pt"}
    assert len(kept) == 2


def test_chat_and_eval_formats():
    row = {"text": "elevated pt was noted", "abbr": "pt", "label": "prothrombin time"}
    chat = p.to_chat(row, "train", 7)
    assert chat["id"] == "medal_train_000007"
    assert chat["task"] == "task1"
    assert chat["messages"][-1] == {"role": "assistant", "content": "prothrombin time"}
    assert "Abbreviation: pt" in chat["messages"][1]["content"]

    ev = p.to_eval(row, "test", 501)
    assert ev == {
        "id": "medal_test_000501", "input": "elevated pt was noted",
        "abbr": "pt", "gold": "prothrombin time", "ambiguous": True,
    }


def test_abbr_statistics():
    rows = [
        {"abbr": "pt", "label": "physical therapy"},
        {"abbr": "pt", "label": "prothrombin time"},
        {"abbr": "pt", "label": "prothrombin time"},
    ]
    counts, top = p.abbr_statistics(rows)
    assert counts == {"pt": 3}
    assert top == {"pt": "prothrombin time"}


def test_build_end_to_end(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    _write_csv(raw / "train.csv", _mixed_rows())
    _write_csv(raw / "valid.csv", _mixed_rows())
    test_rows = []
    for i in range(1200):
        text = "elevated pt was noted" if i % 2 else "the patient took pt for rehab"
        test_rows.append({"text": text, "location": 1 if i % 2 else 3,
                          "label": "prothrombin time" if i % 2 else "physical therapy"})
    _write_csv(raw / "test.csv", test_rows)

    config = {
        "seed": 42,
        "paths": {
            "raw_train": str(raw / "train.csv"),
            "raw_valid": str(raw / "valid.csv"),
            "raw_test": str(raw / "test.csv"),
            "out_dir": str(tmp_path / "processed" / "task1"),
            "eval_dir": str(tmp_path / "eval"),
        },
        "targets": {"train": 10, "valid": 10, "test": 1200},
        "bench_slice": {"start": 500, "end": 1000},
    }
    stats = p.build(config)

    out = tmp_path / "processed" / "task1"
    train = [json.loads(line) for line in (out / "medal_train.jsonl").read_text().splitlines()]
    assert len(train) == 2  # only the two ambiguous pt rows survived
    assert {r["id"] for r in train} == {"medal_train_000000", "medal_train_000001"}

    bench = [json.loads(line) for line in (tmp_path / "eval" / "test_500.jsonl").read_text().splitlines()]
    assert len(bench) == 500
    assert all(r["abbr"] == "pt" for r in bench)
    assert len({r["id"] for r in bench}) == 500

    assert json.loads((out / "abbr_freq.json").read_text()) == {"pt": 2}
    assert json.loads((out / "abbr_top_expansion.json").read_text())["pt"] in {
        "physical therapy", "prothrombin time"}
    assert stats["ambiguous_abbreviations"] == 1
    assert stats["sampled_rows"]["test"] == 1200
    assert stats["bench_slice"]["n"] == 500
