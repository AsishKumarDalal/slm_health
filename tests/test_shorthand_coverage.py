import csv
import json

import src.shorthand_coverage as sc


def test_target_abbrs_union_case_insensitive():
    items = [{"abbr": "od"}, {"abbr": "K/C/O"}, {"abbr": ""}, {}]
    targets = sc.target_abbrs(["OD", "BD", ""], items)
    assert targets == ["BD", "K/C/O", "OD"]
    # case-insensitive uniqueness is checked by the scanner, display keeps input case
    assert len(targets) == 3


def test_scan_counts_and_labels():
    rows = [
        {"text": "tab x od", "location": 2, "label": "once daily"},
        {"text": "tab x od", "location": 2, "label": "right eye"},
        {"text": "k/c/o dm", "location": 0, "label": "known case of"},
        {"text": "bad", "location": 9, "label": "x"},
        {"text": "tab y bd", "location": 2, "label": "twice a day"},
    ]
    scan = sc.scan_medal_rows(rows, ["OD", "K/C/O"])
    assert scan["counts"]["od"] == 2
    assert scan["counts"]["k/c/o"] == 1
    assert scan["labels"]["od"]["once daily"] == 1
    assert scan["skipped"] == 1


def test_scan_accepts_official_uppercase_rows():
    rows = [{"TEXT": "tab x od", "LOCATION": "2", "LABEL": "once daily"}]
    scan = sc.scan_medal_rows(rows, ["OD"])
    assert scan["counts"]["od"] == 1
    assert scan["labels"]["od"]["once daily"] == 1


def test_build_coverage_rows():
    rows = sc.build_coverage_rows(
        counts={"od": 2, "k/c/o": 0},
        labels={"od": {"once daily": 2}},
        indian_items=[{"abbr": "OD"}, {"abbr": "K/C/O"}],
        targets=["OD", "K/C/O", "BD"],
    )
    by_abbr = {r["abbr"]: r for r in rows}
    assert by_abbr["OD"]["in_medal"] is True
    assert by_abbr["OD"]["in_indian_100"] is True
    assert by_abbr["OD"]["top_labels"] == "once daily (2)"
    assert by_abbr["K/C/O"]["in_medal"] is False
    assert by_abbr["BD"]["in_indian_100"] is False


def test_render_markdown_summary():
    rows = sc.build_coverage_rows(
        counts={"od": 2}, labels={"od": {"once daily": 2}},
        indian_items=[{"abbr": "OD"}, {"abbr": "K/C/O"}],
        targets=["OD", "K/C/O"],
    )
    md = sc.render_markdown(rows)
    assert "| Abbr | In MeDAL train? |" in md
    assert "| OD | yes | 2 | once daily (2) | yes |" in md
    assert "MeDAL covers 1/2 shorthand items" in md
    assert "1 are effectively zero-shot" in md


def test_main_writes_report(tmp_path):
    medal = tmp_path / "train.csv"
    with open(medal, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["text", "location", "label"])
        w.writeheader()
        w.writerow({"text": "tab x od", "location": 2, "label": "once daily"})
    indian = tmp_path / "indian.jsonl"
    indian.write_text(json.dumps({"abbr": "OD", "gold": "once daily"}) + "\n"
                      + json.dumps({"abbr": "BD", "gold": "twice a day"}) + "\n")
    out = tmp_path / "results" / "coverage.md"

    sc.main(["--medal", str(medal), "--indian", str(indian), "--out", str(out)])
    text = out.read_text()
    assert "| OD | yes | 1 | once daily (1) | yes |" in text
    assert "| BD | no | 0 | — | yes |" in text


def test_main_missing_medal_exits(tmp_path):
    import pytest
    with pytest.raises(SystemExit, match="download_data"):
        sc.main(["--medal", str(tmp_path / "nope.csv"),
                 "--out", str(tmp_path / "o.md")])
