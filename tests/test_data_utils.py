import hashlib
import json
from unittest.mock import patch

import pytest

from src.slm_health import data_utils as du


def test_write_read_jsonl_roundtrip(tmp_path):
    rows = [{"a": 1, "text": "héllo"}, {"a": 2, "text": "देवनागरी"}]
    path = tmp_path / "nested" / "rows.jsonl"
    assert du.write_jsonl(rows, path) == 2
    assert du.read_jsonl(path) == rows
    assert not path.with_name(path.name + ".tmp").exists()


def test_iter_jsonl_skips_blanks_and_reports_bad_line(tmp_path):
    good = tmp_path / "good.jsonl"
    good.write_text('{"a": 1}\n\n{"a": 2}\n', encoding="utf-8")
    assert [r["a"] for r in du.iter_jsonl(good)] == [1, 2]

    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"a": 1}\nnot json\n', encoding="utf-8")
    with pytest.raises(ValueError, match="bad.jsonl:2"):
        list(du.iter_jsonl(bad))


def test_sha256_matches_hashlib(tmp_path):
    path = tmp_path / "x.bin"
    path.write_bytes(b"abc" * 1000)
    assert du.sha256(path) == hashlib.sha256(b"abc" * 1000).hexdigest()


def test_stratified_sample_is_deterministic_and_spreads(tmp_path):
    rows = [{"abbr": "od" if i % 2 else "bd", "i": i} for i in range(100)]
    a = du.stratified_sample(rows, 10, "abbr", seed=42)
    b = du.stratified_sample(rows, 10, "abbr", seed=42)
    assert [r["i"] for r in a] == [r["i"] for r in b]
    assert len(a) == 10
    assert {r["abbr"] for r in a} == {"od", "bd"}


def test_stratified_sample_returns_all_when_n_too_large():
    rows = [{"k": 1}, {"k": 2}]
    assert du.stratified_sample(rows, 99, "k") == rows


def test_safe_num_proc_reserves_cores():
    with patch("os.cpu_count", return_value=4):
        assert du.safe_num_proc() == 3
        assert du.safe_num_proc(reserve=2) == 2
        assert du.safe_num_workers() == 2
    with patch("os.cpu_count", return_value=2):
        assert du.safe_num_proc() == 1
        assert du.safe_num_workers() == 1
    with patch("os.cpu_count", return_value=64):
        assert du.safe_num_proc() == 8  # capped


def test_exists_nonempty_file_and_dir(tmp_path):
    assert not du.exists_nonempty(tmp_path / "nope")
    empty = tmp_path / "empty.txt"
    empty.write_text("")
    assert not du.exists_nonempty(empty)
    full = tmp_path / "full.txt"
    full.write_text("x")
    assert du.exists_nonempty(full)
    d = tmp_path / "d"
    (d / "sub").mkdir(parents=True)
    assert not du.exists_nonempty(d)
    (d / "sub" / "f.txt").write_text("x")
    assert du.exists_nonempty(d)


def test_deep_get_and_load_yaml(tmp_path):
    cfg = {"a": {"b": 3}}
    assert du.deep_get(cfg, "a.b") == 3
    assert du.deep_get(cfg, "a.missing", "fallback") == "fallback"
    path = tmp_path / "c.yaml"
    path.write_text("a:\n  b: 3\n", encoding="utf-8")
    assert du.load_yaml(path) == cfg


def test_write_json_is_atomic_and_readable(tmp_path):
    path = tmp_path / "m.json"
    du.write_json(path, {"x": 1})
    assert json.loads(path.read_text()) == {"x": 1}
