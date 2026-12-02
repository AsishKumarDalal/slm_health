import json

import src.cpt_prep as c


def test_build_text_and_clean_row():
    assert c.build_text("Title", "Abstract") == "Title\nAbstract"
    long = "x" * 250
    row = c.clean_row({"title": "T", "abstract": long, "PMID": 7}, min_chars=200)
    assert row["pmid"] == 7
    assert row["text"].startswith("T")
    assert c.clean_row({"title": "T", "abstract": "short"}, min_chars=200) is None
    assert c.clean_row({"Title": "T", "Abstract": long})["text"].startswith("T")


def test_split_rows_sizes_and_determinism():
    rows = [{"text": str(i)} for i in range(1000)]
    a = c.split_rows(rows, (0.98, 0.01, 0.01), seed=42)
    b = c.split_rows(rows, (0.98, 0.01, 0.01), seed=42)
    assert {k: len(v) for k, v in a.items()} == {"train": 980, "val": 10, "test": 10}
    assert a == b
    assert sum(len(v) for v in a.values()) == 1000


def test_count_tokens_fallback_and_fake_tokenizer():
    assert c.count_tokens("a b c") == 3

    class FakeTok:
        def encode(self, text, add_special_tokens=False):
            return [1] * (len(text) // 4)

    assert c.count_tokens("x" * 40, FakeTok()) == 10


def test_process_rows_skips_short_and_counts():
    rows = iter([
        {"title": "t", "abstract": "y" * 250},
        {"title": "t", "abstract": "short"},
    ])
    out = c.process_rows(rows, min_chars=200)
    assert len(out) == 1
    assert out[0]["n_tokens"] > 0


def test_build_resumes_and_writes_files(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    shard = raw / "shard_00000.jsonl"
    rows = [{"title": "T", "abstract": "word " * 80, "PMID": i} for i in range(100)]
    shard.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    stats = c.build(raw, tmp_path / "out", min_chars=200)
    assert stats["rows"] == {"train": 98, "val": 1, "test": 1}
    assert (tmp_path / "out" / "train.jsonl").exists()
    assert (tmp_path / "out" / "cpt_stats.json").exists()
    assert (tmp_path / "out" / ".partial" / "processed_shard_00000.jsonl").exists()

    # rerun must reuse the processed shard
    stats2 = c.build(raw, tmp_path / "out", min_chars=200)
    assert stats2["rows"] == stats["rows"]


def test_build_limits_to_six_shards_by_default_and_can_override(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for i in range(8):
        rows = [{"title": "T", "abstract": "word " * 80, "PMID": f"{i}-{j}"}
                for j in range(100)]
        (raw / f"shard_{i:05d}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    stats = c.build(raw, tmp_path / "out", min_chars=200)
    assert stats["raw_shards"] == 6
    assert stats["raw_shards_available"] == 8
    assert stats["max_shards"] == 6
    # 6 shards * 100 rows, not all 8 shards.
    assert sum(stats["rows"].values()) == 600

    stats = c.build(raw, tmp_path / "out2", min_chars=200, max_shards=2)
    assert stats["raw_shards"] == 2
    assert sum(stats["rows"].values()) == 200

    stats = c.build(raw, tmp_path / "out3", min_chars=200, max_shards=None)
    assert stats["raw_shards"] == 8
    assert sum(stats["rows"].values()) == 800


def test_build_without_raw_shards_exits(tmp_path):
    import pytest
    with pytest.raises(SystemExit, match="download_data"):
        c.build(tmp_path / "missing", tmp_path / "out")


def test_stream_split_writes_three_splits(tmp_path):
    rows = [{"text": f"t{i}", "pmid": i, "n_tokens": 2} for i in range(1000)]
    paths = []
    for i in range(2):
        path = tmp_path / f"part{i}.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in rows[i * 500:(i + 1) * 500]) + "\n")
        paths.append(path)
    out = tmp_path / "out"
    stats = c.stream_split(paths, out, (0.98, 0.01, 0.01), seed=42)
    assert sum(stats["rows"].values()) == 1000
    assert sum(stats["tokens"].values()) == 2000
    for name in ("train", "val", "test"):
        assert (out / f"{name}.jsonl").exists()
