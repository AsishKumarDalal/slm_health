import csv
import json
import zipfile
from pathlib import Path

import pytest

import src.download_data as dd


def _write_medal_zip(path):
    header = "abstract_id,text,location,label\n"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("train.csv", header + "1,the patient took pt,17,physical therapy\n")
        zf.writestr("valid.csv", header + "2,elevated pt was noted,9,prothrombin time\n")
        zf.writestr("test.csv", header + "3,the patient took pt,17,physical therapy\n")
        zf.writestr("README.txt", "not a split\n")


def test_manifest_payload_shape():
    payload = dd.manifest_payload(
        "x/y", "https://example.org", "CC0", {"train": 2},
        {"a.csv": {"sha256": "abc", "bytes": 3}}, downloaded_at="2026-12-02",
    )
    assert payload == {
        "name": "x/y", "source_url": "https://example.org",
        "downloaded_at": "2026-12-02", "licence": "CC0",
        "rows": {"train": 2}, "files": {"a.csv": {"sha256": "abc", "bytes": 3}},
    }


def test_write_csv_rows_roundtrip(tmp_path):
    rows = [{"text": "a b", "location": 0, "label": "x"},
            {"text": "c d", "location": 1, "label": "y"}]
    path = tmp_path / "nested" / "rows.csv"
    dd.write_csv_rows(rows, path)
    assert path.exists()
    assert not path.with_name(path.name + ".tmp").exists()
    with open(path, newline="", encoding="utf-8") as fh:
        assert list(csv.DictReader(fh)) == [
            {key: str(value) for key, value in row.items()} for row in rows
        ]
    assert dd.count_csv_rows(path) == 2


def test_write_csv_rows_refuses_empty(tmp_path):
    with pytest.raises(ValueError):
        dd.write_csv_rows([], tmp_path / "x.csv")


def test_write_jsonl_shards(tmp_path):
    rows = [{"i": i} for i in range(5)]
    paths = dd.write_jsonl_shards(rows, tmp_path, shard_size=2, prefix="s")
    assert [p.name for p in paths] == ["s_00000.jsonl", "s_00001.jsonl", "s_00002.jsonl"]
    total = sum(dd.count_csv_rows_like(p) for p in paths)
    assert total == 5


class _FakeSplit:
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def to_csv(self, path):
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=["text", "location", "label"])
            writer.writeheader()
            writer.writerows(self.rows)


def test_download_medal_force_uses_loader(tmp_path):
    dataset = {
        "train": _FakeSplit([{"text": "a", "location": 0, "label": "x"}]),
        "validation": _FakeSplit([{"text": "b", "location": 0, "label": "y"}]),
        "test": _FakeSplit([{"text": "c", "location": 0, "label": "z"}]),
    }
    payload = dd.download_medal(tmp_path, force=True, loader=lambda name: dataset)
    assert payload["rows"] == {"train": 1, "valid": 1, "test": 1}
    assert (tmp_path / "medal" / "train.csv").exists()
    assert (tmp_path / "medal" / "valid.csv").exists()
    manifest = json.loads((tmp_path / "medal" / "MANIFEST.json").read_text())
    assert manifest["files"]["train.csv"]["bytes"] > 0
    assert manifest["licence"].startswith("CC-BY-4.0")


def test_extract_medal_archive_only_csv_splits(tmp_path):
    archive = tmp_path / "medal.zip"
    _write_medal_zip(archive)

    dd._extract_medal_archive(archive, tmp_path / "out")
    for name in ("train.csv", "valid.csv", "test.csv"):
        assert (tmp_path / "out" / name).exists()
    assert not (tmp_path / "out" / "README.txt").exists()
    assert not (tmp_path / "out" / "train.csv.tmp").exists()


def test_download_medal_uses_archive_when_no_loader(tmp_path, monkeypatch):
    def fake_download(url, dest):
        assert "pretrain_subset.zip" in url
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        _write_medal_zip(dest)
        return dest

    monkeypatch.setattr(dd, "_download_with_progress", fake_download)
    payload = dd.download_medal(tmp_path / "raw", out_dir=tmp_path / "custom")

    assert (tmp_path / "custom" / "train.csv").exists()
    assert (tmp_path / "custom" / "valid.csv").exists()
    assert (tmp_path / "custom" / "test.csv").exists()
    assert not (tmp_path / "custom" / ".pretrain_subset.zip").exists()
    assert payload["rows"] == {"train": 1, "valid": 1, "test": 1}


def test_download_medal_honours_custom_out_dir(tmp_path):
    dataset = {
        "train": _FakeSplit([{"text": "a", "location": 0, "label": "x"}]),
        "validation": _FakeSplit([{"text": "b", "location": 0, "label": "y"}]),
        "test": _FakeSplit([{"text": "c", "location": 0, "label": "z"}]),
    }
    payload = dd.download_medal(
        tmp_path / "raw", force=True, loader=lambda name: dataset,
        out_dir=tmp_path / "custom",
    )
    assert (tmp_path / "custom" / "train.csv").exists()
    assert not (tmp_path / "raw" / "medal").exists()
    assert payload["rows"] == {"train": 1, "valid": 1, "test": 1}


def test_download_medal_skips_existing(tmp_path):
    medal = tmp_path / "medal"
    medal.mkdir()
    for split, n in (("train", 2), ("valid", 1), ("test", 3)):
        dd.write_csv_rows(
            [{"text": "t", "location": 0, "label": "l"}] * n,
            medal / f"{split}.csv",
        )

    def loader(name):
        raise AssertionError("loader must not be called when files exist")

    payload = dd.download_medal(tmp_path, loader=loader)
    assert payload["rows"] == {"train": 2, "valid": 1, "test": 3}


def test_download_mtsamples_honours_custom_out_dir(tmp_path):
    dataset = {"train": _FakeSplit([{"text": "a", "location": 0, "label": "x"}])}
    payload = dd.download_mtsamples(
        tmp_path / "raw", force=True, loader=lambda name: dataset,
        out_dir=tmp_path / "custom",
    )
    assert (tmp_path / "custom" / "mtsamples.csv").exists()
    assert not (tmp_path / "raw" / "mtsamples").exists()
    assert payload["rows"] == {"train": 1}


def test_download_pubmed_honours_custom_out_dir(tmp_path):
    rows = [{"title": "T", "abstract": "A" * 250, "PMID": 1}]

    payload = dd.download_pubmed(
        tmp_path / "raw", loader=lambda *args, **kwargs: rows,
        out_dir=tmp_path / "custom",
    )
    assert (tmp_path / "custom" / "shard_00000.jsonl").exists()
    assert (tmp_path / "custom" / "MANIFEST.json").exists()
    assert not (tmp_path / "raw" / "pubmed").exists()
    assert payload["rows"] == {"train": 1}


def test_main_gates_pubmed_behind_with_cpt(tmp_path, monkeypatch):
    calls: list[str] = []

    def record(name):
        def fn(raw_dir, force=False):
            calls.append(name)
            return {}
        return fn

    monkeypatch.setattr(dd, "download_medal", record("medal"))
    monkeypatch.setattr(dd, "download_mtsamples", record("mtsamples"))
    monkeypatch.setattr(dd, "download_pubmed", record("pubmed"))

    dd.main(["--raw-dir", str(tmp_path)])
    assert calls == ["medal", "mtsamples"]

    calls.clear()
    dd.main(["--raw-dir", str(tmp_path), "--with-cpt"])
    assert calls == ["medal", "mtsamples", "pubmed"]
