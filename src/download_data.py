"""Download raw datasets and write provenance manifests.

Input : network access to Hugging Face datasets (public, no login).
Output: data/raw/medal/{train,valid,test}.csv          + MANIFEST.json
        data/raw/mtsamples/mtsamples.csv               + MANIFEST.json
        data/raw/pubmed/shard_*.jsonl                  + MANIFEST.json  (only --with-cpt)

Run: python -m src.download_data [--with-cpt] [--force] [--raw-dir data/raw]

Every source is public: MeDAL (CC-BY-4.0), MTSamples (HF Apache-2.0 tag / Kaggle
CC0 / site "reference only"), PubMed subset (CC0-1.0). No login-walled data.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Iterable, Iterator

from src.slm_health.data_utils import sha256, write_json, write_jsonl

MEDAL = {
    "name": "McGill-NLP/medal",
    "url": "https://huggingface.co/datasets/McGill-NLP/medal",
    "archive_url": (
        "https://huggingface.co/datasets/McGill-NLP/medal/resolve/main/"
        "data/pretrain_subset.zip"
    ),
    "licence": "CC-BY-4.0 (paper)",
    "splits": ("train", "valid", "test"),
}
MTSAMPLES = {
    "name": "harishnair04/mtsamples",
    "url": "https://huggingface.co/datasets/harishnair04/mtsamples",
    "licence": (
        "Apache-2.0 (HF dataset tag; README empty) | CC0 (Kaggle original) | "
        "source site: reference purpose only"
    ),
    "splits": ("train",),
}
PUBMED = {
    "name": "slinusc/PubMedAbstractsSubset",
    "url": "https://huggingface.co/datasets/slinusc/PubMedAbstractsSubset",
    "licence": "CC0-1.0",
    "rows": 2_392_165,
}
PUBMED_SHARD_SIZE = 200_000


# --------------------------------------------------------------------------- #
# pure helpers (unit-tested offline)
# --------------------------------------------------------------------------- #
def manifest_payload(name: str, source_url: str, licence: str,
                     rows: dict[str, int], files: dict[str, dict],
                     downloaded_at: str | None = None) -> dict:
    """Provenance record written next to each dataset."""
    return {
        "name": name,
        "source_url": source_url,
        "downloaded_at": downloaded_at or dt.date.today().isoformat(),
        "licence": licence,
        "rows": rows,
        "files": files,
    }


def describe_files(paths: Iterable[str | Path]) -> dict[str, dict]:
    """{filename: {sha256, bytes}} for the manifest."""
    out: dict[str, dict] = {}
    for path in paths:
        path = Path(path)
        out[path.name] = {"sha256": sha256(path), "bytes": path.stat().st_size}
    return out


def write_csv_rows(rows: list[dict], path: str | Path,
                   fieldnames: list[str] | None = None) -> Path:
    """Atomically write rows to CSV; takes the header from the first row."""
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = fieldnames or list(rows[0].keys())
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)
    return path


def write_jsonl_shards(rows: Iterable[dict], out_dir: str | Path,
                       shard_size: int = PUBMED_SHARD_SIZE,
                       prefix: str = "shard") -> list[Path]:
    """Stream rows into ``<prefix>_00000.jsonl`` ... shards (no full-file RAM need)."""
    if shard_size <= 0:
        raise ValueError("shard_size must be positive")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    buf: list[dict] = []

    def flush() -> None:
        if not buf:
            return
        path = out_dir / f"{prefix}_{len(paths):05d}.jsonl"
        write_jsonl(buf, path)
        paths.append(path)
        buf.clear()

    for row in rows:
        buf.append(row)
        if len(buf) >= shard_size:
            flush()
    flush()
    return paths


def count_csv_rows(path: str | Path) -> int:
    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        next(reader, None)  # header
        return sum(1 for _ in reader)


def _require_datasets():
    try:
        import datasets  # lazy: not installed on the CPU-only dev box
    except ImportError as exc:  # pragma: no cover - depends on machine
        raise SystemExit(
            "the `datasets` package is required to download data. "
            "Run this on the GPU box: pip install -r requirements.txt"
        ) from exc
    return datasets.load_dataset


def _export_split(split, path: Path) -> None:
    """Write an HF split to CSV atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    split.to_csv(str(tmp))
    os.replace(tmp, path)


# --------------------------------------------------------------------------- #
# dataset downloaders
# --------------------------------------------------------------------------- #
def _download_with_progress(url: str, dest: str | Path) -> Path:
    """Stream ``url`` to ``dest`` with Range resume and coarse progress prints."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    start = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": "slm_health-downloader"}
    if start:
        headers["Range"] = f"bytes={start}-"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp:
        resumed = start and getattr(resp, "status", 200) == 206
        if start and not resumed:
            start = 0
            part.unlink(missing_ok=True)
        length = resp.headers.get("Content-Length", "")
        total = start + int(length) if length.isdigit() else 0
        done = start
        next_pct = 10
        with open(part, "ab" if resumed else "wb") as fh:
            while True:
                chunk = resp.read(8 * 1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                if total:
                    pct = int(done * 100 / total)
                    if pct >= next_pct:
                        print(f"[medal] downloading {pct}% "
                              f"({done / 1e9:.1f}/{total / 1e9:.1f} GB)")
                        next_pct = (pct // 10 + 1) * 10
    os.replace(part, dest)
    return dest


def _extract_medal_archive(archive: str | Path, out_dir: str | Path) -> None:
    """Extract only the three official MeDAL CSV splits from the zip."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    wanted = {f"{split}.csv" for split in MEDAL["splits"]}
    written: set[str] = set()
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            name = Path(info.filename).name
            if name not in wanted:
                continue
            tmp = out / f"{name}.tmp"
            with zf.open(info) as src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
            os.replace(tmp, out / name)
            written.add(name)
    missing = wanted - written
    if missing:
        raise SystemExit(f"[medal] archive missing splits: {sorted(missing)}")


def download_medal(raw_dir: str | Path, force: bool = False, loader=None,
                   out_dir: str | Path | None = None) -> dict:
    """Download MeDAL CSVs; ``out_dir`` overrides ``<raw_dir>/medal``.

    The HF repo still ships a loading script, which ``datasets`` no longer
    supports. By default we therefore stream the official pretrain zip and
    extract ``train.csv`` / ``valid.csv`` / ``test.csv`` directly. The
    ``loader`` seam remains for offline tests and alternate mirrors.
    """
    out = Path(out_dir) if out_dir is not None else Path(raw_dir) / "medal"
    targets = {s: out / f"{s}.csv" for s in MEDAL["splits"]}
    present = all(p.exists() and p.stat().st_size > 0 for p in targets.values())

    if present and not force:
        print("[medal] files already present — skip download")
    elif loader is not None:
        dataset = loader(MEDAL["name"])
        available = dict(dataset)
        for split in MEDAL["splits"]:
            key = split
            if key not in available and split == "valid":
                key = "validation"
            if key not in available:
                raise SystemExit(f"[medal] split {split!r} not in {list(available)}")
            _export_split(available[key], targets[split])
            print(f"[medal] wrote {targets[split]} ({len(available[key])} rows)")
    else:
        archive = out / ".pretrain_subset.zip"
        if force:
            archive.unlink(missing_ok=True)
        if not archive.exists() or archive.stat().st_size == 0:
            print(f"[medal] downloading official pretrain archive "
                  f"(~2.1 GB) from {MEDAL['archive_url']}")
            _download_with_progress(MEDAL["archive_url"], archive)
        _extract_medal_archive(archive, out)
        archive.unlink(missing_ok=True)
        print(f"[medal] extracted {', '.join(sorted(p.name for p in targets.values()))}")

    rows = {s: count_csv_rows(p) for s, p in targets.items()}
    payload = manifest_payload(
        MEDAL["name"], MEDAL["url"], MEDAL["licence"], rows,
        describe_files(targets.values()),
    )
    write_json(out / "MANIFEST.json", payload)
    print(f"[medal] rows: {rows}")
    return payload


def download_mtsamples(raw_dir: str | Path, force: bool = False, loader=None,
                       out_dir: str | Path | None = None) -> dict:
    """Download MTSamples; ``out_dir`` overrides ``<raw_dir>/mtsamples``."""
    out = Path(out_dir) if out_dir is not None else Path(raw_dir) / "mtsamples"
    target = out / "mtsamples.csv"

    if target.exists() and target.stat().st_size > 0 and not force:
        print("[mtsamples] file already present — skip download")
    else:
        dataset = (loader or _require_datasets())(MTSAMPLES["name"])
        available = dict(dataset)
        split = "train" if "train" in available else next(iter(available))
        _export_split(available[split], target)
        print(f"[mtsamples] wrote {target} ({len(available[split])} rows)")

    rows = {"train": count_csv_rows(target)}
    payload = manifest_payload(
        MTSAMPLES["name"], MTSAMPLES["url"], MTSAMPLES["licence"], rows,
        describe_files([target]),
    )
    write_json(out / "MANIFEST.json", payload)
    print(f"[mtsamples] rows: {rows}")
    return payload


def download_pubmed(raw_dir: str | Path, force: bool = False, loader=None,
                    out_dir: str | Path | None = None) -> dict:
    """Download PubMed shards.

    ``out_dir`` overrides the default ``<raw_dir>/pubmed`` target so pipelines
    with a custom CPT path can download straight into the configured directory.
    """
    out = Path(out_dir) if out_dir is not None else Path(raw_dir) / "pubmed"
    shards = sorted(out.glob("shard_*.jsonl"))

    if shards and not force:
        print(f"[pubmed] {len(shards)} shards already present — skip download")
    else:
        for old in shards:
            old.unlink()
        dataset = (loader or _require_datasets())(PUBMED["name"], split="train")

        def rows_iter() -> Iterator[dict]:
            for row in dataset:
                yield {
                    "title": row.get("title") or row.get("Title") or "",
                    "abstract": row.get("abstract") or row.get("Abstract") or "",
                    "PMID": row.get("PMID") or row.get("pmid"),
                }

        shards = write_jsonl_shards(rows_iter(), out, PUBMED_SHARD_SIZE)
        print(f"[pubmed] wrote {len(shards)} shards under {out}")

    rows = {"train": sum(count_csv_rows_like(p) for p in shards)}
    payload = manifest_payload(
        PUBMED["name"], PUBMED["url"], PUBMED["licence"], rows,
        describe_files(shards),
    )
    write_json(out / "MANIFEST.json", payload)
    print(f"[pubmed] rows: {rows}")
    return payload


def count_csv_rows_like(path: str | Path) -> int:
    """Count non-empty lines in a JSONL file (used for the PubMed manifest)."""
    with open(path, "r", encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download public datasets + manifests")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--with-cpt", action="store_true",
                        help="also download the PubMed CPT corpus (~3.5 GB)")
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    args = parser.parse_args(argv)

    download_medal(args.raw_dir, force=args.force)
    download_mtsamples(args.raw_dir, force=args.force)
    if args.with_cpt:
        download_pubmed(args.raw_dir, force=args.force)
    else:
        print("[pubmed] skipped (pass --with-cpt to download the CPT corpus)")
    print("[download_data] done")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
