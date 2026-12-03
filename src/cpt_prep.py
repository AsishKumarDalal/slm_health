"""Build the continued-pretraining corpus from PubMed abstracts (CPU, resumable).

Input : data/raw/pubmed/shard_*.jsonl (from download_data --with-cpt)
Output: data/processed/cpt/{train,val,test}.jsonl
        data/processed/cpt/cpt_stats.json
        data/processed/cpt/.partial/processed_XXXXX.jsonl  (resume shards)

Run: python -m src.cpt_prep [--raw-dir data/raw/pubmed] [--out-dir data/processed/cpt]
     [--max-shards 6]

Only the first `max_shards` sorted `shard_*.jsonl` inputs are used by default
(6 shards ~= half of the 12-shard PubMed subset). `max_shards=None` disables
the limit when called from Python.

No labels, no prompt — raw LM text. 98/1/1 split by seed. This is biomedical
literature, not patient notes (state that in the report).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from pathlib import Path
from typing import Iterator

from src.slm_health.data_utils import (
    read_jsonl, safe_num_proc, write_json, write_jsonl,
)
from src.slm_health.progress import doc_bar

DEFAULTS = {
    "min_chars": 200,
    "split": (0.98, 0.01, 0.01),
    "shard_size": 200_000,
    "max_shards": 6,
}
_SPACE = re.compile(r"\s+")


# --------------------------------------------------------------------------- #
# pure helpers
# --------------------------------------------------------------------------- #
def build_text(title: str, abstract: str) -> str:
    return f"{(title or '').strip()}\n{(abstract or '').strip()}".strip()


def clean_row(row: dict, min_chars: int = 200) -> dict | None:
    """Keep abstracts long enough to teach something; one text blob per paper."""
    title = row.get("title") or row.get("Title") or ""
    abstract = row.get("abstract") or row.get("Abstract") or ""
    text = _SPACE.sub(" ", build_text(title, abstract)).strip()
    if len(text) < min_chars:
        return None
    pmid = row.get("PMID") or row.get("pmid")
    return {"text": text, "pmid": pmid}


def split_rows(rows: list[dict], ratios: tuple[float, float, float],
               seed: int = 42) -> dict[str, list[dict]]:
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("split ratios must sum to 1")
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    n_train = math.floor(n * ratios[0])
    n_val = math.floor(n * ratios[1])
    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train:n_train + n_val],
        "test": shuffled[n_train + n_val:],
    }


def make_tokenizer(name: str = "Qwen/Qwen2.5-1.5B-Instruct"):
    """Accurate token counts on the GPU box; None on the dev box (fallback)."""
    from src.slm_health.compat import disable_broken_torchvision

    disable_broken_torchvision()
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(name)
    except Exception:
        return None


def count_tokens(text: str, tokenizer=None) -> int:
    if tokenizer is not None:
        return len(tokenizer.encode(text, add_special_tokens=False))
    return len(text.split())


def process_rows(rows: Iterator[dict], min_chars: int, tokenizer=None) -> list[dict]:
    out: list[dict] = []
    for row in rows:
        cleaned = clean_row(row, min_chars)
        if cleaned is None:
            continue
        cleaned["n_tokens"] = count_tokens(cleaned["text"], tokenizer)
        out.append(cleaned)
    return out


def iter_raw_rows(raw_dir: Path) -> Iterator[dict]:
    shards = sorted(raw_dir.glob("shard_*.jsonl"))
    if not shards:
        raise SystemExit(f"no shard_*.jsonl in {raw_dir} — run "
                         "python -m src.download_data --with-cpt")
    for path in shards:
        yield from read_jsonl(path)


def count_lines(paths: list[Path]) -> int:
    total = 0
    for path in paths:
        with open(path, "rb") as fh:
            total += sum(1 for _ in fh)
    return total


def stream_split(paths: list[Path], out_dir: Path,
                 ratios: tuple[float, float, float], seed: int = 42) -> dict:
    """Hash-split >200k rows straight to disk (never holds the corpus in RAM)."""
    import hashlib
    import os

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / ".partial"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    names = ("train", "val", "test")
    cuts = (round(ratios[0] * 10000),
            round((ratios[0] + ratios[1]) * 10000))
    handles = {name: open(tmp_dir / f"split_{name}.tmp", "w", encoding="utf-8")
               for name in names}
    counts = {name: 0 for name in names}
    tokens = {name: 0 for name in names}
    try:
        for path in paths:
            for row in read_jsonl(path):
                key = str(row.get("pmid") or row.get("text", ""))
                bucket = int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest(), 16) % 10000
                name = "train" if bucket < cuts[0] else ("val" if bucket < cuts[1] else "test")
                handles[name].write(json.dumps(row, ensure_ascii=False) + "\n")
                counts[name] += 1
                tokens[name] += int(row.get("n_tokens", 0))
    finally:
        for fh in handles.values():
            fh.close()
    for name in names:
        os.replace(tmp_dir / f"split_{name}.tmp", out_dir / f"{name}.jsonl")
    return {"rows": counts, "tokens": tokens}


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def build(raw_dir: str | Path = "data/raw/pubmed",
          out_dir: str | Path = "data/processed/cpt",
          min_chars: int = DEFAULTS["min_chars"],
          split: tuple[float, float, float] = DEFAULTS["split"],
          seed: int = 42,
          max_shards: int | None = DEFAULTS["max_shards"],
          tokenizer_name: str = "Qwen/Qwen2.5-1.5B-Instruct") -> dict:
    started = time.time()
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    partial = out_dir / ".partial"
    partial.mkdir(parents=True, exist_ok=True)

    if max_shards is not None and max_shards < 1:
        raise ValueError("max_shards must be >= 1 or None")

    all_raw_shards = sorted(raw_dir.glob("shard_*.jsonl"))
    if not all_raw_shards:
        raise SystemExit(f"no shard_*.jsonl in {raw_dir} — run "
                         "python -m src.download_data --with-cpt")
    raw_shards = all_raw_shards if max_shards is None else all_raw_shards[:max_shards]

    tokenizer = make_tokenizer(tokenizer_name)
    if tokenizer is None:
        print("[cpt_prep] tokenizer unavailable — counting whitespace tokens")

    processed_paths: list[Path] = []
    for shard in doc_bar(raw_shards, desc="cpt shards", unit=" shard"):
        target = partial / f"processed_{shard.stem}.jsonl"
        if target.exists():
            processed_paths.append(target)
            continue
        rows = process_rows(iter(read_jsonl(shard)), min_chars, tokenizer)
        write_jsonl(rows, target)
        processed_paths.append(target)

    total = count_lines(processed_paths)
    assert total, "no usable abstracts — check the PubMed fields / min_chars"

    if total > 200_000:
        print(f"[cpt_prep] streaming {total} rows to disk (low-memory path)")
        streamed = stream_split(processed_paths, out_dir, split, seed)
        row_counts, token_counts = streamed["rows"], streamed["tokens"]
        total_tokens = sum(token_counts.values())
        # The final splits are on disk now. Keep the per-shard partials only for
        # small runs/tests; a real corpus would otherwise be stored twice and
        # can exhaust the 20 GB /kaggle/working volume.
        for path in processed_paths:
            path.unlink(missing_ok=True)
    else:
        rows: list[dict] = []
        for path in processed_paths:
            rows.extend(read_jsonl(path))
        splits = split_rows(rows, split, seed=seed)
        for name, split_rows_ in splits.items():
            write_jsonl(split_rows_, out_dir / f"{name}.jsonl")
        row_counts = {name: len(part) for name, part in splits.items()}
        token_counts = {name: sum(r["n_tokens"] for r in part)
                        for name, part in splits.items()}
        total_tokens = sum(r["n_tokens"] for r in rows)

    stats = {
        "raw_shards": len(raw_shards),
        "raw_shards_available": len(all_raw_shards),
        "max_shards": max_shards,
        "rows": row_counts,
        "tokens": token_counts,
        "mean_tokens": total_tokens / total if total else 0,
        "min_chars": min_chars,
        "split": list(split),
        "seed": seed,
        "prep_seconds": round(time.time() - started, 1),
        "cpu_count": os.cpu_count(),
        "num_proc": safe_num_proc(),
    }
    write_json(out_dir / "cpt_stats.json", stats)
    print(f"[cpt_prep] rows={stats['rows']} tokens={stats['tokens']} "
          f"in {stats['prep_seconds']}s")
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PubMed -> CPT corpus")
    parser.add_argument("--raw-dir", default="data/raw/pubmed")
    parser.add_argument("--out-dir", default="data/processed/cpt")
    parser.add_argument("--min-chars", type=int, default=DEFAULTS["min_chars"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-shards", type=int, default=DEFAULTS["max_shards"],
                        help="use only the first N sorted shard_*.jsonl inputs (default: 6)")
    parser.add_argument("--tokenizer", default="Qwen/Qwen2.5-1.5B-Instruct",
                        help="tokenizer used only for token statistics")
    args = parser.parse_args(argv)
    build(args.raw_dir, args.out_dir, args.min_chars, DEFAULTS["split"], args.seed,
          max_shards=args.max_shards, tokenizer_name=args.tokenizer)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
