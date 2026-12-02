"""Turn raw MeDAL into Task-1 training/eval files.

Input : data/raw/medal/{train,valid,test}.csv  (columns: text, location, label)
Output: data/processed/task1/
          medal_train.jsonl   chat format (loss on the assistant turn)
          valid.jsonl         chat format (per-task val loss)
          test.jsonl          chat format
          abbr_freq.json      {abbr: count}          (baseline B3)
          abbr_top_expansion.json  {abbr: commonest gold}
          stats.json          row counts + drop reasons
        data/eval/medal_500slice/test_500.jsonl  flat gold (published 500-item protocol)

Run: python -m src.prep_task1 --config configs/data_task1.yaml

Only genuinely ambiguous abbreviations (>1 gold expansion in MeDAL train) are
kept — that is the task. The official splits are preserved, never re-split.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from src.slm_health.data_utils import (
    load_yaml, stratified_sample, word_at, write_json, write_jsonl,
)
from src.slm_health.prompts import task1_messages


# --------------------------------------------------------------------------- #
# reading + filtering
# --------------------------------------------------------------------------- #
def read_medal_csv(path: str | Path) -> tuple[list[dict], Counter]:
    """Parse valid rows; return (rows, drop-reason counter)."""
    rows: list[dict] = []
    dropped: Counter = Counter()
    with open(path, "r", encoding="utf-8", newline="") as fh:
        for raw in csv.DictReader(fh):
            text = raw.get("text") or ""
            label = (raw.get("label") or "").strip()
            abbr = word_at(text, raw.get("location"))
            if not text.strip():
                dropped["empty_text"] += 1
            elif not label:
                dropped["empty_label"] += 1
            elif abbr is None:
                dropped["bad_location"] += 1
            elif not abbr.strip():
                dropped["empty_abbr"] += 1
            else:
                rows.append({
                    "text": text,
                    "location": int(raw["location"]),
                    "label": label,
                    "abbr": abbr,
                })
    return rows, dropped


def ambiguity_map(rows: Iterable[dict]) -> dict[str, set[str]]:
    """abbreviation -> distinct gold expansions (train split only)."""
    labels: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        labels[row["abbr"]].add(row["label"])
    return {abbr: exps for abbr, exps in labels.items() if len(exps) > 1}


def filter_ambiguous(rows: Iterable[dict], ambiguous: dict[str, set[str]]) -> list[dict]:
    return [row for row in rows if row["abbr"] in ambiguous]


# --------------------------------------------------------------------------- #
# output formats
# --------------------------------------------------------------------------- #
def to_chat(row: dict, split: str, idx: int) -> dict:
    messages = task1_messages(row["text"], row["abbr"])
    messages.append({"role": "assistant", "content": row["label"]})
    return {
        "id": f"medal_{split}_{idx:06d}",
        "task": "task1",
        "abbr": row["abbr"],
        "ambiguous": True,
        "messages": messages,
    }


def to_eval(row: dict, split: str, idx: int) -> dict:
    return {
        "id": f"medal_{split}_{idx:06d}",
        "input": row["text"],
        "abbr": row["abbr"],
        "gold": row["label"],
        "ambiguous": True,
    }


def abbr_statistics(rows: Iterable[dict]) -> tuple[dict, dict]:
    """(counts, top expansion) over the rows actually used for training."""
    counts: Counter = Counter()
    labels: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        counts[row["abbr"]] += 1
        labels[row["abbr"]][row["label"]] += 1
    counts_out = {abbr: counts[abbr] for abbr in sorted(counts)}
    top_out = {abbr: labels[abbr].most_common(1)[0][0] for abbr in sorted(labels)}
    return counts_out, top_out


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def build(config: dict) -> dict:
    paths = config["paths"]
    seed = int(config.get("seed", 42))
    targets = config.get("targets", {})

    raw: dict[str, list[dict]] = {}
    dropped: dict[str, dict] = {}
    for split in ("train", "valid", "test"):
        raw[split], dropped[split] = read_medal_csv(paths[f"raw_{split}"])
    assert raw["train"], "MeDAL train split is empty — did download_data run?"

    ambiguous = ambiguity_map(raw["train"])
    assert ambiguous, "no ambiguous abbreviations found; check the MeDAL columns"

    filtered = {split: filter_ambiguous(rows, ambiguous) for split, rows in raw.items()}
    sampled = {
        split: stratified_sample(rows, int(targets.get(split, len(rows))), "abbr", seed)
        for split, rows in filtered.items()
    }

    out_dir = Path(paths["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    wrote = {}
    for split in ("train", "valid", "test"):
        name = "medal_train.jsonl" if split == "train" else f"{split}.jsonl"
        rows = [to_chat(row, split, i) for i, row in enumerate(sampled[split])]
        wrote[name] = write_jsonl(rows, out_dir / name)

    # Flat 500-item slice matching the published GPT-4 protocol.
    bench = config.get("bench_slice", {"start": 500, "end": 1000})
    start, end = int(bench["start"]), int(bench["end"])
    slice_rows = sampled["test"][start:end]
    assert slice_rows, "benchmark slice is empty — test split shorter than bench start"
    eval_dir = Path(paths["eval_dir"])
    slice_path = eval_dir / "test_500.jsonl"
    wrote[slice_path.name] = write_jsonl(
        [to_eval(row, "test", start + i) for i, row in enumerate(slice_rows)],
        slice_path,
    )

    counts, top = abbr_statistics(sampled["train"])
    write_json(out_dir / "abbr_freq.json", counts)
    write_json(out_dir / "abbr_top_expansion.json", top)

    stats = {
        "seed": seed,
        "raw_rows": {s: len(r) for s, r in raw.items()},
        "dropped": {s: dict(d) for s, d in dropped.items()},
        "ambiguous_abbreviations": len(ambiguous),
        "filtered_rows": {s: len(r) for s, r in filtered.items()},
        "sampled_rows": {s: len(r) for s, r in sampled.items()},
        "bench_slice": {"start": start, "end": end, "n": len(slice_rows)},
        "abbr_coverage": len(counts),
    }
    write_json(out_dir / "stats.json", stats)
    print(f"[prep_task1] {len(ambiguous)} ambiguous abbreviations; "
          f"train={len(sampled['train'])} valid={len(sampled['valid'])} "
          f"test={len(sampled['test'])} bench={len(slice_rows)}")
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MeDAL -> Task-1 jsonl")
    parser.add_argument("--config", default="configs/data_task1.yaml")
    args = parser.parse_args(argv)
    build(load_yaml(args.config))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
