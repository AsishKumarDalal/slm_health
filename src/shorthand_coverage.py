"""Audit whether MeDAL train already covers Indian ward/prescription shorthand.

Input : data/raw/medal/train.csv (TEXT, LOCATION, LABEL; case-insensitive)
        data/eval/indian_100.jsonl (optional; frozen test items)
Output: results/shorthand_coverage.md

Run: python -m src.shorthand_coverage [--medal ...] [--indian ...] [--out ...]

The summary number that matters: how many abbreviations in our Indian test set
have zero training signal in MeDAL (they are effectively zero-shot).
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from src.slm_health.data_utils import atomic_write_text, read_jsonl, word_at

FIXED_TARGETS = [
    "OD", "BD", "TDS", "QID", "QDS", "HS", "SOS", "PRN", "STAT", "Q4H",
    "AC", "PC", "PO", "IV", "IM", "SC",
    "K/C/O", "C/O", "H/O", "LAMA", "DAMA",
]


def target_abbrs(fixed: list[str] | None = None,
                 indian_items: list[dict] | None = None) -> list[str]:
    """Union of the fixed shorthand list and every abbreviation in the test set."""
    # Dedupe case-insensitively; the fixed/display form wins over a test-set variant.
    wanted: dict[str, str] = {}
    for abbr in (fixed or []):
        abbr = abbr.strip()
        if abbr:
            wanted.setdefault(abbr.lower(), abbr)
    for item in indian_items or []:
        abbr = (item.get("abbr") or "").strip()
        if abbr:
            wanted.setdefault(abbr.lower(), abbr)
    return sorted(wanted.values(), key=str.lower)


def scan_medal_rows(rows: Iterable[dict], targets: list[str]) -> dict:
    """Count target abbreviations and record their gold-label distributions."""
    lookup = {t.lower(): t for t in targets}
    counts: Counter = Counter()
    labels: dict[str, Counter] = defaultdict(Counter)
    skipped = 0
    for row in rows:
        fields = {str(k).strip().lower(): v for k, v in row.items()}
        abbr = word_at(fields.get("text"), fields.get("location"))
        if abbr is None:
            skipped += 1
            continue
        key = abbr.lower()
        if key in lookup:
            counts[key] += 1
            labels[key][(fields.get("label") or "").strip()] += 1
    return {"counts": counts, "labels": labels, "skipped": skipped}


def build_coverage_rows(counts: Counter, labels: dict[str, Counter],
                        indian_items: list[dict], targets: list[str]) -> list[dict]:
    """One row per target abbreviation, ready for the markdown table."""
    in_indian = {(item.get("abbr") or "").strip().lower()
                 for item in indian_items if item.get("abbr")}
    rows = []
    for abbr in targets:
        key = abbr.lower()
        dist = Counter(labels.get(key, {}))
        top = ", ".join(f"{lab} ({n})" for lab, n in dist.most_common(3)) or "—"
        rows.append({
            "abbr": abbr,
            "in_medal": counts.get(key, 0) > 0,
            "count": counts.get(key, 0),
            "top_labels": top,
            "in_indian_100": key in in_indian,
        })
    return rows


def render_markdown(rows: list[dict]) -> str:
    indian_rows = [r for r in rows if r["in_indian_100"]]
    covered = sum(1 for r in indian_rows if r["in_medal"])
    total = len(indian_rows)
    zero_shot = total - covered

    lines = [
        "# Shorthand coverage — does MeDAL train know Indian ward shorthand?",
        "",
        "| Abbr | In MeDAL train? | Count | Top labels seen | In Indian-100? |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['abbr']} | {'yes' if row['in_medal'] else 'no'} | "
            f"{row['count']} | {row['top_labels']} | "
            f"{'yes' if row['in_indian_100'] else 'no'} |"
        )
    lines += [
        "",
        f"**Summary:** MeDAL covers {covered}/{total} shorthand items in our test "
        f"set; {zero_shot} are effectively zero-shot.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MeDAL vs Indian shorthand coverage")
    parser.add_argument("--medal", default="data/raw/medal/train.csv")
    parser.add_argument("--indian", default="data/eval/indian_100.jsonl")
    parser.add_argument("--out", default="results/shorthand_coverage.md")
    args = parser.parse_args(argv)

    medal_path = Path(args.medal)
    if not medal_path.exists():
        raise SystemExit(f"missing {medal_path} — run python -m src.download_data first")
    indian_path = Path(args.indian)
    indian_items = read_jsonl(indian_path) if indian_path.exists() else []
    if not indian_items:
        print(f"[shorthand] {indian_path} not found — auditing the fixed list only")

    targets = target_abbrs(FIXED_TARGETS, indian_items)
    # Stream the 3+ GB CSV; never materialise every row as a Python dict.
    with open(medal_path, "r", encoding="utf-8", newline="") as fh:
        scan = scan_medal_rows(csv.DictReader(fh), targets)
    coverage = build_coverage_rows(scan["counts"], scan["labels"], indian_items, targets)
    markdown = render_markdown(coverage)

    out_path = Path(args.out)
    atomic_write_text(out_path, markdown)
    print(f"wrote {out_path} ({len(coverage)} abbreviations, "
          f"{scan['skipped']} malformed rows skipped)")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
