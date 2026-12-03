"""Generate C2 and assemble the FINAL Task-1 training mix.

Input : data/processed/task1/medal_train.jsonl
        data/processed/task1/from_task2.jsonl   (C1, from prep_task2)
        data/raw/c3_authored.jsonl              (C3, hand-written)
        data/raw/reference_abbrevs.jsonl        (C2 seeds)
        data/eval/indian_100.jsonl              (blocking check ONLY)
Output: data/processed/task1/train.jsonl        (final mix)
        data/processed/task1/from_reference.jsonl (C2 cache)
        data/processed/task1/c2_audit_sample.jsonl
        data/processed/task1/{mix_stats,c2_stats}.json

Run: python -m src.build_task1_mix --config configs/data_task1.yaml
     python -m src.build_task1_mix --config configs/data_task1.yaml --regenerate-c2

C2 uses the named open-weight teacher Qwen2.5-7B-Instruct (GPU). The Indian-100
set is frozen: any candidate row with embedding cosine >= 0.9 to a test item is
dropped and logged (contamination guard).
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable

from src.slm_health.data_utils import (
    load_yaml, read_jsonl, write_json, write_jsonl,
)
from src.slm_health.metrics import normalise_answer
from src.slm_health.prompts import task1_messages, teacher_c2_prompt

C2_TEACHER = {
    "model": "Qwen/Qwen2.5-7B-Instruct",
    "load_in_4bit": True,
    "batch_size": 4,
    "max_new_tokens": 512,
    "temperature": 0.7,
}


# --------------------------------------------------------------------------- #
# pure mix helpers
# --------------------------------------------------------------------------- #
def row_context(row: dict) -> str:
    """Context sentence from either chat format or a flat {input, context} row."""
    if row.get("context"):
        return row["context"]
    for message in row.get("messages", []):
        if message.get("role") != "user":
            continue
        text = message.get("content", "")
        if text.startswith("Sentence: "):
            return text[len("Sentence: "):].split("\nAbbreviation:", 1)[0]
        return text
    return row.get("input", "")


def ensure_chat(row: dict) -> dict:
    """C1 rows are flat {input, abbr, gold}; training needs a chat ``messages`` list."""
    if row.get("messages"):
        return row
    context = row.get("input") or row.get("context") or ""
    abbr = row.get("abbr") or ""
    gold = row.get("gold") or row.get("label") or ""
    if not (context and abbr and gold):
        return row
    out = dict(row)
    messages = task1_messages(context, abbr)
    messages.append({"role": "assistant", "content": gold})
    out["messages"] = messages
    return out


def upweight_rows(extra: list[dict], target_total: int, seed: int = 42) -> list[dict]:
    """Repeat shorthand rows (new ``_dup`` ids) until they reach target_total."""
    if not extra or target_total <= 0:
        return []
    rng = random.Random(seed)
    order = list(range(len(extra)))
    rng.shuffle(order)
    out: list[dict] = []
    round_no = 1
    while len(out) < target_total:
        for i in order:
            if len(out) >= target_total:
                break
            row = dict(extra[i])
            row["id"] = f"{row.get('id', f'extra_{i}')}_dup{round_no}"
            row["upweighted"] = True
            out.append(row)
        round_no += 1
    return out


def merge_mix(medal: list[dict], c1: list[dict], c2: list[dict], c3: list[dict],
              seed: int = 42, shorthand_share: float = 0.18) -> tuple[list[dict], dict]:
    """Base MeDAL + upweighted C1/C2/C3, shuffled with a fixed seed."""
    extra = list(c1) + list(c2) + list(c3)
    base_n = len(medal)
    if base_n == 0:
        rows = list(extra)
        rng = random.Random(seed)
        rng.shuffle(rows)
        return rows, {"base": 0, "extra": len(extra), "upweighted": 0,
                      "actual_share": 1.0 if rows else 0.0}

    target_extra = round(shorthand_share / (1.0 - shorthand_share) * base_n)
    upweighted = upweight_rows(extra, target_extra, seed)
    rows = list(medal) + upweighted
    rng = random.Random(seed)
    rng.shuffle(rows)
    stats = {
        "base": base_n,
        "channels": {"c1": len(c1), "c2": len(c2), "c3": len(c3)},
        "extra_unique": len(extra),
        "upweighted": len(upweighted),
        "total": len(rows),
        "target_share": shorthand_share,
        "actual_share": len(upweighted) / len(rows) if rows else 0.0,
        "repetition_factor": (len(upweighted) / len(extra)) if extra else 0.0,
    }
    return rows, stats


# --------------------------------------------------------------------------- #
# blocking check (contamination guard vs Indian-100)
# --------------------------------------------------------------------------- #
def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


def blocking_filter(rows: list[dict], test_items: list[dict],
                    threshold: float = 0.9,
                    embed_fn: Callable[[list[str]], list[list[float]]] | None = None
                    ) -> tuple[list[dict], list[dict]]:
    """Drop candidates that duplicate a frozen test item (exact, or cosine >= t)."""
    test_contexts = [row_context(item) for item in test_items]
    exact = {normalise_answer(ctx) for ctx in test_contexts if ctx}
    kept, dropped = [], []
    for row in rows:
        if normalise_answer(row_context(row)) in exact:
            dropped.append({"id": row.get("id"), "reason": "exact"})
        else:
            kept.append(row)

    if embed_fn is None or not kept:
        return kept, dropped

    test_vecs = embed_fn(test_contexts)
    row_vecs = embed_fn([row_context(r) for r in kept])
    final, near = [], []
    for row, vec in zip(kept, row_vecs):
        best = max((_cosine(vec, tv) for tv in test_vecs), default=0.0)
        if best >= threshold:
            near.append({"id": row.get("id"), "reason": "near", "cosine": round(best, 4)})
        else:
            final.append(row)
    return final, dropped + near


def default_embed_fn():
    """all-MiniLM-L6-v2 when installed; None on the dev box (exact check still runs).

    sentence-transformers pulls ``transformers.TimmWrapperConfig``, which imports
    timm/torchvision. On the Kaggle image torchvision is ABI-broken, so hide it
    (and timm) first; any other load failure is non-fatal too, since the exact
    duplicate check still runs without embeddings.
    """
    from src.slm_health.compat import disable_broken_torchvision

    disable_broken_torchvision()
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    except Exception as exc:  # optional dependency: never fail the phase
        print(f"[mix] sentence-transformers unavailable ({type(exc).__name__}: "
              f"{exc}) — exact-duplicate blocking only")
        return None

    def embed(texts: list[str]) -> list[list[float]]:
        return [list(map(float, v)) for v in model.encode(texts, normalize_embeddings=True)]

    return embed


# --------------------------------------------------------------------------- #
# C2 generation
# --------------------------------------------------------------------------- #
def _parse_c2(reply: str) -> list[dict]:
    out = []
    for line in (reply or "").splitlines():
        line = line.strip().strip(",")
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("context") and obj.get("abbr") and obj.get("gold"):
            out.append(obj)
    return out


def _valid_c2(obj: dict, abbr: str, gold: str) -> bool:
    context = obj.get("context", "")
    text = obj.get("abbr", "")
    if not (20 <= len(context) <= 400) or text.lower() != abbr.lower():
        return False
    if gold.lower() in context.lower():
        return False
    return bool(re.search(rf"(?<![\w/]){re.escape(abbr)}(?![\w/])", context, re.IGNORECASE))


def generate_c2(seed_rows: list[dict], teacher_fn: Callable[[list[str]], list[str]],
                cache_dir: str | Path, n_examples: int = 3, seed: int = 42) -> dict:
    """Generate + validate C2 rows; one cache file per abbreviation (resumable)."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    audit_every = 10
    audit: list[dict] = []
    all_rows: list[dict] = []
    accepted_total = 0
    stats = {"seeds": len(seed_rows), "generated": 0, "cached": 0, "rejected": 0}

    missing = []
    for item in seed_rows:
        slug = re.sub(r"[^a-z0-9]+", "_", item["abbr"].lower()).strip("_")
        path = cache_dir / f"{slug}.jsonl"
        if path.exists():
            all_rows.extend(read_jsonl(path))
            stats["cached"] += 1
        else:
            missing.append((item, slug, path))

    if missing and teacher_fn is not None:
        prompts = [teacher_c2_prompt(item["abbr"], item["gold"], n_examples)
                   for item, _, _ in missing]
        replies = teacher_fn(prompts)
        for (item, slug, path), reply in zip(missing, replies):
            rows_for_abbr: list[dict] = []
            seen: set[str] = set()
            for obj in _parse_c2(reply):
                if not _valid_c2(obj, item["abbr"], item["gold"]):
                    stats["rejected"] += 1
                    continue
                key = normalise_answer(obj["context"])
                if key in seen:
                    stats["rejected"] += 1
                    continue
                seen.add(key)
                idx = len(rows_for_abbr)
                row = {
                    "id": f"c2_{slug}_{idx:02d}",
                    "task": "task1",
                    "src": "c2_reference",
                    "abbr": item["abbr"],
                    "ambiguous": True,
                    "input": obj["context"],
                    "gold": item["gold"],
                    "messages": [
                        {"role": "system",
                         "content": "You expand medical abbreviations using context. "
                                    "Answer with only the expansion."},
                        {"role": "user",
                         "content": f"Sentence: {obj['context']}\n"
                                    f"Abbreviation: {item['abbr']}\nExpansion:"},
                        {"role": "assistant", "content": item["gold"]},
                    ],
                }
                rows_for_abbr.append(row)
                accepted_total += 1
                if accepted_total % audit_every == 0:
                    audit.append({**row, "correct": None})
            if rows_for_abbr:
                write_jsonl(rows_for_abbr, path)
                all_rows.extend(rows_for_abbr)
                stats["generated"] += len(rows_for_abbr)

    stats["rows"] = len(all_rows)
    # Audit ~10% of the FINAL C2 pool (including cache hits), not just new rows.
    if all_rows:
        n_audit = max(1, len(all_rows) // 10)
        audit = [{**row, "correct": None}
                 for row in random.Random(seed).sample(all_rows, n_audit)]
    return {"rows": all_rows, "audit": audit, "stats": stats}


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def build(config: dict, regenerate_c2: bool = False, dry_run: bool = False,
          use_embeddings: bool = True) -> dict:
    paths = config["paths"]
    seed = int(config.get("seed", 42))
    task1_dir = Path(paths["out_dir"])
    c3_path = Path(paths.get("c3", "data/raw/c3_authored.jsonl"))
    seeds_path = Path(paths.get("reference_abbrevs",
                                "data/raw/reference_abbrevs.jsonl"))
    test_path = Path(paths.get("indian_100", "data/eval/indian_100.jsonl"))

    medal = read_jsonl(task1_dir / "medal_train.jsonl")
    assert medal, f"{task1_dir / 'medal_train.jsonl'} is empty — run prep_task1"

    c1_path = task1_dir / "from_task2.jsonl"
    c1 = [ensure_chat(row) for row in
          (read_jsonl(c1_path) if c1_path.exists() else [])]
    if not c1:
        print(f"[mix] WARNING: {c1_path} missing — C1 channel empty")

    c3 = [ensure_chat(row) for row in read_jsonl(c3_path)]
    assert c3, f"{c3_path} is empty"

    seeds = read_jsonl(seeds_path) if seeds_path.exists() else []
    if not seeds:
        print(f"[mix] WARNING: no {seeds_path} — C2 channel empty")

    cache_dir = task1_dir / ".partial" / "c2"
    if regenerate_c2 and cache_dir.exists():
        for path in cache_dir.glob("*.jsonl"):
            path.unlink()
    c2 = []
    c2_stats: dict = {"rows": 0}
    if seeds and not dry_run:
        from src.prep_task2 import run_teacher  # lazy; loads torch only when called

        def teacher(prompts: list[str]) -> list[str]:
            return run_teacher(prompts, {"teacher": C2_TEACHER})

        result = generate_c2(seeds, teacher, cache_dir, seed=seed)
        c2, c2_stats = result["rows"], result["stats"]
        write_json(task1_dir / "c2_stats.json", c2_stats)
        write_jsonl(result["audit"], task1_dir / "c2_audit_sample.jsonl")
        from src.prep_task2 import release_teacher

        release_teacher()
    elif seeds:
        for path in sorted(cache_dir.glob("*.jsonl")):
            c2.extend(read_jsonl(path))
        c2_stats = {"rows": len(c2), "cached": len(list(cache_dir.glob("*.jsonl")))}

    c2 = [ensure_chat(row) for row in c2]
    test_items = read_jsonl(test_path)
    assert len(test_items) == 100, f"the frozen Indian-100 set must have 100 rows ({test_path})"

    mixed, stats = merge_mix(medal, c1, c2, c3, seed=seed,
                             shorthand_share=float(
                                 config.get("shorthand_share", 0.18)))
    embed_fn = default_embed_fn() if use_embeddings else None
    if use_embeddings and embed_fn is None:
        print("[mix] sentence-transformers missing — exact-duplicate blocking only")
    kept, dropped = blocking_filter(mixed, test_items, 0.9, embed_fn)

    stats["blocking_dropped"] = len(dropped)
    stats["blocking_dropped_sample"] = dropped[:20]
    stats["final_rows"] = len(kept)
    stats["channels_after"] = dict(Counter(
        "c1_task2_glossary" if (row.get("src") or row.get("source")) == "task2_glossary"
        else (row.get("src") or row.get("source") or "medal") for row in kept))

    if dry_run:
        print(f"[mix] --dry-run: {json.dumps(stats, indent=2)}")
        return stats

    write_jsonl(kept, task1_dir / "train.jsonl")
    write_jsonl(c2, task1_dir / "from_reference.jsonl")
    write_json(task1_dir / "mix_stats.json", stats)
    print(f"[mix] base={stats['base']} c1={len(c1)} c2={len(c2)} c3={len(c3)} "
          f"-> {len(kept)} rows (dropped {len(dropped)})")
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Assemble the final Task-1 mix")
    parser.add_argument("--config", default="configs/data_task1.yaml")
    parser.add_argument("--regenerate-c2", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-embeddings", action="store_true")
    args = parser.parse_args(argv)
    build(load_yaml(args.config), regenerate_c2=args.regenerate_c2,
          dry_run=args.dry_run, use_embeddings=not args.no_embeddings)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
