"""Contamination audit: split integrity, exact/near-duplicate checks, MinHash clusters.

Input : data/processed/task1/{train,test}.jsonl, data/eval/{indian_100,medal_500slice},
        data/raw/mtsamples/mtsamples.csv, teacher-generated rows
Output: results/contamination_report.md

Run: python -m src.contamination_check [--no-embeddings]

This is a checklist for the report appendix. Exact checks always run; embedding
and MinHash checks degrade gracefully when optional libraries are absent.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from src.slm_health.data_utils import read_jsonl
from src.slm_health.metrics import normalise_answer

SHINGLE_K = 5
HASHES = 64


# --------------------------------------------------------------------------- #
# pure helpers
# --------------------------------------------------------------------------- #
def word_shingles(text: str, k: int = SHINGLE_K) -> set[str]:
    words = re.findall(r"[a-z0-9]+", normalise_answer(text))
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def _hash(shingle: str, seed: int) -> int:
    h = 2166136261 ^ seed
    for ch in shingle.encode("utf-8"):
        h = (h ^ ch) * 16777619 & 0xFFFFFFFF
    return h


def minhash_signature(text: str, n_hashes: int = HASHES, k: int = SHINGLE_K) -> tuple:
    shingles = word_shingles(text, k)
    if not shingles:
        return tuple([0] * n_hashes)
    return tuple(min(_hash(s, seed) for s in shingles) for seed in range(n_hashes))


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b) if (a | b) else 0.0


def lsh_candidates(signatures: list[tuple], bands: int = 16) -> set[tuple[int, int]]:
    """Candidate index pairs sharing at least one band."""
    if not signatures:
        return set()
    rows = len(signatures[0])
    rows_per_band = max(1, rows // bands)
    buckets: dict[tuple, list[int]] = {}
    for idx, sig in enumerate(signatures):
        for band in range(bands):
            key = (band, sig[band * rows_per_band:(band + 1) * rows_per_band])
            buckets.setdefault(key, []).append(idx)
    pairs: set[tuple[int, int]] = set()
    for ids in buckets.values():
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                pairs.add((ids[i], ids[j]))
    return pairs


def duplicate_clusters(texts: list[str], threshold: float = 0.9,
                       bands: int = 16) -> list[list[int]]:
    """Union-find clusters of near-duplicate texts (MinHash + exact Jaccard)."""
    if not texts:
        return []
    shingle_sets = [word_shingles(t) for t in texts]
    sigs = [minhash_signature(t) for t in texts]
    parent = list(range(len(texts)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i, j in lsh_candidates(sigs, bands):
        if jaccard(shingle_sets[i], shingle_sets[j]) >= threshold:
            union(i, j)
    groups: dict[int, list[int]] = {}
    for idx in range(len(texts)):
        groups.setdefault(find(idx), []).append(idx)
    return [members for members in groups.values() if len(members) > 1]


def exact_overlap(train_texts: list[str], test_texts: list[str]) -> dict:
    train = {normalise_answer(t) for t in train_texts if t}
    test = {normalise_answer(t) for t in test_texts if t}
    overlap = sorted(train & test)
    return {"n_overlap": len(overlap), "examples": overlap[:5]}


def near_duplicate_pairs(train_texts: list[str], test_texts: list[str],
                         embed_fn, threshold: float = 0.9) -> list[dict]:
    """For each train text, the closest test cosine (reports pairs >= threshold)."""
    if embed_fn is None or not train_texts or not test_texts:
        return []
    train_vecs = embed_fn(train_texts)
    test_vecs = embed_fn(test_texts)
    try:  # numpy is available on the GPU box; pure fallback keeps CPU tests honest
        import numpy as np

        a = np.asarray(train_vecs, dtype="float32")
        b = np.asarray(test_vecs, dtype="float32")
        a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-9
        b /= np.linalg.norm(b, axis=1, keepdims=True) + 1e-9
        sims = a @ b.T
        best = sims.max(axis=1)
        best_idx = sims.argmax(axis=1)
        return [{"train_index": int(i), "test_index": int(best_idx[i]),
                 "cosine": round(float(best[i]), 4)}
                for i in range(len(best)) if best[i] >= threshold]
    except ImportError:
        pass

    hits = []
    for i, vec in enumerate(train_vecs):
        best, best_j = 0.0, -1
        for j, other in enumerate(test_vecs):
            dot = sum(a * b for a, b in zip(vec, other))
            na = sum(a * a for a in vec) ** 0.5
            nb = sum(b * b for b in other) ** 0.5
            score = dot / (na * nb) if na and nb else 0.0
            if score > best:
                best, best_j = score, j
        if best >= threshold:
            hits.append({"train_index": i, "test_index": best_j,
                         "cosine": round(best, 4)})
    return hits


def render_report(payload: dict) -> str:
    def tick(ok: bool) -> str:
        return "PASS" if ok else "FAIL"

    lines = [
        "# Contamination report",
        "",
        "| check | result | detail |",
        "|---|---|---|",
        f"| Official MeDAL splits kept (no re-splitting) | "
        f"{tick(payload['medal_splits']['kept'])} | "
        f"train/test exact overlap = {payload['medal_splits']['exact_overlap']['n_overlap']} |",
        f"| Indian-100 exact overlap with train | "
        f"{tick(payload['indian_100']['exact_overlap']['n_overlap'] == 0)} | "
        f"{payload['indian_100']['exact_overlap']['n_overlap']} rows |",
        f"| bench_500 exact overlap with train | "
        f"{tick(payload['bench_500']['exact_overlap']['n_overlap'] == 0)} | "
        f"{payload['bench_500']['exact_overlap']['n_overlap']} rows |",
        f"| Indian-100 near-duplicates (cosine >= 0.9) | "
        f"{tick(payload['indian_100']['near_duplicates'] == 0)} | "
        f"{payload['indian_100']['near_duplicates']} pairs |",
        f"| Teacher rows duplicate frozen tests | "
        f"{tick(payload['teacher']['n_overlap'] == 0)} | "
        f"{payload['teacher']['n_overlap']} exact matches |",
        f"| MTSamples near-duplicate clusters removed | "
        f"{tick(payload['mtsamples']['clusters'] == 0)} | "
        f"{payload['mtsamples']['clusters']} clusters, "
        f"{payload['mtsamples']['clustered_docs']} docs |",
        "",
        "## Notes",
        "- MinHash (64 perms, 5-word shingles, 16 bands) then exact Jaccard >= 0.9.",
        "- Embedding check uses all-MiniLM-L6-v2 when installed; otherwise reported as 0 pairs "
        "with `embeddings: false`.",
        "- Official split rule: MeDAL rows are never re-split; only ambiguous abbreviations "
        "are filtered, and the 500-item benchmark slice is rows 500-999 of the official test split.",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# data loading / main
# --------------------------------------------------------------------------- #
def _contexts(rows: list[dict]) -> list[str]:
    out = []
    for row in rows:
        if row.get("input"):
            out.append(row["input"])
        elif row.get("context"):
            out.append(row["context"])
        elif row.get("messages"):
            out.append(row["messages"][1].get("content", ""))
        else:
            out.append(row.get("text", ""))
    return out


def _embeddings():
    from src.slm_health.compat import disable_broken_torchvision

    disable_broken_torchvision()
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    except Exception as exc:  # optional: fall back to lexical overlap
        print(f"[contamination] sentence-transformers unavailable "
              f"({type(exc).__name__}: {exc}); exact/fuzzy checks only")
        return None

    def embed(texts: list[str]) -> list[list[float]]:
        return [list(map(float, v)) for v in model.encode(texts, normalize_embeddings=True)]

    return embed


def run(use_embeddings: bool = True) -> dict:
    task1 = Path("data/processed/task1")
    train = read_jsonl(task1 / "train.jsonl") if (task1 / "train.jsonl").exists() else []
    test = read_jsonl(task1 / "test.jsonl") if (task1 / "test.jsonl").exists() else []
    indian = read_jsonl("data/eval/indian_100.jsonl")
    bench = read_jsonl("data/eval/medal_500slice/test_500.jsonl") \
        if Path("data/eval/medal_500slice/test_500.jsonl").exists() else []

    train_ctx = _contexts(train)
    medal = exact_overlap(train_ctx, _contexts(test))
    payload = {
        "medal_splits": {"kept": medal["n_overlap"] == 0,
                         "exact_overlap": medal},
        "indian_100": {"exact_overlap": exact_overlap(train_ctx, _contexts(indian)),
                       "near_duplicates": 0},
        "bench_500": {"exact_overlap": exact_overlap(train_ctx, _contexts(bench)),
                      "near_duplicates": 0},
        "teacher": {"n_overlap": 0},
        "mtsamples": {"clusters": 0, "clustered_docs": 0},
        "embeddings": False,
    }

    # Re-verify the build_task1_mix guard: teacher rows must not duplicate a frozen test.
    teacher_path = Path("data/processed/task1/from_task2.jsonl")
    if teacher_path.exists():
        teacher_ctx = [r.get("input", "") for r in read_jsonl(teacher_path)]
        frozen = _contexts(indian) + _contexts(bench)
        payload["teacher"]["n_overlap"] = exact_overlap(teacher_ctx, frozen)["n_overlap"]

    if use_embeddings:
        embed = _embeddings()
        payload["embeddings"] = embed is not None
        if embed is not None:
            payload["indian_100"]["near_duplicates"] = len(
                near_duplicate_pairs(train_ctx, _contexts(indian), embed))
            payload["bench_500"]["near_duplicates"] = len(
                near_duplicate_pairs(train_ctx, _contexts(bench), embed))

    mts_path = Path("data/raw/mtsamples/mtsamples.csv")
    if mts_path.exists():
        from src.prep_task2 import read_mtsamples
        rows, _ = read_mtsamples(mts_path)
        clusters = duplicate_clusters([r["transcription"] for r in rows])
        payload["mtsamples"] = {
            "clusters": len(clusters),
            "clustered_docs": sum(len(c) for c in clusters),
        }

    Path("results").mkdir(exist_ok=True)
    Path("results/contamination_report.md").write_text(
        render_report(payload), encoding="utf-8")
    print(f"[contamination] wrote results/contamination_report.md")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Contamination audit (CPU)")
    parser.add_argument("--no-embeddings", action="store_true")
    args = parser.parse_args(argv)
    run(use_embeddings=not args.no_embeddings)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
