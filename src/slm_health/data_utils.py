"""Small dependency-free helpers shared by every script.

The point of this module is to keep the boring parts (atomic writes, jsonl I/O,
hashing, sampling, CPU budgets) identical everywhere.

Input  -> output: paths/rows in, files/rows out. No model, no GPU, no network.
Run: imported, never executed directly.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence


# --------------------------------------------------------------------------- #
# files
# --------------------------------------------------------------------------- #
def atomic_write_text(path: str | Path, text: str, encoding: str = "utf-8") -> Path:
    """Write text via ``<name>.tmp`` then ``os.replace`` (never a half file)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding=encoding, newline="\n") as fh:
        fh.write(text)
    os.replace(tmp, path)
    return path


def write_json(path: str | Path, obj: Any, indent: int = 2) -> Path:
    return atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=indent) + "\n")


def read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def write_jsonl(rows: Iterable[dict], path: str | Path) -> int:
    """Atomically write one JSON object per line. Returns the row count."""
    lines = [json.dumps(row, ensure_ascii=False) for row in rows]
    atomic_write_text(path, "\n".join(lines) + ("\n" if lines else ""))
    print(f"wrote {path} ({len(lines)} rows)")
    return len(lines)


def iter_jsonl(path: str | Path) -> Iterator[dict]:
    """Stream JSONL rows, skipping blank lines with a useful error on bad JSON."""
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON ({exc})") from exc


def read_jsonl(path: str | Path) -> list[dict]:
    return list(iter_jsonl(path))


def sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_sig(path: str | Path) -> list[int]:
    """Stable signature for phase manifests: size + mtime (ns)."""
    st = Path(path).stat()
    return [int(st.st_size), int(st.st_mtime_ns)]


def exists_nonempty(path: str | Path) -> bool:
    """Files must have bytes; directories must contain at least one file."""
    path = Path(path)
    if path.is_file():
        return path.stat().st_size > 0
    if path.is_dir():
        return any(p.is_file() for p in path.rglob("*"))
    return False


# --------------------------------------------------------------------------- #
# sampling
# --------------------------------------------------------------------------- #
def stratified_sample(rows: Sequence[dict], n: int, key: str, seed: int = 42) -> list[dict]:
    """Round-robin sample ``n`` rows, spreading picks across ``row[key]`` groups.

    Keeps rare abbreviations alive instead of letting frequent ones dominate.
    Deterministic for a given ``seed`` and input order.
    """
    if n < 0:
        raise ValueError("n must be >= 0")
    if n >= len(rows):
        return list(rows)

    rng = random.Random(seed)
    groups: dict[Any, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row.get(key)].append(row)
    for bucket in groups.values():
        rng.shuffle(bucket)

    keys = sorted(groups, key=lambda k: (k is None, str(k)))
    out: list[dict] = []
    idx = 0
    while len(out) < n:
        made_progress = False
        for k in keys:
            bucket = groups[k]
            if idx < len(bucket):
                out.append(bucket[idx])
                made_progress = True
                if len(out) == n:
                    break
        if not made_progress:
            break
        idx += 1
    return out


# --------------------------------------------------------------------------- #
# CPU budgets (never hardcode 4)
# --------------------------------------------------------------------------- #
def safe_num_proc(cap: int = 8, reserve: int | None = None) -> int:
    """Workers for ``datasets.map``: leave ~25% of the cores (min 1) free."""
    cpus = os.cpu_count() or 2
    reserve = reserve if reserve is not None else max(1, cpus // 4)
    return max(1, min(cap, cpus - reserve))


def safe_num_workers(cap: int = 2) -> int:
    """DataLoader workers: half the cores, capped (Kaggle 4 vCPU -> 2)."""
    return max(1, min(cap, (os.cpu_count() or 2) // 2))


def word_at(text: str, index: int | str | None) -> str | None:
    """Word at a word index (MeDAL's ``location``); None when out of range."""
    try:
        i = int(index)
    except (TypeError, ValueError):
        return None
    words = (text or "").split()
    return words[i] if 0 <= i < len(words) else None


def counters_delta(a: Counter, b: Counter) -> Counter:
    """Multiset difference ``a - b`` (what is in a but not in b)."""
    return a - b


def load_yaml(path: str | Path) -> dict:
    """Read a YAML config (pyyaml is the only runtime dep needed on the dev box)."""
    import yaml  # local import keeps the module importable without pyyaml

    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: config root must be a mapping")
    return data


def deep_get(cfg: dict, dotted: str, default: Any = None) -> Any:
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node
