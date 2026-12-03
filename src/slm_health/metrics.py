"""Scoring helpers: abbreviation match, readability, omission, BERTScore.

Everything here is pure stdlib by default so it imports on the CPU-only dev box.
``textstat`` / ``bert_score`` / ``sentence_transformers`` are used when present
(the GPU box) and lazily imported; documented fallbacks keep tests runnable.
"""

from __future__ import annotations

import difflib
import math
import re
import unicodedata
from typing import Iterable, Sequence

# --------------------------------------------------------------------------- #
# answer normalisation + matching (Task 1)
# --------------------------------------------------------------------------- #
_SPACE_RE = re.compile(r"\s+", re.UNICODE)


def normalise_answer(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace (Devanagari-safe).

    ``str.isalnum`` / ``\\w`` drop combining marks (Devanagari matras), so keep
    Unicode letters, marks and numbers explicitly.
    """
    text = (text or "").lower().replace("_", " ")
    kept = [
        ch if (ch.isspace() or unicodedata.category(ch)[0] in "LMN") else " "
        for ch in text
    ]
    return _SPACE_RE.sub(" ", "".join(kept)).strip()


def exact_match(pred: str, gold: str) -> float:
    """1.0 when the normalised strings are identical, else 0.0."""
    return 1.0 if normalise_answer(pred) == normalise_answer(gold) else 0.0


def fuzzy_ratio(pred: str, gold: str) -> float:
    """Token-sort ratio in [0, 1] — robust to word-order differences."""
    a = " ".join(sorted(normalise_answer(pred).split()))
    b = " ".join(sorted(normalise_answer(gold).split()))
    if not a and not b:
        return 1.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def fuzzy_match(pred: str, gold: str, threshold: float = 0.80) -> bool:
    return fuzzy_ratio(pred, gold) >= threshold


def semantic_match(pred: str, ref: str, threshold: float = 0.80,
                   model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> bool:
    """Convenience wrapper around ``semantic_similarities`` for one pair."""
    return semantic_similarities([pred], [ref], model_name=model_name)[0] >= threshold


def semantic_similarities(preds: Sequence[str], refs: Sequence[str],
                          model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> list[float]:
    """Cosine similarity via sentence-transformers (GPU box only)."""
    if len(preds) != len(refs):
        raise ValueError("preds and refs must have the same length")
    from .compat import disable_broken_torchvision

    disable_broken_torchvision()
    try:
        from sentence_transformers import SentenceTransformer  # lazy, heavy

        model = SentenceTransformer(model_name)
    except Exception as exc:  # pragma: no cover - depends on machine
        raise RuntimeError(
            "semantic scoring needs sentence-transformers; install it on the GPU box "
            "(pip install sentence-transformers) or use fuzzy/exact matching. "
            f"Underlying error: {type(exc).__name__}: {exc}"
        ) from exc
    import numpy as np

    a = model.encode(list(preds), normalize_embeddings=True)
    b = model.encode(list(refs), normalize_embeddings=True)
    return [float(x) for x in np.sum(a * b, axis=1)]


# --------------------------------------------------------------------------- #
# readability (FKGL / SMOG / FRE)
# --------------------------------------------------------------------------- #
_VOWEL_GROUP = re.compile(r"[aeiouy]+", re.IGNORECASE)
_WORD_RE = re.compile(r"[A-Za-z]+(?:['-][A-Za-z]+)*")
_SENT_SPLIT = re.compile(r"[.!?]+(?:\s+|$)")


def count_syllables(word: str) -> int:
    """Classic vowel-group heuristic (textstat-compatible enough for fallback)."""
    w = re.sub(r"[^a-z]", "", (word or "").lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    n = len(_VOWEL_GROUP.findall(w))
    if w.endswith("le") and len(w) > 2 and w[-3] not in "aeiouy":
        n += 1
    return max(1, n)


def text_components(text: str) -> dict:
    """Word/sentence/syllable counts shared by the readability formulas."""
    sentences = [s for s in _SENT_SPLIT.split(text or "") if s.strip()]
    words = _WORD_RE.findall(text or "")
    syllables = sum(count_syllables(w) for w in words)
    polysyllables = sum(1 for w in words if count_syllables(w) >= 3)
    n_sent = max(1, len(sentences))
    n_words = max(1, len(words))
    return {
        "sentences": len(sentences),
        "words": len(words),
        "syllables": syllables,
        "polysyllables": polysyllables,
        "avg_sentence_length": len(words) / n_sent,
        "syllables_per_word": syllables / n_words,
    }


def _fallback_scores(text: str) -> dict:
    c = text_components(text)
    fkgl = 0.39 * c["avg_sentence_length"] + 11.8 * c["syllables_per_word"] - 15.59
    smog = 1.0430 * math.sqrt(c["polysyllables"] * 30.0 / max(1, c["sentences"])) + 3.1291
    fre = 206.835 - 1.015 * c["avg_sentence_length"] - 84.6 * c["syllables_per_word"]
    return {"fkgl": fkgl, "smog": smog, "fre": fre, **c, "source": "fallback"}


def fkgl(text: str) -> float:
    return float(readability(text)["fkgl"])


def smog(text: str) -> float:
    return float(readability(text)["smog"])


def flesch_reading_ease(text: str) -> float:
    return float(readability(text)["fre"])


def readability(text: str, prefer_textstat: bool = True) -> dict:
    """FKGL (primary), SMOG, Flesch Reading Ease + component stats.

    Uses ``textstat`` when installed (the report numbers), otherwise the
    documented pure-python approximation so dev-box tests still run.
    """
    if not (text or "").strip():
        return {"fkgl": 0.0, "smog": 0.0, "fre": 0.0, **text_components(""),
                "source": "empty"}
    if prefer_textstat:
        try:
            import textstat  # lazy, not installed on the dev box
            comps = text_components(text)
            return {
                "fkgl": float(textstat.flesch_kincaid_grade(text)),
                "smog": float(textstat.smog_index(text)),
                "fre": float(textstat.flesch_reading_ease(text)),
                **comps,
                "source": "textstat",
            }
        except ImportError:
            pass
    return _fallback_scores(text)


# --------------------------------------------------------------------------- #
# omission (content units -> output)
# --------------------------------------------------------------------------- #
def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", normalise_answer(text)))


def unit_present(unit: str, output: str) -> bool:
    """A unit counts as present if its normalised text or all its tokens appear."""
    u = normalise_answer(unit)
    if not u:
        return True
    out = normalise_answer(output)
    if u in out:
        return True
    ut = _tokens(unit)
    return bool(ut) and ut.issubset(_tokens(output))


def omission_rate(units: Iterable[dict], output: str) -> dict:
    """Fraction of gold content units dropped by the rewrite.

    ``units`` items look like ``{"type": "dose", "value": "...", "critical": False}``.
    Critical units (red flags) are also reported separately — they must be zero.
    """
    units = list(units or [])
    dropped = [u for u in units if not unit_present(str(u.get("value", "")), output)]
    critical = [u for u in dropped if u.get("critical")]
    n = len(units)
    return {
        "n_units": n,
        "dropped": len(dropped),
        "rate": (len(dropped) / n) if n else 0.0,
        "dropped_values": [u.get("value") for u in dropped],
        "critical_dropped": len(critical),
        "critical_values": [u.get("value") for u in critical],
    }


# --------------------------------------------------------------------------- #
# BERTScore (secondary only)
# --------------------------------------------------------------------------- #
def bertscore(preds: Sequence[str], refs: Sequence[str], lang: str = "en") -> dict:
    """Mean BERTScore F1 (GPU box only; n-gram metrics correlate poorly with factuality)."""
    try:
        from bert_score import score as _score  # lazy, heavy
    except ImportError as exc:  # pragma: no cover - depends on machine
        raise RuntimeError(
            "BERTScore needs bert-score; install it on the GPU box "
            "(pip install bert-score) or skip this secondary metric."
        ) from exc
    precision, recall, f1 = _score(list(preds), list(refs), lang=lang, verbose=False)
    return {
        "precision": float(precision.mean()),
        "recall": float(recall.mean()),
        "f1": float(f1.mean()),
    }
