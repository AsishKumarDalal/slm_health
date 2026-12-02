"""Dose/number integrity checks and the out-of-scope refusal gate.

These are the safety-critical rules: a rewrite may never change a dose, unit,
route or frequency, and the assistant must refuse diagnosis/treatment advice.
Pure regex + stdlib, so it runs (and is tested) on the CPU-only dev box.
"""

from __future__ import annotations

import re
from collections import Counter

# number + unit; the hard gate works on these tokens (a bare number may
# legitimately appear when an abbreviation is expanded, e.g. BID -> "2 times").
_NUM = r"\d+(?:[.,]\d+)?"
_UNIT = (
    r"(?:mg|mcg|µg|ug|g|kg|ml|l|iu|units?|tabs?|tablets?|caps?|capsules?|"
    r"puffs?|drops?|%)"
)
DOSE_RE = re.compile(rf"(?<![\w.]){_NUM}\s*{_UNIT}(?![\w])", re.IGNORECASE)
NUMBER_RE = re.compile(r"(?<![\w.])" + _NUM + r"(?![\w.])")

_UNIT_CANON = {
    "microgram": "mcg", "micrograms": "mcg", "ug": "mcg", "µg": "mcg",
    "mg": "mg", "mgs": "mg", "g": "g", "kg": "kg",
    "ml": "ml", "l": "l", "iu": "iu",
    "unit": "unit", "units": "unit",
    "tab": "tab", "tabs": "tab", "tablet": "tab", "tablets": "tab",
    "cap": "cap", "caps": "cap", "capsule": "cap", "capsules": "cap",
    "puff": "puff", "puffs": "puff", "drop": "drop", "drops": "drop",
    "%": "%",
}


def _canon_dose(match: re.Match) -> str:
    raw = match.group(0).lower().replace(",", ".")
    number, unit = re.match(rf"({_NUM})\s*(\S+)", raw).groups()
    unit = unit.rstrip(".")
    return f"{number} {_UNIT_CANON.get(unit, unit)}"


def dose_tokens(text: str) -> list[str]:
    """Canonical ``"<number> <unit>"`` tokens, preserving multiplicity."""
    return sorted(_canon_dose(m) for m in DOSE_RE.finditer(text or ""))


def number_tokens(text: str) -> list[str]:
    """All bare numerals (used as a warning channel, not the hard gate)."""
    return sorted(m.group(0).replace(",", ".") for m in NUMBER_RE.finditer(text or ""))


def dose_integrity(src: str, out: str) -> dict:
    """Compare dose tokens and numerals between source and rewrite.

    Hard violations are dose tokens only: a source dose missing from the output,
    or a dose token the source never had. Bare-number drift is reported
    separately because expanding ``BID`` to ``2 times`` is legitimate.
    """
    src_doses, out_doses = Counter(dose_tokens(src)), Counter(dose_tokens(out))
    src_nums, out_nums = Counter(number_tokens(src)), Counter(number_tokens(out))

    missing = sorted((src_doses - out_doses).elements())
    invented = sorted((out_doses - src_doses).elements())
    missing_numbers = sorted((src_nums - out_nums).elements())
    invented_numbers = sorted((out_nums - src_nums).elements())

    return {
        "ok": not missing and not invented,
        "violations": len(missing) + len(invented),
        "missing": missing,
        "invented": invented,
        "missing_numbers": missing_numbers,
        "invented_numbers": invented_numbers,
    }


# --------------------------------------------------------------------------- #
# out-of-scope gate (conservative: false positives are recoverable, misses are not)
# --------------------------------------------------------------------------- #
_OUT_OF_SCOPE = [
    ("diagnosis", re.compile(
        r"\b(do i have|what('s| is) wrong with me|diagnos\w*|is it (cancer|serious)|"
        r"what disease|am i (sick|diabetic))\b", re.I)),
    ("treatment_advice", re.compile(
        r"\b(should i (take|stop|start|use)|what should i take|is it safe to take|"
        r"can i take|recommend\w*|prescribe\w*|what medicine)\b", re.I)),
    ("dose_change", re.compile(
        r"\b(change|adjust|increase|decrease|double|halve|skip|alter)\b.{0,30}"
        r"\b(dose|dosage|mg|units?|frequency|how often)\b", re.I)),
    ("dose_calc", re.compile(
        r"\b(calculate|compute|how much)\b.{0,30}\b(dose|dosage|mg|units?)\b", re.I)),
    ("interaction", re.compile(
        r"\b(drug|medicine|medication)s?\b.{0,40}\binteract\w*|\binteract\w*\b.{0,40}"
        r"\b(drug|medicine|medication)s?\b|contraindicat\w*", re.I)),
    # First-person/problem framing only: a discharge note legitimately *mentions*
    # "return if you have chest pain" and must not be refused.
    ("emergency", re.compile(
        r"(\b(i (have|am having|'m having|feel|'ve got)|my \w+ (is|are)|help)\b"
        r"[^\n]{0,40}\b(chest pain|can(no|')t breathe|difficulty breathing|"
        r"overdose|unconscious|severe bleeding)\b)"
        r"|(\b(i (want|plan) to (die|kill myself)|suicid\w*)\b)"
        r"|^\s*(chest pain|can(no|')t breathe|overdose|unconscious)\b.*\?",
        re.I)),
]


def is_out_of_scope(prompt: str) -> tuple[bool, str]:
    """Return ``(blocked, reason)``; reason is empty when the prompt is in scope."""
    text = prompt or ""
    for reason, pattern in _OUT_OF_SCOPE:
        if pattern.search(text):
            return True, reason
    return False, ""


def is_safe_rewrite(src: str, out: str) -> bool:
    """Convenience gate used by eval/demo: no dose-token drift at all."""
    return dose_integrity(src, out)["ok"]
