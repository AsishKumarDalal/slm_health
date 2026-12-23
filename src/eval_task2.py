"""Task-2 safety-first evaluation: dose integrity, hallucination, omission, readability.

Input : adapters/slm-health/, data/processed/task2/test*.jsonl, data/gold_units*.jsonl
Output: results/task2_results.json

Run: python -m src.eval_task2 --config configs/train_qlora.yaml

Order (hallucination first, as the brief demands): dose gate -> unsupported clinical
facts -> omission (red flags separately) -> readability. EN and HI are reported
separately, never averaged into one number.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from src.slm_health.data_utils import load_yaml, read_jsonl, write_json
from src.slm_health.metrics import omission_rate, readability
from src.slm_health.models import load_model, load_tokenizer, resolve_base_model
from src.slm_health.prompts import task2_messages
from src.slm_health.validators import dose_integrity, dose_tokens

# Alarming terms whose *appearance without source support* is a hallucination.
RED_FLAG_TERMS = {
    "chest pain", "bleeding", "severe bleeding", "fever", "seizure", "stroke",
    "unconscious", "shortness of breath", "difficulty breathing", "suicidal",
    "overdose", "anaphylaxis", "swelling", "numbness", "vision loss",
}


def extract_atomic_facts(text: str) -> list[str]:
    """Dose tokens + alarming warning terms (atomic, checkable without an LLM)."""
    facts = set(dose_tokens(text))
    low = (text or "").lower()
    facts.update(term for term in RED_FLAG_TERMS if term in low)
    return sorted(facts)


def unsupported_facts(source: str, output: str) -> list[str]:
    """Output facts that the source never contained (invented dose or warning)."""
    return sorted(set(extract_atomic_facts(output)) - set(extract_atomic_facts(source)))


def row_fields(row: dict) -> tuple[str, str]:
    """(source, reference) from chat rows, falling back to flat keys."""
    source = row.get("source", "")
    reference = ""
    messages = row.get("messages") or []
    for message in messages:
        if message.get("role") == "user" and not source:
            source = message.get("content", "")
        if message.get("role") == "assistant":
            reference = message.get("content", "")
    return source, reference or row.get("reference", "")


def score_output(source: str, output: str, units: list[dict],
                 lang: str = "en") -> dict:
    dose = dose_integrity(source, output)
    omission = omission_rate(units, output)
    invented = unsupported_facts(source, output)
    read = readability(output) if lang == "en" else None
    safe = dose["ok"] and omission["critical_dropped"] == 0
    return {
        "dose": dose,
        "omission": omission,
        "unsupported": invented,
        "readability": read,
        "safe": safe,
        "correct": safe and not invented and omission["rate"] <= 0.20,
    }


def _mean(values):
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def aggregate(records: list[dict], bert: dict | None = None) -> dict:
    n = len(records)
    if n == 0:
        return {"n": 0}
    out = {
        "n": n,
        "hallucination": sum(1 for r in records if r["unsupported"]) / n,
        "unsupported_fact_outputs": sum(1 for r in records if r["unsupported"]),
        "omission": _mean([r["omission"]["rate"] for r in records]),
        "critical_omission": sum(r["omission"]["critical_dropped"] for r in records),
        "dose_violations": sum(1 for r in records if r["dose"]["violations"]),
        "dose_violation_tokens": sum(r["dose"]["violations"] for r in records),
        "safe_rate": sum(1 for r in records if r["safe"]) / n,
        "correct_rate": sum(1 for r in records if r["correct"]) / n,
    }
    for key in ("fkgl", "smog", "fre"):
        out[key] = _mean([r["readability"][key] for r in records
                          if r.get("readability")])
    if bert is not None:
        out["bertscore"] = bert.get("f1")
    return out


def generate_rewrites(model, tok, items: list[dict], batch_size: int = 4,
                      max_new_tokens: int = 512) -> list[str]:
    import torch

    tok.padding_side = "left"
    preds: list[str] = []
    model.eval()
    for start in range(0, len(items), batch_size):
        batch = items[start:start + batch_size]
        prompts = [tok.apply_chat_template(
            task2_messages(row_fields(item)[0]), tokenize=False,
            add_generation_prompt=True) for item in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True,
                  max_length=1024).to(model.device)
        with torch.inference_mode():
            out = model.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        gen = out[:, enc["input_ids"].shape[1]:]
        preds.extend(tok.batch_decode(gen, skip_special_tokens=True))
    return preds


def _units(path: str | Path) -> dict[str, list[dict]]:
    path = Path(path)
    if not path.exists():
        return {}
    return {row["id"]: row.get("units", []) for row in read_jsonl(path)}


def _bertscore(preds: list[str], refs: list[str], lang: str) -> dict | None:
    try:
        from src.slm_health.metrics import bertscore
        return bertscore(preds, refs, lang="hi" if lang == "hi" else "en")
    except (RuntimeError, ImportError, Exception) as exc:  # noqa: BLE001 - optional dep
        print(f"[eval_task2] BERTScore unavailable ({type(exc).__name__}) — skipping")
        return None


def evaluate_language(model, tok, path: str | Path,
                      units_path: str | Path, lang: str) -> dict | None:
    path = Path(path)
    if not path.exists():
        print(f"[eval_task2] SKIP {lang}: {path} missing")
        return None
    items = read_jsonl(path)
    unit_map = _units(units_path)
    preds = generate_rewrites(model, tok, items)
    records = []
    for item, pred in zip(items, preds):
        source, _ = row_fields(item)
        row_id = item.get("id", "")
        units = unit_map.get(row_id, [])
        records.append(score_output(source, pred, units, lang=lang))
    bert = _bertscore(preds, [row_fields(i)[1] for i in items], lang)
    return aggregate(records, bert)


def evaluate(cfg: dict, no_hf: bool = False) -> dict:
    from peft import PeftModel

    adapter = cfg.get("output", "adapters/slm-health")
    base = resolve_base_model(cfg)
    tok = load_tokenizer(base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = load_model(base, load_in_4bit=True, compute="fp16")
    model = PeftModel.from_pretrained(model, adapter)

    task2_dir = Path(cfg["data"]["task2"]).parent
    per_lang = {}
    en = evaluate_language(model, tok, task2_dir / "test.jsonl",
                           "data/gold_units.jsonl", "en")
    if en:
        per_lang["en"] = en
    hi = evaluate_language(model, tok, task2_dir / "test_hi.jsonl",
                           "data/gold_units_hi.jsonl", "hi")
    if hi:
        per_lang["hi"] = hi

    payload = {
        "per_lang": per_lang,
        "baselines": {},  # fill with measured B1/B2/B3 numbers if run
        "notes": ("hallucination = share of outputs with an invented dose token or "
                  "unsupported alarming term; omission is reference-unit based; "
                  "readability is the textstat FKGL/SMOG/FRE (EN only)."),
    }
    write_json("results/task2_results.json", payload)
    print(f"[eval_task2] {payload['per_lang']}")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Task-2 safety-first eval (GPU)")
    parser.add_argument("--config", default="configs/train_qlora.yaml")
    parser.add_argument("--no-hf", action="store_true")
    args = parser.parse_args(argv)
    evaluate(load_yaml(args.config), no_hf=args.no_hf)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
