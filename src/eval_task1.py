"""Task-1 evaluation: exact match (+ fuzzy/semantic secondaries) on three sets.

Input : adapters/slm-health/, data/processed/task1/test.jsonl,
        data/eval/medal_500slice/test_500.jsonl (published 500-item protocol),
        data/eval/indian_100.jsonl (frozen)
Output: results/task1_results.json

Run: python -m src.eval_task1 --config configs/train_qlora.yaml
The test split is scored exactly once; no checkpoint selection happens here.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.slm_health.data_utils import load_yaml, read_jsonl, write_json
from src.slm_health.metrics import (
    exact_match, fuzzy_match, fuzzy_ratio, semantic_similarities,
)
from src.slm_health.models import load_model, load_tokenizer, resolve_base_model
from src.slm_health.prompts import task1_messages

BASELINES = {"gpt4_zeroshot": 0.832, "flan_t5_ft": 0.419}


def fields(row: dict) -> tuple[str, str, str, bool]:
    """(context, abbr, gold, ambiguous) from chat or flat rows."""
    ambiguous = bool(row.get("ambiguous", False))
    if row.get("messages"):
        messages = row["messages"]
        gold = messages[-1].get("content", "") if messages else ""
        context, abbr = "", ""
        for message in messages:
            content = message.get("content", "")
            if content.startswith("Sentence: "):
                rest = content[len("Sentence: "):]
                context = rest.split("\nAbbreviation:", 1)[0]
                if "\nAbbreviation:" in rest:
                    abbr = rest.split("\nAbbreviation:", 1)[1].split("\n", 1)[0].strip()
        return context, abbr, gold, ambiguous
    return (row.get("input") or row.get("context") or "", row.get("abbr", ""),
            row.get("gold") or row.get("label") or "", ambiguous)


def score_set(items: list[dict], preds: list[str], semantic: list[float] | None = None) -> dict:
    assert len(items) == len(preds), "one prediction per item"
    rows = []
    for item, pred in zip(items, preds):
        _, _, gold, ambiguous = fields(item)
        ratio = fuzzy_ratio(pred, gold)
        rows.append({
            "em": exact_match(pred, gold),
            "fuzzy": 1.0 if fuzzy_match(pred, gold) else 0.0,
            "fuzzy_similarity": ratio,
            "ambiguous": ambiguous,
        })
    n = len(rows)
    out = {
        "n": n,
        "em": sum(r["em"] for r in rows) / n if n else 0.0,
        "fuzzy": sum(r["fuzzy"] for r in rows) / n if n else 0.0,
        "fuzzy_similarity": (sum(r["fuzzy_similarity"] for r in rows) / n) if n else 0.0,
    }
    if semantic is not None and n:
        out["semantic"] = sum(semantic) / n
    amb = [r for r in rows if r["ambiguous"]]
    out["ambiguous_n"] = len(amb)
    out["ambiguous_em"] = (sum(r["em"] for r in amb) / len(amb)) if amb else 0.0
    return out


def generate_predictions(model, tok, items: list[dict], batch_size: int = 16,
                         max_new_tokens: int = 32) -> list[str]:
    import torch

    tok.padding_side = "left"
    preds: list[str] = []
    model.eval()
    for start in range(0, len(items), batch_size):
        batch = items[start:start + batch_size]
        prompts = []
        for item in batch:
            context, abbr, _, _ = fields(item)
            prompts.append(tok.apply_chat_template(
                task1_messages(context, abbr), tokenize=False,
                add_generation_prompt=True))
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True,
                  max_length=1024).to(model.device)
        with torch.inference_mode():
            out = model.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        gen = out[:, enc["input_ids"].shape[1]:]
        for row in gen:
            text = tok.decode(row, skip_special_tokens=True).strip()
            preds.append(text.split("\n", 1)[0].strip())
    return preds


def _semantic(preds: list[str], golds: list[str]) -> list[float] | None:
    try:
        return semantic_similarities(preds, golds)
    except (RuntimeError, ImportError):
        print("[eval_task1] semantic scoring unavailable — fuzzy/EM only")
        return None


def evaluate(cfg: dict, no_hf: bool = False) -> dict:
    from peft import PeftModel

    adapter = cfg.get("output", "adapters/slm-health")
    base = resolve_base_model(cfg)
    tok = load_tokenizer(base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = load_model(base, load_in_4bit=True, compute="fp16")
    model = PeftModel.from_pretrained(model, adapter)

    task1_dir = Path(cfg["data"]["task1"]).parent
    sets: dict[str, dict] = {}
    data = {
        "medal_test": task1_dir / "test.jsonl",
        "bench_500": Path("data/eval/medal_500slice/test_500.jsonl"),
        "indian_100": Path("data/eval/indian_100.jsonl"),
    }
    for name, path in data.items():
        if not path.exists():
            print(f"[eval_task1] SKIP {name}: {path} missing")
            continue
        items = read_jsonl(path)
        preds = generate_predictions(model, tok, items)
        golds = [fields(item)[2] for item in items]
        semantic = _semantic(preds, golds) if len(items) <= 500 else None
        sets[name] = score_set(items, preds, semantic)
        print(f"[eval_task1] {name}: {sets[name]}")

    payload = {
        "model": f"{base} + slm-health adapter",
        "sets": sets,
        "baselines": BASELINES,
    }
    write_json("results/task1_results.json", payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Task-1 exact-match eval (GPU)")
    parser.add_argument("--config", default="configs/train_qlora.yaml")
    parser.add_argument("--no-hf", action="store_true")
    args = parser.parse_args(argv)
    evaluate(load_yaml(args.config), no_hf=args.no_hf)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
