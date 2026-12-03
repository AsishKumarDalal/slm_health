"""CPT evaluation: mean token NLL and perplexity on the held-out test split.

Input : configs/cpt.yaml + models/slm_med/ (or HF_REPO) + data/processed/cpt/test.jsonl
Output: results/cpt_eval.json

Run: python -m src.cpt_eval --config configs/cpt.yaml
Test loss is computed ONCE, after training; it is never used for model selection.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from src.slm_health.data_utils import load_yaml, read_jsonl, write_json
from src.slm_health.models import load_model, load_tokenizer
from src.slm_health.push import preflight_hf


def perplexity(mean_nll: float) -> float:
    return float(math.exp(mean_nll))


def evaluate(cfg: dict, no_hf: bool = False) -> dict:
    import torch

    local_dir = Path("models/slm_med")
    model_dir = str(local_dir) if local_dir.exists() else cfg.get("HF_REPO")
    if not model_dir or (str(local_dir) not in model_dir and no_hf):
        raise SystemExit("models/slm_med is missing and HF is disabled — run cpt_train first")
    tok = load_tokenizer(model_dir, trust_remote_code=True)
    model = load_model(model_dir, load_in_4bit=False, compute="fp16",
                       device_map="auto", trust_remote_code=True)
    model.eval()

    rows = read_jsonl(cfg["data"]["test"])
    assert rows, "CPT test split is empty — run cpt_prep"
    max_length = int(cfg.get("training", {}).get("max_length", 1024))
    # A full fp16 1.5B model plus 8 x 1024-token fp32 logits (~5 GiB) OOMs a T4;
    # 4 is still ~4x faster than 1 and leaves room for the logits.
    batch_size = int(cfg.get("training", {}).get("eval_batch", 4))
    total_loss, total_tokens = 0.0, 0.0
    for start in range(0, len(rows), batch_size):
        texts = [r["text"] for r in rows[start:start + batch_size]]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True,
                  max_length=max_length).to(model.device)
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        with torch.inference_mode():
            out = model(**enc, labels=labels)
        n = int(enc["attention_mask"].sum().item())
        total_loss += float(out.loss.item()) * n
        total_tokens += n
    mean_nll = total_loss / max(1.0, total_tokens)
    payload = {
        "test_loss": round(mean_nll, 6),
        "perplexity": round(perplexity(mean_nll), 4),
        "tokens": int(total_tokens),
        "n": len(rows),
        "max_length": max_length,
        "model_dir": model_dir,
        "n_gpus": torch.cuda.device_count(),
    }
    write_json("results/cpt_eval.json", payload)
    print(f"[cpt_eval] loss={payload['test_loss']} ppl={payload['perplexity']} "
          f"tokens={payload['tokens']}")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CPT test loss (GPU)")
    parser.add_argument("--config", default="configs/cpt.yaml")
    parser.add_argument("--no-hf", action="store_true")
    args = parser.parse_args(argv)
    cfg = load_yaml(args.config)
    if not args.no_hf:
        preflight_hf(cfg["HF_REPO"], no_hf=False,
                     clean_repo=bool(cfg.get("training", {}).get("clean_repo", True)))
    evaluate(cfg, no_hf=args.no_hf)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
