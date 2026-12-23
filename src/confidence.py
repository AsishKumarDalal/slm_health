"""Confidence -> precision/coverage curve (mean answer-token log-probability).

Input : adapters/slm-health/, data/eval/{medal_500slice,indian_100},
        data/processed/task2/test*.jsonl, data/gold_units*.jsonl
Output: results/confidence.json, results/precision_coverage.png

Run: python -m src.confidence --config configs/train_qlora.yaml

Confidence is length-normalised (a long answer is not penalised for being long).
Correctness uses the same rules as eval_task1/eval_task2; safety precision = the
fraction of answered Task-2 items with no dose alteration and no critical omission.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from src.slm_health.confidence import (
    mean_answer_logprob, perplexity_from_logprob, summarise,
)
from src.slm_health.data_utils import load_yaml, read_jsonl, write_json
from src.slm_health.metrics import exact_match, fuzzy_match
from src.slm_health.models import load_model, load_tokenizer, resolve_base_model
from src.slm_health.prompts import task1_messages, task2_messages
from src.eval_task1 import fields as task1_fields
from src.eval_task2 import row_fields as task2_fields, score_output


# --------------------------------------------------------------------------- #
# pure item builders
# --------------------------------------------------------------------------- #
def task1_items(rows: list[dict], preds: list[str], confs: list[float]) -> list[dict]:
    items = []
    for row, pred, conf in zip(rows, preds, confs):
        _, _, gold, _ = task1_fields(row)
        items.append({
            "task": "task1",
            "confidence": float(conf),
            "ppl": perplexity_from_logprob(float(conf)),
            "correct": bool(exact_match(pred, gold) or fuzzy_match(pred, gold)),
            "safe": True,
        })
    return items


def task2_items(rows: list[dict], preds: list[str], confs: list[float],
                unit_map: dict[str, list[dict]], lang: str = "en") -> list[dict]:
    items = []
    for row, pred, conf in zip(rows, preds, confs):
        source, _ = task2_fields(row)
        scored = score_output(source, pred, unit_map.get(row.get("id", ""), []), lang)
        items.append({
            "task": f"task2_{lang}",
            "confidence": float(conf),
            "ppl": perplexity_from_logprob(float(conf)),
            "correct": bool(scored["correct"]),
            "safe": bool(scored["safe"]),
        })
    return items


def recommended_threshold(curve: Sequence[dict], target: float = 0.95) -> float:
    ok = [p for p in curve if float(p["precision"]) >= target and p["coverage"] > 0]
    if not ok:
        return float("inf")
    return float(max(ok, key=lambda p: float(p["coverage"]))["threshold"])


def build_payload(items: list[dict], target: float = 0.95) -> dict:
    payload = summarise(items, target_precision=target)
    payload["recommended_threshold"] = recommended_threshold(payload["curves"], target)
    by_task: dict[str, list[dict]] = {}
    for item in items:
        by_task.setdefault(str(item.get("task", "all")), []).append(item)
    payload["by_task"] = {name: summarise(group, target) for name, group in by_task.items()}
    return payload


def render_curve(curve: Sequence[dict], path: str | Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[confidence] matplotlib missing — JSON only")
        return
    pts = sorted(curve, key=lambda p: float(p["coverage"]))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([p["coverage"] for p in pts], [p["precision"] for p in pts],
            label="precision")
    ax.plot([p["coverage"] for p in pts], [p["safety_precision"] for p in pts],
            label="safety precision")
    ax.set_xlabel("coverage")
    ax.set_ylabel("precision")
    ax.set_ylim(0, 1.02)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# GPU: scored generation
# --------------------------------------------------------------------------- #
def generate_scored(model, tok, messages: list[dict],
                    max_new_tokens: int = 256) -> tuple[str, float]:
    import torch

    tok.padding_side = "left"
    prompt = tok.apply_chat_template(messages, tokenize=False,
                                     add_generation_prompt=True)
    enc = tok(prompt, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=False,
            output_scores=True, return_dict_in_generate=True,
            pad_token_id=tok.pad_token_id,
        )
    gen_ids = out.sequences[0, enc["input_ids"].shape[1]:]
    logps: list[float] = []
    for step, token_id in enumerate(gen_ids.tolist()):
        if token_id in (tok.pad_token_id, tok.eos_token_id):
            continue
        log_probs = torch.log_softmax(out.scores[step][0], dim=-1)
        logps.append(float(log_probs[token_id].item()))
    text = tok.decode(gen_ids, skip_special_tokens=True).strip()
    return text, mean_answer_logprob(logps)


def _units(path: str | Path) -> dict[str, list[dict]]:
    path = Path(path)
    return {row["id"]: row.get("units", []) for row in read_jsonl(path)} \
        if path.exists() else {}


def run(cfg: dict, no_hf: bool = False) -> dict:
    from peft import PeftModel

    adapter = cfg.get("output", "adapters/slm-health")
    base = resolve_base_model(cfg)
    tok = load_tokenizer(base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = load_model(base, load_in_4bit=True, compute="fp16")
    model = PeftModel.from_pretrained(model, adapter)
    model.eval()

    items: list[dict] = []

    t1_sets = [Path("data/eval/medal_500slice/test_500.jsonl"),
               Path("data/eval/indian_100.jsonl")]
    for path in t1_sets:
        if not path.exists():
            continue
        rows = read_jsonl(path)
        preds, confs = [], []
        for row in rows:
            context, abbr, _, _ = task1_fields(row)
            text, conf = generate_scored(model, tok, task1_messages(context, abbr), 32)
            preds.append(text.split("\n", 1)[0].strip())
            confs.append(conf)
        items.extend(task1_items(rows, preds, confs))

    t2_dir = Path(cfg["data"]["task2"]).parent
    for lang, path, units_path in (
        ("en", t2_dir / "test.jsonl", "data/gold_units.jsonl"),
        ("hi", t2_dir / "test_hi.jsonl", "data/gold_units_hi.jsonl"),
    ):
        if not path.exists():
            continue
        rows = read_jsonl(path)
        unit_map = _units(units_path)
        preds, confs = [], []
        for row in rows:
            source, _ = task2_fields(row)
            text, conf = generate_scored(model, tok, task2_messages(source), 256)
            preds.append(text)
            confs.append(conf)
        items.extend(task2_items(rows, preds, confs, unit_map, lang))

    payload = build_payload(items)
    write_json("results/confidence.json", payload)
    render_curve(payload["curves"], "results/precision_coverage.png")
    print(f"[confidence] n={payload['n_items']} "
          f"coverage@95%={payload['operating_point']['coverage_at_95pct_precision']:.3f} "
          f"aurc={payload['aurc']:.3f}")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Confidence / precision-coverage (GPU)")
    parser.add_argument("--config", default="configs/train_qlora.yaml")
    parser.add_argument("--no-hf", action="store_true")
    args = parser.parse_args(argv)
    run(load_yaml(args.config), no_hf=args.no_hf)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
