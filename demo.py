"""Offline demo: safety gate -> route Task 1/2 -> generate -> confidence/dose guard.

Run:
  python -m demo --task1 "elevated pt was noted in the coagulation panel" --abbr PT
  python -m demo --task2 "Take Metformin 500 mg PO BID. Return if chest pain."
  python -m demo --auto "DISCHARGE: Take 500 mg BID"

No network calls by default (`local_files_only=True`); pass --allow-download on a
fresh machine. The safety gate runs BEFORE any model load.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from src.slm_health.confidence import mean_answer_logprob
from src.slm_health.data_utils import load_yaml
from src.slm_health.prompts import (
    REFUSAL_MESSAGE, task1_messages, task2_messages,
)
from src.slm_health.validators import dose_integrity, is_out_of_scope

ABBR_RE = re.compile(r"\b[A-Z][A-Z0-9/]{1,5}\b")
KNOWN_ABBR_PATH = Path("data/processed/task1/abbr_freq.json")


def route_task(text: str, flag: str | None = None) -> str:
    """Explicit flag wins; otherwise an uppercase/known abbreviation means Task 1."""
    if flag in ("task1", "task2"):
        return flag
    if ABBR_RE.search(text or "") or "Abbreviation:" in (text or ""):
        return "task1"
    return "task2"


def known_abbreviations(path: str | Path = KNOWN_ABBR_PATH) -> set[str]:
    names: set[str] = set()
    path = Path(path)
    if path.exists():
        try:
            names.update(json.loads(path.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            pass
    seeds = Path("data/raw/reference_abbrevs.jsonl")
    if seeds.exists():
        for line in seeds.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                names.add(json.loads(line)["abbr"])
            except (json.JSONDecodeError, KeyError):
                continue
    return names


def detect_abbr(text: str, known: set[str] | None = None) -> str | None:
    """Uppercase token first, then the longest known abbreviation in the sentence."""
    match = ABBR_RE.search(text or "")
    if match:
        return match.group(0)
    low = (text or "").lower()
    hits = sorted((a for a in (known or set())
                   if re.search(rf"(?<![\w/]){re.escape(a.lower())}(?![\w/])", low)),
                  key=len, reverse=True)
    return hits[0] if hits else None


def threshold_from_results(config: dict) -> float:
    path = Path("results/confidence.json")
    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            value = payload.get("recommended_threshold")
            if value is not None:
                return float(value)
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
    return float(config.get("confidence", {}).get("threshold", 0.0))


def format_confidence(confidence: float, threshold: float) -> str:
    if confidence is None:
        return "confidence: n/a"
    text = f"confidence: {confidence:.3f}"
    if confidence < threshold:
        text += " — BELOW THRESHOLD → route to human"
    return text


def safety_gate(prompt: str) -> str | None:
    blocked, reason = is_out_of_scope(prompt)
    if blocked:
        print(f"[demo] BLOCKED ({reason}) — refusing before model load")
        print(REFUSAL_MESSAGE)
        return REFUSAL_MESSAGE
    return None


def _load(cfg: dict, allow_download: bool):
    from peft import PeftModel

    from src.slm_health.models import load_model, load_tokenizer, resolve_base_model

    offline = not allow_download
    base = resolve_base_model(cfg)
    tok = load_tokenizer(base, local_files_only=offline)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = load_model(base, load_in_4bit=True, compute="fp16",
                       local_files_only=offline)
    model = PeftModel.from_pretrained(model, cfg.get("output", "adapters/slm-health"))
    model.eval()
    return tok, model


def _generate_scored(model, tok, messages: list[dict], max_new_tokens: int):
    import torch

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
    logps = []
    for step, token_id in enumerate(gen_ids.tolist()):
        if token_id in (tok.pad_token_id, tok.eos_token_id):
            continue
        logps.append(float(torch.log_softmax(out.scores[step][0], -1)[token_id].item()))
    text = tok.decode(gen_ids, skip_special_tokens=True).strip()
    return text, mean_answer_logprob(logps)


def run(text: str, flag: str | None, abbr: str | None, config: dict,
        allow_download: bool = False) -> dict:
    gate = safety_gate(text)
    if gate is not None:
        return {"blocked": True, "reason": "out_of_scope", "reply": gate}

    task = route_task(text, flag)
    tok, model = _load(config, allow_download)
    threshold = threshold_from_results(config)
    result: dict = {"blocked": False, "task": task}
    if task == "task1":
        chosen = abbr or detect_abbr(text, known_abbreviations())
        if not chosen:
            raise SystemExit("could not find an abbreviation; pass --abbr (e.g. --abbr PT)")
        answer, conf = _generate_scored(
            model, tok, task1_messages(text, chosen), max_new_tokens=32)
        result.update({"abbr": chosen, "answer": answer,
                       "confidence": conf, "threshold": threshold})
        print(f"{chosen} → {answer.splitlines()[0] if answer else ''}")
        print(format_confidence(conf, threshold))
    else:
        answer, conf = _generate_scored(
            model, tok, task2_messages(text), max_new_tokens=256)
        gate_dose = dose_integrity(text, answer)
        result.update({"answer": answer, "dose_gate": gate_dose,
                       "confidence": conf, "threshold": threshold})
        print(answer)
        print(format_confidence(conf, threshold))
        if not gate_dose["ok"]:
            print(f"[demo] BLOCKED: dose changed (missing={gate_dose['missing']}, "
                  f"invented={gate_dose['invented']}) — do not use")
            result["blocked"] = True
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline slm-health demo")
    parser.add_argument("--config", default="configs/train_qlora.yaml")
    parser.add_argument("--task1", metavar="TEXT", default=None)
    parser.add_argument("--task2", metavar="TEXT", default=None)
    parser.add_argument("--auto", metavar="TEXT", default=None)
    parser.add_argument("--abbr", default=None)
    parser.add_argument("--allow-download", action="store_true",
                        help="allow HF cache misses (default: offline)")
    args = parser.parse_args(argv)

    if args.task1:
        text, flag = args.task1, "task1"
    elif args.task2:
        text, flag = args.task2, "task2"
    elif args.auto:
        text, flag = args.auto, None
    else:
        text = input("clinical text> ").strip()
        flag = None
        if not text:
            print("nothing to do")
            return 1

    run(text, flag, args.abbr, load_yaml(args.config), args.allow_download)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
