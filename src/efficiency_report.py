"""Efficiency report: measured VRAM, throughput, disk size, quantisation delta.

Input : adapters/slm-health/, optional results/task*_results_{fp16,int8,int4}.json
Output: results/efficiency.json, results/efficiency.md

Run: python -m src.efficiency_report --config configs/train_qlora.yaml

Nothing here is assumed: fields that were not measured are written as null and
render as "not measured". The CPU benchmark is opt-in (``efficiency.cpu_bench``)
because loading an fp16 1.5B model on a T4 box competes with the GPU job.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

from src.slm_health.data_utils import load_yaml, read_jsonl, write_json
from src.slm_health.models import load_model, load_tokenizer
from src.slm_health.prompts import task1_messages


def cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def machine_identity() -> dict:
    ram_gb = None
    try:
        ram_gb = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    except (ValueError, OSError, AttributeError):
        pass
    gpus = "none"
    try:
        import torch
        if torch.cuda.is_available():
            gpus = "; ".join(torch.cuda.get_device_name(i)
                             for i in range(torch.cuda.device_count()))
    except ImportError:
        pass
    return {
        "gpu": gpus,
        "cpu": cpu_model(),
        "ram_gb": ram_gb,
        "os": platform.platform(),
        "python": platform.python_version(),
    }


def dir_size_mb(path: str | Path) -> float:
    root = Path(path)
    if not root.exists():
        return 0.0
    total = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    return round(total / (1024 * 1024), 2)


def quantisation_delta(runs: dict[str, dict]) -> list[dict]:
    """Build the fp16/int8/int4 table from measured result payloads (if present)."""
    rows = []
    for quant in ("fp16", "int8", "int4"):
        payload = runs.get(quant)
        if payload is None:
            rows.append({"quant": quant, "task1_em": None,
                         "task2_hallucination": None, "task2_dose_violations": None})
            continue
        t1 = payload.get("sets", {}).get("medal_test", {})
        t2 = payload.get("per_lang", {}).get("en", {})
        rows.append({
            "quant": quant,
            "task1_em": t1.get("em"),
            "task2_hallucination": t2.get("hallucination"),
            "task2_dose_violations": t2.get("dose_violations"),
        })
    return rows


def render_markdown(payload: dict) -> str:
    ident = payload.get("machine", {})
    lines = [
        "# Efficiency report (measured)",
        "",
        "| machine | value |",
        "|---|---|",
        f"| GPU | {ident.get('gpu')} |",
        f"| CPU | {ident.get('cpu')} |",
        f"| RAM | {ident.get('ram_gb')} GB |",
        f"| OS | {ident.get('os')} |",
        "",
        "| metric | value | note |",
        "|---|---|---|",
        f"| inference peak VRAM (4-bit, batch 1) | "
        f"{payload.get('inference_peak_vram_gb')} GB | measured after a 100-token generation |",
        f"| GPU tokens/sec (4-bit, greedy) | {payload.get('gpu_tokens_per_sec')} | measured |",
        f"| CPU tokens/sec | {payload.get('cpu_tokens_per_sec')} | "
        f"{'measured' if payload.get('cpu_tokens_per_sec') else 'not measured (opt-in)'} |",
        f"| adapter disk size | {payload.get('adapter_size_mb')} MB | `du`-equivalent |",
        f"| merged model disk size | {payload.get('merged_size_mb')} MB | if merged |",
        "",
        "## Quantisation cost",
        "",
        "| quant | Task-1 EM (medal_test) | Task-2 hallucination | Task-2 dose violations |",
        "|---|---|---|---|",
    ]
    for row in payload.get("quantisation", []):
        lines.append(f"| {row['quant']} | {row['task1_em']} | "
                     f"{row['task2_hallucination']} | {row['task2_dose_violations']} |")
    lines.append("")
    lines.append("> Not-measured cells are null on purpose; the report must not invent numbers.")
    lines.append("")
    return "\n".join(lines)


def _measure_gpu(cfg: dict) -> dict:
    import torch
    from peft import PeftModel

    tok = load_tokenizer(cfg["base_model"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = load_model(cfg["base_model"], load_in_4bit=True, compute="fp16")
    model = PeftModel.from_pretrained(model, cfg.get("output", "adapters/slm-health"))
    model.eval()

    items = read_jsonl("data/eval/indian_100.jsonl")[:1]
    context, abbr = "", "OD"
    if items:
        content = items[0]["messages"][1]["content"]
        context = content.split("Sentence: ", 1)[1].split("\nAbbreviation:", 1)[0]
        abbr = items[0]["abbr"]
    prompt = tok.apply_chat_template(task1_messages(context, abbr),
                                     tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors="pt").to(model.device)
    generation = int(cfg.get("efficiency", {}).get("tokens", 100))
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    start = time.monotonic()
    with torch.inference_mode():
        out = model.generate(**enc, max_new_tokens=generation, do_sample=False,
                             pad_token_id=tok.pad_token_id)
    seconds = time.monotonic() - start
    new_tokens = int(out.shape[1] - enc["input_ids"].shape[1])
    peak = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
    return {
        "inference_peak_vram_gb": round(peak, 2),
        "gpu_tokens_per_sec": round(new_tokens / seconds, 2) if seconds else None,
        "generated_tokens": new_tokens,
        "generation_seconds": round(seconds, 3),
    }


def run(cfg: dict, no_hf: bool = False) -> dict:
    payload = {
        "machine": machine_identity(),
        "adapter_size_mb": dir_size_mb(cfg.get("output", "adapters/slm-health")),
        "merged_size_mb": dir_size_mb("merged_model"),
        "cpu_tokens_per_sec": None,
    }
    payload.update(_measure_gpu(cfg))

    if cfg.get("efficiency", {}).get("cpu_bench", False):
        print("[efficiency] CPU benchmark requested — loading fp16 on CPU")
        payload.update(_measure_cpu(cfg))

    runs = {}
    for quant in ("fp16", "int8", "int4"):
        path = Path(f"results/task1_results_{quant}.json")
        path2 = Path(f"results/task2_results_{quant}.json")
        if path.exists() and path2.exists():
            merged = {**json.loads(path.read_text()), **json.loads(path2.read_text())}
            runs[quant] = merged
    payload["quantisation"] = quantisation_delta(runs)

    write_json("results/efficiency.json", payload)
    Path("results/efficiency.md").write_text(render_markdown(payload), encoding="utf-8")
    print(f"[efficiency] {json.dumps(payload, default=str)[:500]}")
    return payload


def _measure_cpu(cfg: dict) -> dict:  # pragma: no cover - GPU box only
    import torch

    tok = load_tokenizer(cfg["base_model"])
    model = load_model(cfg["base_model"], load_in_4bit=False, compute="fp16",
                       device_map="cpu")
    model.eval()
    prompt = tok.apply_chat_template(task1_messages("Take 1 tablet.", "OD"),
                                     tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors="pt")
    start = time.monotonic()
    with torch.inference_mode():
        out = model.generate(**enc, max_new_tokens=100, do_sample=False,
                             pad_token_id=tok.pad_token_id)
    seconds = time.monotonic() - start
    n = int(out.shape[1] - enc["input_ids"].shape[1])
    return {"cpu_tokens_per_sec": round(n / seconds, 2) if seconds else None}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Efficiency measurements (GPU)")
    parser.add_argument("--config", default="configs/train_qlora.yaml")
    parser.add_argument("--no-hf", action="store_true")
    args = parser.parse_args(argv)
    run(load_yaml(args.config), no_hf=args.no_hf)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
