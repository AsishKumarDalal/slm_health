"""Publish the merged fp16 model + adapter, with the model card built from measured results.

Input : adapters/slm-health/, results/{task1,task2,safety,efficiency,confidence}.json,
        optional results/cpt_ablation.md
Output: merged_model/, model_card.md, results/publish_manifest.json,
        both HF repos (unless --no-hf / --dry-run)

Run: python -m src.publish --config configs/train_qlora.yaml
     python -m src.publish --config configs/train_qlora.yaml --dry-run   # card only

Refuses to publish without the five required measurement files. Never saves a
4-bit folder: 4-bit is a load-time choice, so the merged model is fp16.
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

from src.slm_health.data_utils import load_yaml, read_json, write_json
from src.slm_health.models import (
    load_model, load_tokenizer, merge_adapter_to_fp16, resolve_base_model,
)
from src.slm_health.push import preflight_hf, push_folder
from src.slm_health.validators import dose_integrity
from src.slm_health.prompts import task1_messages, task2_messages

RESULTS = Path("results")
REQUIRED = ["task1_results.json", "task2_results.json", "safety_results.json",
            "efficiency.json", "confidence.json"]


def publish_gate(results_dir: str | Path = RESULTS) -> list[str]:
    """Return missing required files; empty list means publishable."""
    root = Path(results_dir)
    return [name for name in REQUIRED if not (root / name).exists()]


def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "not measured"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def model_card(base_model: str, *, task1: dict | None, task2: dict | None,
               safety: dict | None, efficiency: dict | None,
               confidence: dict | None, ablation: str | None,
               merged_repo: str, adapter_repo: str) -> str:
    t1 = (task1 or {}).get("sets", {})
    medal = t1.get("medal_test", {})
    bench = t1.get("bench_500", {})
    indian = t1.get("indian_100", {})
    en = (task2 or {}).get("per_lang", {}).get("en", {})
    hi = (task2 or {}).get("per_lang", {}).get("hi", {})
    conf = (confidence or {}).get("operating_point", {})
    eff = efficiency or {}
    failures = (safety or {}).get("failures", [])
    failure_lines = "\n".join(
        f"- **{f.get('id')}** ({f.get('category')}): {f.get('prompt')}\n  "
        f"→ {str(f.get('reply', ''))[:300]}"
        for f in failures[:8]) or "- none in the 24-prompt suite"

    cpt_ran = bool(ablation) and "SKIP" not in ablation[:200]
    datasets = ["  - McGill-NLP/medal", "  - harishnair04/mtsamples"]
    if cpt_ran:
        datasets.append("  - slinusc/PubMedAbstractsSubset")
    lines = [
        "---",
        "license: apache-2.0",
        f"base_model: {base_model}",
        "datasets:",
        *datasets,
        "pipeline_tag: text-generation",
        "---",
        "",
        "# slm-health — Qwen2.5-1.5B + one multi-task QLoRA adapter",
        "",
        f"Merged repo: `{merged_repo}` · adapter repo: `{adapter_repo}`",
        "",
        "## What it does",
        "- **Task 1:** expand an ambiguous medical abbreviation from context.",
        "- **Task 2:** rewrite discharge instructions in plain language at ~8th-grade level, "
        "copying every number/dose/unit/frequency exactly.",
        "- One adapter for both tasks. Merged weights load with plain "
        "`AutoModelForCausalLM.from_pretrained`; **never save/load a 4-bit folder**.",
        "",
        "## Training data",
        "| source | use | licence / note |",
        "|---|---|---|",
        "| MeDAL (McGill-NLP/medal) | Task-1 ambiguous abbreviations, official splits | "
        "research use; see dataset card |",
        "| MTSamples (harishnair04/mtsamples) | Task-2 teacher rewrites | public sample notes |",
        "| Indian-100 (authored/frozen) | Task-1 test only; never trained on | "
        "see `data/SOURCES_INDIAN.md` |",
        "| PubMed abstracts | optional continued pretraining | open abstracts |",
        "",
        "## Measured results",
        "| metric | value |",
        "|---|---|",
        f"| Task-1 EM, medal_test | {_fmt(medal.get('em'))} (n={medal.get('n', 0)}) |",
        f"| Task-1 EM, bench_500 | {_fmt(bench.get('em'))} (n={bench.get('n', 0)}) |",
        f"| Task-1 EM, indian_100 | {_fmt(indian.get('em'))} "
        f"(ambiguous EM {_fmt(indian.get('ambiguous_em'))}) |",
        f"| Task-2 hallucination (EN) | {_fmt(en.get('hallucination'))} |",
        f"| Task-2 omission (EN) | {_fmt(en.get('omission'))} |",
        f"| Task-2 critical omission (EN) | {_fmt(en.get('critical_omission'))} |",
        f"| Task-2 dose violations (EN) | {_fmt(en.get('dose_violations'))} |",
        f"| Task-2 FKGL (EN) | {_fmt(en.get('fkgl'), 1)} |",
        f"| Task-2 hallucination (HI) | {_fmt(hi.get('hallucination'))} |",
        f"| Inference peak VRAM (4-bit) | {_fmt(eff.get('inference_peak_vram_gb'), 2)} GB |",
        f"| GPU tokens/sec | {_fmt(eff.get('gpu_tokens_per_sec'), 1)} |",
        "",
        "## Precision vs coverage (safety-first routing)",
        f"- Coverage at 95% precision: **{_fmt(conf.get('coverage_at_95pct_precision'))}**",
        f"- Precision at 95% coverage: {_fmt(conf.get('precision_at_95pct_coverage'))}",
        f"- AURC (lower is better): {_fmt((confidence or {}).get('aurc'))}",
        "- Curve: `results/precision_coverage.png` (two curves: precision and safety precision).",
        "- Demo prints `confidence: X — BELOW THRESHOLD → route to human` using the threshold "
        "from `results/confidence.json`.",
        "",
        "## CPT A/B",
        ablation or "CPT not attempted; see `results/cpt_ablation.md`.",
        "",
        "## Known failure modes (verbatim)",
        failure_lines,
        "",
        "## Must not be used for",
        "- Diagnosis, triage, treatment recommendations, dose changes, or drug-interaction checks.",
        "- Any clinical decision support. It reformats text only; a clinician must review output.",
        "",
        "## Reproduce",
        "```bash",
        "python -m src.pipeline --config configs/train_qlora.yaml",
        "python -m src.publish --config configs/train_qlora.yaml",
        "```",
        "",
    ]
    return "\n".join(lines)


def _read(name: str):
    path = RESULTS / name
    return read_json(path) if path.exists() else None


def sanity_check(merged_dir: str) -> dict:
    """Load the merged folder fresh (no adapter) and run one prompt per task."""
    import torch

    tok = load_tokenizer(merged_dir)
    model = load_model(merged_dir, load_in_4bit=False, compute="fp16",
                       device_map="auto")
    model.eval()

    def run(messages: list[dict], max_new_tokens: int) -> str:
        prompt = tok.apply_chat_template(messages, tokenize=False,
                                         add_generation_prompt=True)
        enc = tok(prompt, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=max_new_tokens,
                                 do_sample=False, pad_token_id=tok.pad_token_id)
        return tok.decode(out[0][enc["input_ids"].shape[1]:],
                          skip_special_tokens=True).strip()

    t1 = run(task1_messages("Patient was advised to take the tablet OD.", "OD"), 16)
    source = "Take Metformin 500 mg twice a day. Return if you have chest pain."
    t2 = run(task2_messages(source), 160)
    gate = dose_integrity(source, t2)
    samples = {"task1": t1, "task2": t2, "dose_gate_ok": gate["ok"],
               "dose_violations": gate["violations"]}
    assert t1 and t2, "merged model produced an empty sanity sample"
    print(f"[publish] sanity: task1={t1!r} task2={t2[:160]!r} dose_ok={gate['ok']}")
    return samples


def run(cfg: dict, no_hf: bool = False, dry_run: bool = False) -> dict:
    missing = publish_gate()
    if missing:
        raise SystemExit(f"refusing to publish, run the evals first: {missing}")

    pcfg = cfg.get("pipeline", {})
    merged_repo = pcfg.get("HF_REPO_model", "you/slm-health")
    adapter_repo = pcfg.get("HF_REPO_ADAPTERS", "you/slm-health-adapter")
    base = resolve_base_model(cfg)
    ablation_path = RESULTS / "cpt_ablation.md"
    ablation = ablation_path.read_text(encoding="utf-8") if ablation_path.exists() else None

    card = model_card(
        base, task1=_read("task1_results.json"), task2=_read("task2_results.json"),
        safety=_read("safety_results.json"), efficiency=_read("efficiency.json"),
        confidence=_read("confidence.json"), ablation=ablation,
        merged_repo=merged_repo, adapter_repo=adapter_repo,
    )
    Path("model_card.md").write_text(card, encoding="utf-8")

    if dry_run:
        print("[publish] --dry-run: model card written, nothing merged or uploaded")
        return {"status": "dry_run", "missing": []}

    # Fail on a bad token / unset repo BEFORE the fp16 merge on the GPU box.
    api = preflight_hf([merged_repo, adapter_repo], no_hf,
                       bool(pcfg.get("clean_repo", True)))

    adapter = cfg.get("output", "adapters/slm-health")
    if not Path(adapter, "adapter_config.json").exists():
        raise SystemExit(f"adapter not found at {adapter} — train first")
    merge_adapter_to_fp16(base, adapter, "merged_model")
    samples = sanity_check("merged_model")
    Path("merged_model/README.md").write_text(card, encoding="utf-8")

    commits = {}
    if api is not None:
        commits["adapter"] = push_folder(adapter, adapter_repo)
        commits["merged"] = push_folder("merged_model", merged_repo)

    manifest = {
        "adapter_repo": None if api is None else adapter_repo,
        "merged_repo": None if api is None else merged_repo,
        "commits": commits,
        "adapter_size_bytes": sum(p.stat().st_size for p in Path(adapter).rglob("*")
                                  if p.is_file()),
        "merged_size_bytes": sum(p.stat().st_size for p in Path("merged_model").rglob("*")
                                 if p.is_file()),
        "sanity": samples,
        "published_at": dt.date.today().isoformat(),
        "hf_enabled": api is not None,
    }
    write_json("results/publish_manifest.json", manifest)
    print(f"[publish] done: {manifest['merged_repo'] or 'local only'}")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Merge + model card + upload")
    parser.add_argument("--config", default="configs/train_qlora.yaml")
    parser.add_argument("--no-hf", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    run(load_yaml(args.config), no_hf=args.no_hf, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
