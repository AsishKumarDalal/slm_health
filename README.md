# SLM Healthcare — on-premise clinical documentation assistant

A ≤1.5B parameter assistant that does two things, offline, in 4-bit:

1. **Expand a clinical abbreviation** from context (`"elevated pt"` → `prothrombin time`).
2. **Rewrite discharge instructions in plain language** (≈grade 8), in English and Hindi,
   without changing any dose, unit, route or frequency.

Model: `Qwen/Qwen2.5-1.5B-Instruct` + **one multi-task QLoRA adapter**.
The full plan is in [`plan/plan.md`](plan/plan.md); the file-by-file spec is
[`plan/code.md`](plan/code.md).

## Status

All source files from `plan/code.md` are implemented. The CPU-only dev box runs
**129 unit tests** (synthetic fixtures, no network, no model loads); GPU scripts are
written with lazy heavy imports and have not been executed here. Execution order and
the only remaining work (data downloads, teacher/CPT/SFT runs, human audit) are tracked
in `notepad.md` and `LEDGER.md`.

## Repo layout

```
src/
  slm_health/        shared, torch-free helpers (prompts, metrics, validators,
                     confidence, phases, hf auth, push, progress, distributed,
                     models, training)
  <scripts>          download_data, prep_task1, prep_task2, build_task1_mix,
                     cpt_prep/cpt_train/cpt_eval/cpt_pipeline, train, pipeline,
                     eval_task1, eval_task2, safety_test, efficiency_report,
                     contamination_check, confidence, cpt_ablation, publish
demo.py              offline demo (repo root, as the brief names it)
configs/             one YAML per experiment (SFT, CPT, ablation A/B, data)
data/                raw (git-ignored) + frozen eval set (committed)
tests/               CPU-only unit tests, synthetic fixtures, no network
AGENT.md             working agreement for agents
notepad.md           long-term memory (append-only)
LEDGER.md            data provenance
```

## Quickstart (CPU-only dev box)

```bash
# python3.12 venv created with uv (system python is 3.14; the ML stack won't fit)
uv venv .venv --python python3
uv pip install --python .venv/bin/python pytest pyyaml

.venv/bin/python -m pytest tests -q          # 149 passed, 1 skipped, <1 s
```

Heavy work runs on a GPU box (Kaggle T4×2). Order matters:

```bash
pip install -r requirements.txt
python -m src.smoke_test                              # GPU + bitsandbytes + Qwen load
python -m src.download_data                           # add --with-cpt for CPT corpus
python -m src.pipeline --config configs/train_qlora.yaml --no-hf --dry-run  # plan only

# SFT data -> mix -> model -> evals (resumable)
# auto-downloads MeDAL/MTSamples when their raw files are missing
python -m src.pipeline --config configs/train_qlora.yaml

# ... or run detached so switching tabs / disconnecting doesn't kill it.
# Runs in a new session, logs to runs/pipeline.log; `tail -f runs/pipeline.log`.
# Resumable phases + .partial checkpoints mean a stopped run restarts where it left off.
python -m src.pipeline --config configs/train_qlora.yaml --background

# optional CPT A/B (first run with the base, then with models/slm_med)
# auto-downloads PubMed (~3.5 GB) when data/raw/pubmed/ has no shard_*.jsonl
python -m src.cpt_pipeline --config configs/cpt.yaml
# detached version: python -m src.cpt_pipeline --config configs/cpt.yaml --background
python -m src.cpt_ablation

# publish only after every measurement exists (publish gate enforces it)
python -m src.publish --config configs/train_qlora.yaml
```

Kaggle sometimes ships a `torchvision` build that is ABI-incompatible with its
`torch` (`operator torchvision::nms does not exist`). The text-only pipeline
detects that automatically and hides torchvision from Transformers; a working
torchvision install is left untouched.

Offline demo (no network calls by default):

```bash
python -m demo --task1 "elevated pt was noted" --abbr PT
python -m demo --task2 "Take Metformin 500 mg PO BID. Return if chest pain."
```

## Rules that are not negotiable

- **No real patient data, ever.** Both tasks operate on public/de-identified text.
- The model **never** diagnoses, recommends treatment, changes a dose, or checks interactions.
- Report **hallucination and omission before accuracy**; a safe 78% beats an unsafe 90%.
- Every number in the report must be traceable to a config + commit.
