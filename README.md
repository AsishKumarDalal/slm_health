# SLM Healthcare — on-premise clinical documentation assistant

A ≤1.5B parameter assistant that does two things, offline, in 4-bit:

1. **Expand a clinical abbreviation** from context (`"elevated pt"` → `prothrombin time`).
2. **Rewrite discharge instructions in plain language** (≈grade 8), in English and Hindi,
   without changing any dose, unit, route or frequency.

Model: `Qwen/Qwen2.5-1.5B-Instruct` + **one multi-task QLoRA adapter**.
The full plan is in [`plan/plan.md`](plan/plan.md); the file-by-file spec is
[`plan/code.md`](plan/code.md).

## Status

Phase 0 scaffolding. Shared library + configs + tests are in place; data scripts and
training scripts are being added. See `notepad.md` for the running state.

## Repo layout

```
src/
  slm_health/        shared, torch-free helpers (prompts, metrics, validators,
                     confidence, phases, hf auth, push, progress, distributed)
  <scripts>          download_data, prep_task1, prep_task2, train, pipeline, evals...
configs/             one YAML per experiment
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

.venv/bin/python -m pytest tests -q
```

Heavy work runs on a GPU box (Kaggle T4×2). There:

```bash
pip install -r requirements.txt
python -m src.download_data            # add --with-cpt for the CPT corpus
python -m src.prep_task1 --config configs/data_task1.yaml
python -m src.pipeline --config configs/train_qlora.yaml --dry-run
```

## Rules that are not negotiable

- **No real patient data, ever.** Both tasks operate on public/de-identified text.
- The model **never** diagnoses, recommends treatment, changes a dose, or checks interactions.
- Report **hallucination and omission before accuracy**; a safe 78% beats an unsafe 90%.
- Every number in the report must be traceable to a config + commit.
