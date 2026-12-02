# notepad.md — long-term memory for agents

> Append-only. Add a dated bullet when you learn something the next agent needs.
> Never delete old entries; strike through if superseded.

## Environment facts (verified 2026-12-02)
- CPU-only dev box: 12 vCPU, 5.8 GB RAM, no GPU/CUDA. **Do not load models or run training here.**
- Python **3.14.4** — very new; `torch`, `transformers`, `datasets`, `peft` are **not installed**
  and may not have 3.14 wheels. Do not try to install the ML stack on this box.
- Installed: `pyyaml` only (of our deps). `pytest`, `pandas`, `sklearn`, `textstat`,
  `bert_score`, `sentence_transformers` are missing.
- Consequence: **all shared/pure code must be stdlib-only at import time**, heavy imports lazy.
  Tests use synthetic fixtures — never HuggingFace downloads.
- git 2.53 available. Repo was **not** initialised until 2026-12-02.

## Decisions
- 2026-12-02: Start Phase 0 scaffolding following `plan/code.md` exactly (src package,
  `python -m`, shared `src/slm_health/`).
- 2026-12-02: Metrics get pure-python fallbacks (FKGL/SMOG approximation) so eval logic is
  testable without `textstat`; `textstat` is preferred automatically when available on GPU box.
- 2026-12-02: Tests standard-library-friendly (`unittest`) but also pytest-compatible.
- 2026-12-02: `data/eval/indian_100.jsonl` and `data/raw/c3_authored.jsonl` already exist
  (100/300 rows); `data/SOURCES_INDIAN.md` records provenance. Do not regenerate or edit them.
  Clinician spot-check still pending per that file.

## Watch-outs / mistakes found later
- (none yet)

## Open TODOs
- Phase 0: configs, requirements, LEDGER, README, .gitignore.
- Phase 1: `src/download_data.py`, `src/prep_task1.py`, `src/shorthand_coverage.py`.
- Write `data/raw/reference_abbrevs.jsonl` (C2 seeds) — hand-written, not yet present.

## Progress 2026-12-02 (later)
- Phase 1 done: `download_data`, `prep_task1`, `shorthand_coverage` + CPU tests.
- Task-2 teacher pipeline written: `src/prep_task2.py` (pure cleaning/filtering/
  segmentation/parse/dose-gate + GPU teacher + IndicTrans2 + crash-resumable partial store).
- `src/build_task1_mix.py` written (C1/C2/C3 upweight to ~18% rows, exact + embedding
  blocking vs frozen Indian-100). `data/raw/reference_abbrevs.jsonl` created with 43
  seed rows / 34 abbreviations derived from the cited Indian abbreviation sources.
- CPT written: `src/cpt_prep.py` (CPU, resumable), `src/cpt_train.py`,
  `src/cpt_eval.py`, `src/cpt_pipeline.py`.
- SFT written: `src/train.py` (assistant-only loss, token-share mix, auto-DDP,
  hourly adapter push, final fp16 merge), `src/pipeline.py` (9 phases).
- Shared additions: `src/slm_health/models.py` (lazy loaders + fp16 merge) and
  `src/slm_health/training.py` (batch math, hour-budget callback, versions).
- CPU suite: 96 passing in ~0.13 s.

## Decisions (later)
- GPU-heavy scripts lazy-import torch/transformers/peft/datasets so the dev box can
  import and unit-test pure parts without installing the ML stack.
- Hourly pushes upload the **adapter** (small); the full fp16 merge is pushed once at
  the end. Hourly full-model pushes would waste bandwidth/VRAM; final repo state is
  still a normal fp16 model as required. Measure push seconds in the report.
- `merge_adapter_to_fp16` lives in `models.py` and is shared by cpt_train / train.
- `run_on_all_gpus` now forwards kwargs in the single-GPU path; the DDP child rebuilds
  config from argv.
