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
