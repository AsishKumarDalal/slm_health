# AGENT.md — working agreement

## The machine
CPU-only dev box: 12 vCPU, ~6 GB RAM, system Python 3.14, project `.venv` Python 3.12,
**no CUDA, no torch, no textstat**.
Code is written, reviewed and unit-tested here. Models are **never** loaded here.
Heavy work (downloads, teacher calls, QLoRA/CPT, model evals) runs on Kaggle/Colab.

## Read first
- `plan/plan.md` — what/why (Qwen2.5-1.5B + one multi-task QLoRA adapter).
- `plan/code.md` — file order, exact I/O formats, prompts, helpers. Follow it.
- `notepad.md` — long-term memory (env quirks, decisions, late-found mistakes). **Append, never rewrite.**

## Rules
1. Layout is `src/` package, run with `python -m src.x`; shared code in `src/slm_health/`.
   Never copy-paste shared logic into scripts.
2. Pure logic — `data_utils`, `metrics`, `validators`, `prompts`, `confidence`, `phases` —
   must stay **torch-free** and importable on this box. Import torch/transformers only
   inside functions that need them, so tests can import everything.
3. Every script: top docstring (what, in → out, run command); `assert` on empty/silent
   inputs; print `wrote <path> (<n> rows>)`; write `<file>.tmp` then `os.replace`.
4. Optional heavy deps are lazy (torch, textstat, bert_score, sentence_transformers,
   indic NLP). Missing dep → clear error naming the GPU box, or a documented fallback.
   Never let a missing dep crash import.
5. Tests in `tests/`: synthetic tiny fixtures, **no network, no model downloads**,
   whole suite under ~60 s. Run `.venv/bin/python -m pytest tests -q` (pytest is
   installed in `.venv`; the `unittest` fallback only sees `TestCase` classes).
6. Data files are not committed; never hardcode/commit tokens. No login-walled data.
7. Definition of done: code + tests + tests green on CPU + `notepad.md` updated with
   anything the next agent must know.
8. Use subagents for **independent** parallel work; assign one owner per file/area.
   Review their diffs and run the tests yourself before saying "done".
9. Commit early, small and often; commit messages say what and why.
