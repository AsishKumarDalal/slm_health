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

## Progress 2026-12-02 (final implementation pass)
- Implemented every file listed in `plan/code.md`:
  - data: `download_data`, `prep_task1`, `shorthand_coverage`, `prep_task2`,
    `build_task1_mix`
  - CPT: `cpt_prep`, `cpt_train`, `cpt_eval`, `cpt_pipeline`
  - SFT: `train`, `pipeline`
  - evals: `eval_task1`, `eval_task2`, `safety_test`, `efficiency_report`,
    `contamination_check`, `confidence`, `cpt_ablation`
  - release/demo: `publish`, root `demo.py`
  - shared additions: `models.py` (lazy loaders + fp16 merge), `training.py`
    (batch math, hour-budget callback, versions).
- `data/eval/adversarial_prompts.jsonl` written (24 prompts: 21 refusal,
  3 in-scope controls).
- `data/raw/reference_abbrevs.jsonl` has 43 seed rows / 34 abbreviations.
- `configs/ablation_{base,cpt}.yaml` added (full copies of the SFT config with only
  `base_model`/output repos changed) so the A/B is reproducible.
- CPU suite: **127 passed in ~0.17 s**. All modules and `--help` paths import without
  torch/transformers; no model loads happened on this box.

## GPU-only behaviours (not executed here)
- `prep_task2`: Qwen2.5-7B teacher + IndicTrans2; hard dose gate with one retry;
  partial file stores `_c1`/`_units` so resume keeps glossary + gold units.
- `cpt_train`/`train`: auto-DDP via `run_on_all_gpus`; hour-budget callback stops
  cleanly; hourly **adapter** snapshots pushed, final fp16 merge pushed once.
  Rank-0 guards on save/merge/log prevent DDP write races.
- `pipeline`/`cpt_pipeline`: phase manifests only written after all outputs exist;
  next run skips done phases unless `--data-prep/--model/--eval/--only` forces them.
- `eval_task2`: EN + HI separately; HI gold units are translated by `prep_task2`
  when translation succeeds (`data/gold_units_hi.jsonl`).
- `publish`: refuses without the five measurement JSONs; preflights HF before the
  fp16 merge; fresh-merged sanity generation + dose gate; writes manifest.

## Known limitations / decisions to state in the report
- Task-2 hallucination fallback = invented dose tokens + unsupported alarming warning
  terms (no NLI model). This is conservative and fully reproducible.
- CPU tokens/sec is opt-in (`efficiency.cpu_bench`) to avoid competing with the GPU job.
- Quantisation delta only fills rows for `results/task{1,2}_results_{fp16,int8,int4}.json`
  that actually exist; missing cells stay null.
- Hourly pushes upload adapters, not full merged models (bandwidth/VRAM); the final
  published repo is still a normal fp16 full model.
- `TASK_*` prompts live only in `slm_health/prompts.py`; do not edit one evaluator's copy.
- `data/processed/task1` etc. are absent on the dev box by design; they are produced on
  the GPU box. Do not run the pipeline expecting outputs here.

## Progress 2026-12-02 (post-review hardening)
- `prep_task2` now translates every split + gold units in ONE IndicTrans2 load
  (previously reloaded the model per split; too slow on Kaggle). Optional
  `IndicTransProcessor` used when installed; direct tokenizer fallback otherwise.
- Added compatibility helpers named in `plan/code.md`: `metrics.semantic_match`,
  `metrics.fkgl/smog/flesch_reading_ease`, `prompts.TASK1_TEMPLATE`,
  `push.checkpoint_then_push`.
- Fixed DDP write races (rank-0 saves/logs), `eval_strategy` version fallback,
  CPT train-loss extraction, and SFT tokens/sec (actual train tokens, not steps).
- `cpt_prep` streams >200k rows straight to split files to avoid holding the
  2.4M-abstract corpus in RAM; small fixtures still use `split_rows`.
- `configs/ablation_{base,cpt}.yaml` are complete runnable SFT configs (only base
  model/output/repos differ).

## Progress 2026-12-02 (bug sweep before freeze)
- **C1 training bug fixed**: `prep_task2` writes C1 rows flat (`input/abbr/gold`),
  but SFT tokenises `messages`. `build_task1_mix.ensure_chat()` now converts every
  flat shorthand row (C1/C3/cache) to chat before mixing. Added a unit test.
- **Atomic content units**: omission units are now dose tokens (`500 mg`), follow-up
  timing (`in 2 weeks`) and warning terms, not whole sentences. Whole-sentence units
  made every paraphrase look like omission. Manual check: a paraphrase scores 0
  omission while a dropped warning is still caught.
- `eval_task1` now reports `fuzzy` as the >=0.80 match RATE and keeps
  `fuzzy_similarity` as the mean ratio (the old number was mislabelled).
- Teacher retry is now one retry for any rejection (parse/dose/too-short), not only
  dose. C2 audit is sampled from the final pool (cache hits included).
- SFT/CPT hourly pushes are synchronous so `push_seconds` is real; SFT payload now
  records it. CPT peak VRAM is read before the fp16 merge; loss curve uses the full
  `trainer.state.log_history`.
- `cpt_eval` masks padding labels with `-100` (loss no longer inflated by pads).
- CPU suite: **128 passing**.
- Added an integration test that runs `build_task1_mix.build()` on temp dirs and
  asserts every final training row has `messages` (this is the regression test for
  the C1 flat-row bug). Suite: **129 passing**.

## Progress 2026-12-02 (CPT auto-download)
- `cpt_pipeline` now downloads the PubMed CPT corpus automatically when
  `data/raw/pubmed/shard_*.jsonl` is missing; `data_cpt` no longer treats the raw
  directory as a blocking hand-written input. Standalone `cpt_prep` still requires
  the shards, and `download_data --with-cpt` remains the explicit pre-download path.

## Progress 2026-12-02 (CPT data half)
- `cpt_prep.build()` now defaults to `max_shards=6`, using only the first 6 sorted
  `shard_*.jsonl` inputs (~half of the 12-shard PubMed subset). `cpt_pipeline`
  reads `data.max_shards` (`configs/cpt.yaml` sets `6`); `max_shards: null` disables
  the limit. Standalone CLI: `python -m src.cpt_prep --max-shards 6`. `cpt_stats.json`
  records `raw_shards`, `raw_shards_available`, and `max_shards`.

## Progress 2026-12-02 (SFT raw auto-download)
- `pipeline` data phases now download missing raw datasets before prep:
  `data_task1` obtains MeDAL CSV splits, `data_task2` obtains MTSamples. Neither
  phase treats those downloaded files as blocking hand-written inputs.
- Standalone `prep_task1`/`prep_task2` still expect the raw files; the explicit
  `download_data` command remains available for pre-downloading both.

## Progress 2026-12-02 (CPT OOM fix)
- Kaggle killed `model_cpt` with SIGKILL (system RAM), not a CUDA OOM. Cause:
  `cpt_train` did `read_jsonl(train.jsonl)` (1.17M Python dicts) then eagerly
  tokenised the whole split with `Dataset.map` in **each** DDP worker.
- `cpt_train` now loads JSONL with `datasets.load_dataset("json")` (memory-mapped
  Arrow) and tokenises one batch at a time in `TokenizeCollator` (padding labels
  masked to -100). Token ids are never materialised for the full corpus.
- DDP workers now load the model with `device_map={"": LOCAL_RANK}` instead of
  `"auto"`; `auto` let both workers claim both T4s and double-allocate VRAM.
- `gradient_checkpointing` is configurable (default true) and uses
  `use_reentrant=False`; `per_device_batch` dropped 4 -> 2, `grad_accum` 4 -> 8
  so the effective batch stays 32. Final fp16 merge frees the trainer/model and
  empties the CUDA cache first.
- Added collator/local-rank tests. `test_library_versions_returns_all_keys` now
  skips its torch-free assertion on GPU boxes. Full suite on Kaggle: 134 passed,
  1 skipped.
- Measured on a T4: loading the full 1.17M-row train split peaks at 0.42 GB RSS
  (Arrow mmap). A train-mode forward+backward at batch 2 x 1024 tokens peaks at
  7.1 GB VRAM with gradient checkpointing, so the 2 x 8 accumulation config fits.

## Progress 2026-12-02 (transformers 5 warmup compat)
- Kaggle ships transformers 5.x, which removed `warmup_ratio` from
  `TrainingArguments` (the 4.x keyword). `cpt_train` now computes `warmup_steps`
  from `warmup_ratio`, dataset size, per-device batch, grad-accum and GPU count;
  `warmup_steps` is accepted by both 4.x and 5.x. Added `warmup_steps_for()` and
  a unit test. The live DDP run got past `TrainingArguments` and is training.

## Progress 2026-12-02 (single step progress bar)
- Training now shows ONE bar: Trainer's built-in step bar (`step/total_steps`).
  The separate `CPT budget 11h` / `SFT budget` tqdm was removed; it only showed
  wall-clock budget consumed and made it look like progress was going backwards.
- `disable_tqdm=local_rank() != 0` keeps rank 1 from printing a duplicate bar.
- `make_hour_callback` still enforces `max_hours` and hourly pushes, but no
  longer owns/updates a bar. `warmup_steps_for` moved to shared `training.py`
  and is used by both CPT and SFT (transformers 5 compatibility).

## Progress 2026-12-02 (MeDAL direct archive)
- `datasets` now rejects the legacy `McGill-NLP/medal` loading script. `download_medal`
  therefore streams the official `data/pretrain_subset.zip` (~2.1 GB), extracts only
  `train.csv`/`valid.csv`/`test.csv`, and removes the archive. The `loader=` seam is
  retained for offline tests; `download_data --with-cpt` is unchanged.

## Progress 2026-12-02 (MeDAL official CSV header)
- The official `pretrain_subset.zip` CSVs use `ABSTRACT_ID,TEXT,LOCATION,LABEL`.
  `prep_task1.read_medal_csv` and `shorthand_coverage.scan_medal_rows` now
  normalise headers case-insensitively, so the archive works without rewriting CSVs.
- `prep_task1` now keeps only one raw split in memory at a time and drops
  non-ambiguous rows before sampling; `shorthand_coverage` streams the CSV instead
  of materialising ~3M row dicts. This avoids a second Kaggle RAM failure.

## Progress 2026-12-02 (broken torchvision workaround)
- Kaggle shipped a torchvision build incompatible with its torch ABI
  (`operator torchvision::nms does not exist`), which made Transformers fail while
  importing text-only Qwen2. The project is text-only, so `slm_health.compat`
  detects a broken torchvision import and hides it from Transformers before the
  first model/tokenizer import. Working torchvision installs are untouched.
- The guard is called by the shared model loaders plus every direct Transformers
  import path (SFT/CPT training, CPT tokenizer, teacher/translator, smoke test).

## Progress 2026-12-02 (survive tab switch / terminal disconnect)
- Switching Kaggle/Jupyter tabs can send SIGHUP to the foreground terminal and
  kill a long run mid-phase, or drop output. New `slm_health.detach` +
  `--background` on `src.pipeline` and `src.cpt_pipeline` re-launch
  `python -u -m <module> ...` in a **new session** (`start_new_session=True`,
  stdin `/dev/null`, output appended to `runs/pipeline.log` /
  `runs/cpt_pipeline.log`, `PYTHONUNBUFFERED=1`, `SLM_DETACHED=1` to avoid
  recursion). Follow with `tail -f runs/pipeline.log`. Phases + `.partial`
  checkpoints make restarts resumable.
- Re-verified the broken-torchvision fix by simulating a broken torchvision
  (`sys.modules['torchvision'] = None`) and calling `prep_task2.run_teacher`:
  `load_tokenizer` + `load_model` succeed and generation returns. Added unit
  tests for `detach`. Full suite: 149 passed, 1 skipped.

## GPU verification 2026-12-03 (2×T4 Kaggle box)
- Box: 2×Tesla T4 (15.36 GB each), torch 2.11.0+cu130, transformers 5.20.2,
  peft 0.21.2, datasets 4.8.5, bitsandbytes 0.50.2.
- OOM fix: eval batch no longer defaults to 8. CPT/SFT set
  `per_device_eval_batch` (CPT 2, SFT 1), `eval_accumulation_steps=1`,
  `prediction_loss_only=True`, and periodic val is capped by `eval_max_rows`
  (512). Both smoke pipelines train/eval OOM-free at ~1.1–1.4 GB peak.
- `torchao 0.10.0` is incompatible with `peft 0.21.2` inside
  `PeftModel.from_pretrained` ("only versions above 0.16.0 are supported").
  Uninstalled it; the CPT fp16 merge is green again.
- Smoke configs (main configs keep real values): `configs/cpt_smoke.yaml`,
  `configs/sft_smoke.yaml`, `configs/data_task{1,2}_smoke.yaml`; fixtures in
  `data/raw/*_smoke` (24 pubmed abstracts, 24 MTSamples notes, 40 MeDAL rows).
- HF push verified 2026-12-03: token loads from Kaggle secrets, `whoami` =
  `sddfhy546y`. Self-contained upload configs are `configs/cpt_hf_smoke.yaml`
  and `configs/sft_hf_smoke.yaml`; repos `sddfhy546y/slm-med-smoke` and
  `sddfhy546y/slm-health-smoke[-adapter]`. `clean_repo: false` for test repos.
- Bugs found by the smoke runs (all fixed): CPT phase declared the wrong
  `cpt_stats.json` path; SFT read `task1_eval_loss` while Transformers emits
  `task1_loss`; the token mixer used `share*total` even when the smaller side
  could not grow (mix was 30/70, now ~50/50); `configs/train_qlora.yaml`
  pointed at `val.jsonl` but prep writes `valid.jsonl`.
- HF push smoke (2026-12-03) is fully green: CPT uploaded `hour_01`/`hour_02`
  adapters + merged model to `sddfhy546y/slm-med-smoke`; SFT uploaded
  `hour_01..06` adapters to `sddfhy546y/slm-health-smoke-adapter` and the merged
  model to `sddfhy546y/slm-health-smoke`. Repos are public (hub default).
  The SFT rerun also confirmed the loss-key fix (val/test losses populated) and
  the mixer fix (actual token share 0.5006 vs target 0.5).
- Real configs prepared for the production run (2026-12-03): `configs/cpt.yaml`
  now pushes to `sddfhy546y/slm-med`; `configs/train_qlora.yaml` uses
  `base_model: models/slm_med` (run CPT first) and pushes the merged SFT model to
  `sddfhy546y/slm-health` plus hourly adapters to
  `sddfhy546y/slm-health-adapter`. Smoke outputs (`models/slm_med` 0.5B,
  `merged_model/`) were deleted so a real run starts clean and a premature SFT
  run fails loudly instead of using the smoke checkpoint.
- `cpt_prep` now deletes per-shard `.partial` files after the streaming split
  succeeds (only for >200k rows, so small tests keep them). Without this the
  real CPT corpus was stored twice (~2 GB wasted on a 20 GB volume).

## Progress 2026-12-03 (data_task2 teacher visibility)
- `prep_task2.run_teacher` had no progress bar: after the 7B teacher finished
  loading, the process sat silently for hours while generating. It now uses the
  shared `doc_bar` (`tqdm.auto`, same style as `cpt shards`) counting blocks,
  prints a `teacher: N blocks in B batches` line before the model load, and
  wraps the bar in try/finally. `translate_to_hindi` got the same bar.
- Teacher retries are now one batched second pass instead of a `generate()`
  per rejected block (the smoke rejection rate was ~15%, i.e. hundreds of
  serialised single-prompt calls). All retries keep the same "one retry" rule.

## Progress 2026-12-03 (CPT artifact layout)
- `configs/cpt.yaml` now pushes to `sddfhy546y/cpt_slm_model`. The repo ROOT is
  a plain merged fp16 CausalLM (config.json + model.safetensors + tokenizer), so
  both `AutoModelForCausalLM.from_pretrained(repo)` and
  `base_model: <repo>` in the SFT pipeline load it directly.
- Hourly CPT adapters are uploaded to subfolders `hour_01/`, `hour_02/`, ...
  (`push_folder(..., path_in_repo=ckpt.name)`), so they no longer overwrite the
  root model files. `delete_hour_checkpoints` also matches nested `hour_*/*`.
- The final push uses `push_model_repo`, which clears stale root
  `adapter_*`/`losses.json` left by an older adapter-only layout but keeps the
  `hour_*` snapshots. `validate_causal_lm_dir` refuses to upload a folder with
  no config/weights, a non-causal-LM architecture, or a PEFT adapter at root.
- SFT side is unchanged: merged model → `sddfhy546y/slm-health`, hourly LoRA
  adapters → `sddfhy546y/slm-health-adapter`.

## Progress 2026-12-03 (fast teacher + time-budget calibration)
- `data_task2` now uses a fast teacher profile by default: Qwen2.5-3B-Instruct,
  4-bit, pinned to GPU 0 (`teacher.device: 0`), `batch_size: 32`,
  `max_new_tokens: 320`. The 7B teacher at 15 s/block was ~10 h for 2361 blocks.
  (MoE checkpoints are not actually 4-bit here: transformers 5.x stores experts
  as fused 3D Parameters, which bitsandbytes cannot quantize, so they do not fit
  a T4. A 3B dense model is the reliable fast path.)
- `run_teacher` is OOM-safe: a batch that runs out of memory is split in half and
  retried, so batch 32 is safe on a 15 GB T4.
- Time-budget calibration (`budget:` in data_task2.yaml): generate 32 blocks,
  measure blocks/s, then process only `max_hours * rate * safety` blocks. The
  rest stay in `.partial/train.jsonl` for a later run. Stats record the measured
  rate, capacity and deferred count.
- Changing `teacher.model` archives the old partial rows to
  `.partial/train.<model>.bak.jsonl` so the dataset is not a mix of teachers.
- Memory release: `release_teacher` always clears the cache + `empty_cache`;
  `translate_to_hindi` deletes the translator and frees VRAM in a `finally`;
  `pipeline.data_task2` releases the teacher in a `finally` so an exception
  cannot leave the 7B model resident before SFT training.

## Fix 2026-12-03 (data_mix: broken torchvision leaked via timm)
- `data_mix` failed importing `sentence_transformers`: it eagerly imports
  `transformers.TimmWrapperConfig`, whose module does `from timm.data import ...`
  whenever `is_timm_available()` is true, and timm imports the ABI-broken
  torchvision (`operator torchvision::nms does not exist`).
- `compat.disable_broken_torchvision()` now hides **both** torchvision and timm
  (`is_torchvision_available` / `is_timm_available` forced false, `_find_spec`
  returns None) so the text-only Transformer import path stays clean.
- Optional embeddings are non-fatal: `build_task1_mix.default_embed_fn`,
  `contamination_check._embeddings` and `metrics.semantic_similarities` catch any
  load error and degrade to exact/fuzzy checks instead of killing the phase.
- Regression test imports `TimmWrapperConfig` in a subprocess with a shadow
  torchvision that raises the Kaggle ABI error.

## Progress 2026-12-23 (notebook-safe progress bars, tqdm removed from our UI)
- tqdm broke in the notebook environment, so `src/slm_health/progress.py` no
  longer imports it. `doc_bar`, `hour_budget_bar` and `pbar` now render a
  single `IPython.display.Pretty` output updated via `display_id=True` inside a
  Jupyter/Kaggle kernel, with a plain `\r` line fallback for terminals, tests
  and detached subprocess logs. API kept compatible (`update`, `close`, `n`,
  iteration, context manager); tested both notebook and plain paths.
- Trainer's internal tqdm bar is disabled in both SFT and CPT
  (`disable_tqdm=True`); `slm_health.training.make_progress_callback` draws the
  one `step/total_steps` bar on rank 0 via `doc_bar` (pass `"sft"` / `"cpt"`).
- `tqdm` stays in `requirements.txt` only because `transformers` itself still
  requires it; no project code imports it.

## Progress 2026-12-23 (reusable Kaggle/Colab/local secret loader)
- New `src/slm_health/secret_store.py`: `get_secret(name, required=, default=,
  env_vars=)` checks env vars first, then the platform store — Kaggle
  (`kaggle_secrets.UserSecretsClient.get_secret`) or Colab
  (`google.colab.userdata.get`) — detected via `detect_environment()`.
  Platform packages are imported lazily; no token is logged. `name` may be a
  tuple to try aliases in order (e.g. `("gh_token", "GH_TOKEN")`).
- `hf_auth.load_hf_token()` now delegates to `secret_store.get_secret("HF_TOKEN",
  env_vars=("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"))` then falls back to the
  `huggingface-cli` cache, so HF tokens work on Kaggle, Colab and locally.
- Tests: `tests/test_secret_store.py` covers env override, Kaggle, Colab,
  missing/default/required and hf_auth delegation.

## Progress 2026-12-23 (auto-fallback when CPT dir is missing)
- SFT failed on fresh runs because `configs/train_qlora.yaml` has
  `base_model: models/slm_med` (CPT output) and transformers resolved the
  missing local folder as an HF repo id → 404. No config edit was needed.
- New `slm_health.models.resolve_base_model(cfg_or_name)`: returns the local
  folder when it is a valid model dir (config.json + weights); if it is a
  local-looking path (starts with `models/`, `./`, `/`, ...) that is
  missing/incomplete, falls back to `cfg["base_model_fallback"]` or
  `Qwen/Qwen2.5-1.5B-Instruct`; HF repo ids pass through unchanged.
- Wired into SFT (`train.py` records the resolved `base_model` in
  `results/train_log.json`), CPT (`cpt_train`, `cpt_pipeline` tokenizer),
  both task evals, safety, confidence, efficiency, publish (merge + model card)
  and demo. Changing only code keeps the pipeline config hash unchanged, so
  done data phases stay DONE when CPT was skipped.

## Fix 2026-12-23 (SFT backward crash: loss has no grad_fn)
- On Colab, SFT failed in the first `backward()` with "element 0 of tensors
  does not require grad and does not have a grad_fn" (plus torch checkpoint
  warning "None of the inputs have requires_grad=True"). Cause: 4-bit QLoRA
  freezes the embeddings, so with reentrant gradient checkpointing the
  checkpointed decoder blocks get inputs without requires_grad and torch drops
  all gradients. `cpt_train` already used non-reentrant checkpointing, but
  `train.py` did not enable input grads and passed no checkpointing kwargs.
- New shared `models.apply_qlora(model, lora_cfg, gradient_checkpointing=)`
  (used by both SFT and CPT): `prepare_model_for_kbit_training` with
  `use_reentrant=False`, disables `use_cache`, attaches the LoRA adapter, and
  calls `enable_input_require_grads()` on the PEFT-wrapped model (with a
  forward-hook fallback). `train.py` also sets `gradient_checkpointing_kwargs=
  {"use_reentrant": False}` in TrainingArguments.
- Test covers the helper with a fake peft (both native and hook fallback).
