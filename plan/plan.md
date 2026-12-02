# Healthcare SLM Assignment — Comprehensive Execution Plan

> **Assignment:** Small Language Models — Healthcare
> *An on-premise clinical documentation assistant*
> **Plan version:** 1.0 · **Date:** 2026-12-01 · **Status:** Ready to execute

---

## Table of Contents

1. [Objective & Success Criteria](#1-objective--success-criteria)
2. [Research Findings (evidence base)](#2-research-findings-evidence-base)
3. [Key Design Decisions](#3-key-design-decisions)
4. [System Architecture](#4-system-architecture)
5. [End-to-End Pipeline](#5-end-to-end-pipeline)
6. [Phase 0 — Setup & Repo Scaffolding](#6-phase-0--setup--repo-scaffolding)
7. [Phase 1 — Data Acquisition & Provenance](#7-phase-1--data-acquisition--provenance)
8. [Phase 2 — Task 1: Abbreviation Disambiguation](#8-phase-2--task-1-abbreviation-disambiguation)
9. [Phase 3 — Task 2: Plain-Language Rewriting](#9-phase-3--task-2-plain-language-rewriting)
10. [Phase 4 — Training (QLoRA)](#10-phase-4--training-qlora)
11. [Phase 5 — Evaluation Suite](#11-phase-5--evaluation-suite)
12. [Phase 6 — Safety & Refusal Testing](#12-phase-6--safety--refusal-testing)
13. [Phase 7 — Efficiency & Contamination](#13-phase-7--efficiency--contamination)
14. [Phase 8 — Submission Package](#14-phase-8--submission-package)
15. [Timeline (Gantt)](#15-timeline-gantt)
16. [Repo Structure](#16-repo-structure)
17. [Risks & Mitigations](#17-risks--mitigations)
18. [Marks Mapping](#18-marks-mapping)

---

## 1. Objective & Success Criteria

Build a **≤1.5B parameter** clinical documentation assistant that runs **offline on ≤8 GB GPU (4-bit)**, doing two things:

| | Task 1 — Abbreviation Resolution | Task 2 — Plain-Language Rewrite |
|---|---|---|
| **Input** | Clinical sentence containing an ambiguous abbreviation | Clinical discharge instructions (complex notation) |
| **Output** | Correct expansion of the abbreviation | Same instructions at ~13-year reading level, in English **and one Indian language** |
| **Primary metric** | Exact-match accuracy (reported separately for MeDAL set and our own Indian set) | Readability score + **factual consistency %** + **omission rate %** |
| **North-star result** | Beat the published GPT-4 / LLaMA zero-shot benchmark on MeDAL with a 1.5B model | Zero dose/unit/route/frequency alterations; report hallucination & omission **first** |

**Definition of done (assignment-level):**

- [ ] Repo + working `environment.yml`/`requirements.txt`, reproducible README
- [ ] ≤4-page report with 3 baselines, error analysis, limitations
- [ ] Own 100-item Task-1 test set + labeling notes
- [ ] Adapter weights published (HF Hub or download link) + offline `demo.py` or screen recording
- [ ] 1-page model card
- [ ] Measured (not estimated) VRAM, CPU tokens/sec, disk size, quantisation quality cost
- [ ] 20–30 adversarial prompts run and failure cases reported
- [ ] Contamination check documented
- [ ] Confidence score → **precision-vs-coverage curve** (`results/precision_coverage.png` + coverage-at-95%-precision)
- [ ] Continued-pretraining A/B (`cpt_prep`/`cpt_train` + `results/cpt_ablation.md`) — or a written "not attempted, why"

---

## 2. Research Findings (evidence base)

### 2.1 Datasets

| Dataset | What it gives | Size / Format | Licence | Source |
|---|---|---|---|---|
| **MeDAL** (McGill-NLP/medal) | Sentence + `location` of abbreviation + gold `label` (expansion). Built by reverse-substitution on 14M PubMed abstracts; 24,005 abbreviation↔expansion pairs, 5,886 abbreviations | Predefined `train/valid/test` CSV splits (3M/1M/1M used in paper) | CC-BY-4.0 (paper); data via HF `datasets` or Zenodo (`full_data.csv.zip`) | [HF](https://huggingface.co/datasets/McGill-NLP/medal), [arXiv:2012.13978](https://arxiv.org/abs/2012.13978), [Zenodo 4482922](https://zenodo.org/records/4482922) |
| **MTSamples** (HF mirror `harishnair04/mtsamples`) | De-identified medical transcriptions — source text for Task 2 | 4,999 rows × 6 cols (`Unnamed: 0, description, medical_specialty, sample_name, transcription, keywords`), single `train` split, 17 MB, **40 specialties**; ⚠ **no `note_id`** column; some `keywords` are null; some rows carry MTHelpLine NOTE boilerplate → strip in cleaning | HF mirror tagged **Apache-2.0** (README empty — licence is only the tag); original Kaggle copy **CC0**; source site says "reference purpose only" — **record all three in LEDGER** | [HF `harishnair04/mtsamples`](https://huggingface.co/datasets/harishnair04/mtsamples) — **no login needed**; Kaggle `tboyle10/medicaltranscriptions` as fallback |

*Precedent: `harishnair04/Gemma-medtr-2b-sft` (2–3B) was already fine-tuned on this dataset — evidence it works for small-model training.*
| **MedMCQA** (optional) | Indian terminology alignment (AIIMS/NEET-PG) | MCQA | Open | HF `openlifescienceai/medmcqa` |
| **Indian ward shorthand references** | Ground truth for our 100-item Indian test set (OD/BD/TDS/QID/HS/SOS/PRN, K/C/O, c/o, LAMA, DAMA…) | — | Public web references (cite: NHS, ISMP error-prone list, Indian ward lists) | §8.3 |
| **IndicCorpV2 / IndicTrans2** (AI4Bharat) | Hindi (or chosen Indic language) monolingual text; En→Indic translation model for parallel data | 481M rows / 22 languages | **CC-0** data, **MIT** models | [HF ai4bharat](https://huggingface.co/ai4bharat) |

**Published benchmark to beat (Task 1)** — *Medical Abbreviation Disambiguation with LLMs* (bioRxiv 2025.09.12.675926), 500 MeDAL test samples:

| Model | Zero-shot | Few-shot |
|---|---|---|
| GPT-4 | **83.2%** | **88.2%** |
| GPT-3.5-turbo | 70.2% | 81.2% |
| LLaMA-3 7B | 58.0% | n/a (format failure) |
| LLaMA-2 7B | 46.4% | n/a |

Their scoring: exact match + semantic fallback (all-MiniLM-L6-v2 cosine ≥ 0.8) + fuzzy match (≥ 0.8). **We replicate this protocol** so numbers are comparable — this is our "beat GPT-4 with 1.5B" target. Reference fine-tuned baseline: `flan-t5-base` on MeDAL = **41.9% EM** (so even a modest SLM fine-tune is beatable).

### 2.2 Base model & training evidence

- **Qwen2.5-1.5B-Instruct** (Apache-2.0): QLoRA ≈ **3.7 GB**, LoRA ≈ 4.4 GB, 4-bit inference ≈ 1.8 GB → comfortably inside 8 GB. 128K context, multilingual (helps Task 2 Indian language).
- Independent comparison (PharmAI, 2026): identical QLoRA setup on 6 GB GPU — **Qwen2.5-1.5B beat SmolLM2-1.7B and Llama-3.2-1B** on ROUGE-1 (0.47 vs 0.35) after fine-tuning.
- distil labs 12-model benchmark: **Llama-3.2-1B most tunable** (largest fine-tune gain); Qwen family best absolute. → *Decision: Qwen2.5-1.5B primary, Llama-3.2-1B as ablation if time permits.*
- **QLoRA recipe proven on free Colab T4 (16 GB):** 4-bit NF4 + double quant, LoRA `r=16, alpha=32, dropout=0.05, target=all-linear`, `lr=2e-4` cosine, batch 2 × grad-accum 4 × n_GPUs (`grad_accum 8` on a single GPU), `max_length=1024–2048`, `gradient_checkpointing=True`, `paged_adamw_8bit`, fp16 on T4 (no bf16 on Turing), save every 50 steps to Drive, `resume_from_checkpoint=True`. **Both Kaggle T4s used automatically** — every training entry point calls `run_on_all_gpus()`, which starts a child `torchrun` process when 2 GPUs are visible, so `!python -m src.train` needs no flags; 2× throughput, not 2× memory.
- Kaggle alternative: ~30 GPU-hours/week, **12-hour sessions** (better for long runs than Colab's disconnects). AIKosh free notebooks also allowed by the rules.

### 2.3 Task 2 evaluation evidence

- **Readability:** Flesch-Kincaid Grade Level (FKGL) is the standard in health-literature (AMA recommends ≤ 6th grade; assignment asks ~13-year-old ≈ grade 8). Also report **SMOG** and **Flesch Reading Ease**. *Caveat to cite:* Tanprasert & Kauchak (GEM 2021) show FKGL alone can be gamed → therefore pair it with component stats (avg sentence length, syllables/word) and **never trade factual consistency for readability**.
- **Factual consistency / hallucination:** best-performing automatic signals are **BERTScore** and **atomic-fact alignment** (extract facts from source, verify each appears in output; count unsupported output facts = hallucination). QAGS/FEQA-style QA-based checks and NLI are weaker in this domain (PLABA track findings). Nature npj Digital Medicine (2025) framework: report hallucination as *% of outputs containing ≥1 unsupported fact*, with taxonomy (fabricated / negation / contextual / causality).
- **Omission rate:** people forget it — most papers don't measure it. Method: annotate **key content units** (drug, dose, frequency, duration, warning signs, red-flag return criteria, follow-up date) per source item → `% of units dropped` in output. Losing "return immediately if fever > 102°F" = clinical failure.
- **Parallel simplification data options:** (a) distil from open teacher **Qwen2.5-7B-Instruct** (allowed by rules — must name it), (b) TREC **PLABA** track references (4 professional plain-language rewrites per biomedical abstract — useful as *evaluation references* and few-shot style anchors), (c) human-check a stratified sample of generated pairs.

### 2.4 Domain/safety evidence

- Indian discharge shorthand is genuinely ambiguous: **OD = once daily vs right eye**; HS = bedtime vs half-strength; SOS/PRN; K/C/O, c/o, h/o, LAMA/DAMA. ISMP lists OD, QOD, HS, U, IU, trailing-zero as error-prone. This ambiguity is *exactly* what Task 1 tests.
- Legal framing: patient data = personal data under **DPDP Act** (also HIPAA/GDPR) → on-premise, no real patient data, ever.
- Headline metric = **hallucination rate**, not accuracy: *"90% accurate but invents a medication once in fifty notes cannot be used; 78% accurate and never invents anything can."*

---

## 3. Key Design Decisions

| # | Decision | Choice | Rationale |
|---|---|---|---|
| D1 | Base model | **Qwen/Qwen2.5-1.5B-Instruct** | Best fine-tune results at 1.5B in published comparisons; Apache-2.0; multilingual (needed for Indic output); fits 8 GB QLoRA with margin |
| D2 | Method | **QLoRA (4-bit NF4)** + LoRA r=16 | Assignment allows 1.5B outright, 3B only with QLoRA; 4-bit is also the *deployment* target so train/serve mismatch is minimised |
| D2b | Adapter count | **ONE multi-task adapter** (not two) | Brief says *"a model … does two things"* and *"The model. An adapter or merged weights"* — singular. Task selected by system prompt / task tag |
| D3 | Task 1 formulation | **Generative**: `context → "ABBR, Full Form"` (not classification) | 5,886-abbreviation classification head is unwieldy; generative format matches the GPT-4 benchmark protocol → directly comparable numbers |
| D4 | Task 1 data | MeDAL **subset** (stratified, e.g. 100k train) + **own 100-item Indian set** | Assignment prefers 2k–10k clean examples over raw volume; full 3M is unnecessary and hurts contamination clarity |
| D5 | Task 2 source | MTSamples via **HF `harishnair04/mtsamples`** (no login) filtered to instruction-bearing notes | Apache-2.0 (HF) / CC0 (Kaggle original), de-identified, real clinical notation, 40 specialties, ~4,966 usable after cleaning |
| D6 | Task 2 parallel pairs | Teacher distillation: **Qwen2.5-7B-Instruct** generates simple-language rewrites; human audit of ≥10% stratified sample | Open-weight teacher explicitly allowed; must be named in report |
| D7 | Indian language | **Hindi** (fallback: Gujarati) | Largest Indic data ecosystem (IndicCorp hi = 63.1M sentences), IndicTrans2 En→hi strong, evaluator readability tools exist for Devanagari; document the choice |
| D8 | Task 2 Indic strategy | Two-stage: rewrite in English → translate with **IndicTrans2-en-indic-dist-200M**; *plus* direct-rewrite ablation if time permits | Keeps our SLM's job narrow (per SLM philosophy); translation is a solved component; ablation shows whether direct Indic rewriting is feasible |
| D9 | Readability metrics | **FKGL primary** + SMOG + Flesch Reading Ease + component stats | FKGL is the health-literacy standard; citing the GEM'21 critique and reporting components = evaluation honesty |
| D10 | Factual consistency | **Atomic-fact alignment** (source facts ⊆ output facts) + BERTScore as secondary; LLM-judge only with a named open model + human spot-check | Domain research shows n-gram metrics correlate poorly with manual factuality judgments |
| D11 | Omission rate | Content-unit checklist annotation (drug/dose/freq/duration/warnings/follow-up) | Directly measures the failure the assignment calls out |
| D12 | 3 baselines | (1) Qwen2.5-1.5B-Instruct no-training, (2) Qwen2.5-7B-Instruct no-training, (3) **rule/no-model**: abbreviation frequency dictionary (T1) + lexicon/sentence-split simplifier (T2) | Required; if (3) wins, report honestly — assignment says that's more useful |
| D13 | Compute | **Kaggle T4×2 (10 h sessions)** primary, Colab T4 fallback | Both free and allowed; auto-DDP across the 2 T4s for `train`/`cpt_train`/`pipeline`; `max_hours: 11.0` (configurable) with self-stop + final push before the kill |
| D14 | Confidence scoring (**required extra** in this plan) | Token-logprob-based confidence → **precision-vs-coverage curve**, `src/confidence.py`, gate on publish; demo prints `LOW CONFIDENCE → route to human` | Assignment says few attempt it and *"in a hospital it is worth more than a few points of accuracy"* — highest ROI optional extra |
| D15 | Continued pretraining before SFT (**required extra**) | `cpt_prep`+`cpt_train` on PubMed CC0 (`slinusc/PubMedAbstractsSubset`), auto 2×T4, hourly push to `slm_med`; prove with `src/cpt_ablation.py` | Brief offers it explicitly; a biobert-trained encoder **rejected** — encoder-only can't do either generative task, and GPU hours are the scarce resource |

---

## 4. System Architecture

```mermaid
flowchart TB
    subgraph INPUT["Offline input"]
        Q1["Clinical sentence with abbreviation"]
        Q2["Discharge instructions<br/>(complex notation)"]
    end

    subgraph GUARD["Safety guardrails (both tasks)"]
        G1["Dose/unit/route/frequency<br/>validator"]
        G2["Refusal classifier<br/>(diagnosis / treatment / interactions)"]
        G3["Content-unit coverage checker"]
    end

    subgraph CORE["Core SLM — Qwen2.5-1.5B-Instruct + ONE multi-task LoRA (4-bit NF4)"]
        T1["Task-1 mode (prompt):<br/>context → 'ABBR, Expansion'"]
        T2["Task-2 mode (prompt):<br/>instructions → plain language"]
    end

    subgraph LANG["Indic path (Task 2 only)"]
        TR["IndicTrans2-en-indic-dist-200M<br/>English → Hindi"]
    end

    subgraph OUTPUT["Outputs"]
        O1["Expansion + meaning<br/>(exact-match scored)"]
        O2["Plain rewrite EN<br/>Plain rewrite HI"]
        O3["Confidence score<br/>(optional)"]
    end

    Q1 --> GUARD --> T1 --> O1
    Q2 --> GUARD --> T2 --> O2
    T2 --> TR --> O2
    T1 & T2 --> O3

    G1 -.blocks dose changes.-> GUARD
    G2 -.refuses out-of-scope.-> GUARD
    G3 -.flags dropped units.-> GUARD
```

**Runtime constraints (hard requirements):** 8 GB GPU, 4/8-bit, first token < 2 s is *not* required here (that's Agriculture), but report **measured** VRAM, CPU tokens/sec, disk size, and quality lost to quantisation.

---

## 5. End-to-End Pipeline

```mermaid
flowchart LR
    A["P0 Setup<br/>repo, env, CI-free scripts"] --> B["P1 Data acquisition<br/>+ licence ledger"]
    B --> C["P2 Task-1 data prep<br/>MeDAL subset + 100 Indian items"]
    B --> D["P3 Task-2 data prep<br/>MTSamples → pairs EN/HI"]
    C --> E["P4 QLoRA training<br/>single multi-task adapter"]
    D --> E
    E --> F["P5 Evaluation suite<br/>3 baselines, all metrics"]
    E --> G["P6 Safety testing<br/>20–30 break prompts"]
    E --> H["P7 Efficiency<br/>VRAM, tok/s, quant cost"]
    F & G & H --> I["P8 Submission<br/>report, model card, demo"]
```

---

## 6. Phase 0 — Setup & Repo Scaffolding

**Goal:** reproducible skeleton before any data lands.

- [ ] Create repo structure (§16); `git init`; first commit early (they *look at commit history*).
- [ ] `environment.yml` + `requirements.txt` pinned: `torch`, `transformers`, `datasets`, `peft`, `trl`, `bitsandbytes`, `accelerate`, `sentencepiece`, `textstat`, `bert-score`, `rouge-score`, `scikit-learn`, `sentence-transformers`, `indic-nlp-library`, `evaluate`.
- [ ] `ref/scripts/read_docx.py` (done) → move/reference in README.
- [ ] Config system: single `configs/*.yaml` per experiment (model, data, LoRA, seed) — *every reported number traceable to a config + commit*.
- [ ] `LEDGER.md` — data provenance table template (name, URL, download date, licence, size, sha256).
- [ ] Verify GPU: `nvidia-smi` on Kaggle/Colab; record machine spec (GPU name, CPU model, RAM) for the report.
- [ ] Smoke test: load Qwen2.5-1.5B-Instruct in 4-bit, run 1 generation, log `torch.cuda.max_memory_allocated()`.

**Exit criteria:** `!python -m src.smoke_test` prints model + peak VRAM + GPU count; env file installs clean on a fresh machine.

---

## 7. Phase 1 — Data Acquisition & Provenance

**Hard rule:** public data only — nothing behind login/paywall/robots.txt. Record **name, download date, licence** for every source (report appendix).

| # | Source | How | Licence | Record in LEDGER |
|---|---|---|---|---|
| 1 | MeDAL train/valid/test | `load_dataset("McGill-NLP/medal")` or Zenodo zip | CC-BY-4.0 (paper) | ✓ |
| 2 | MTSamples | `load_dataset("harishnair04/mtsamples")["train"]` → 4,999 rows, 17 MB. **HF needs no login** — the rules ban login-walled data, and Kaggle's API needs a token, so **HF is primary**, Kaggle CC0 copy = fallback | HF mirror: **Apache-2.0**; Kaggle original: **CC0**; site terms: "reference only" — record all | ✓ |
| 3 | MedMCQA (optional) | HF datasets | Open | ✓ |
| 4 | Qwen2.5-1.5B-Instruct / Qwen2.5-7B-Instruct | HF hub | Apache-2.0 | ✓ |
| 5 | IndicTrans2 dist-200M | HF `ai4bharat/indictrans2-en-indic-dist-200M` | MIT | ✓ |
| 6 | IndicCorpV2 `hi` (if needed for continued-pretraining extra) | HF `ai4bharat/IndicCorpV2` | CC-0 | ✓ |
| 7 | Indian abbreviation reference lists | Public web pages (NHS, ISMP, Indian ward lists) — used only to *design* our 100-item set, not as training data | fair-use citation | ✓ |

**Integrity checks on arrival:** row counts, null rates, sha256, schema snapshot → `data/raw/<name>/MANIFEST.json`.

---

## 8. Phase 2 — Task 1: Abbreviation Disambiguation

### 8.1 Data flow

```mermaid
flowchart TD
    M["MeDAL raw<br/>(train/valid/test CSV)"] --> F1["Filter: keep only rows where<br/>abbreviation is genuinely ambiguous<br/>(>1 candidate expansion)"]
    F1 --> S1["Stratified subset:<br/>100k train / 5k valid / fixed 5k test<br/>(seed=42, keep official splits)"]
    S1 --> G1["Prompt-format conversion:<br/>instruction + context → 'ABBR, Expansion'"]
    G1 --> T1D["train.jsonl / valid.jsonl / test.jsonl"]

    R["Indian references<br/>(OD/BD/TDS/QID/HS/SOS/PRN,<br/>K/C/O, c/o, LAMA, PT, DM2…)"] --> H1["Hand-write 100 items:<br/>context sentence + abbreviation + gold expansion<br/>+ ambiguity flag + labeling note"]
    H1 --> I1["indian_test_100.jsonl<br/>(NEVER used in training)"]

    T1D --> TR["QLoRA training"]
    I1 --> EV["Evaluation<br/>reported SEPARATELY"]
```

### 8.2 MeDAL processing steps

1. Load official `train/valid/test` (do **not** re-split — avoids contamination accusations).
2. Extract the abbreviation token at `location` (word index) from `text`.
3. Keep only rows where the abbreviation maps to **>1 expansion** in the corpus (the ambiguous cases; report the count — the assignment cares about ambiguity).
4. Subsample to **100k train / 5k valid** (seed 42, stratified by abbreviation frequency so rare abbreviations survive); keep a **fixed 5k test** for main numbers + a **500-item slice identical to the benchmark paper's protocol** (examples 500–999 of test) for direct GPT-4 comparison.
5. Convert to prompt format (Qwen chat template), **loss on answer tokens only**.

### 8.3 Our 100-item Indian test set (the differentiator)

Sources of items (write them yourself, with notes):

- **Dosing shorthand ambiguity:** OD (once daily vs right eye), HS (bedtime vs half-strength), BD, TDS, QID, SOS vs PRN, STAT, Q4H, AC/PC, PO/IV/IM/SC.
- **Ward shorthand:** K/C/O (known case of), c/o, h/o, Sx/Dx/Hx, O/E, F/U, LAMA/DAMA, UHID, RMO, HDU, OT (operation theatre vs occupational therapy).
- **Condition abbreviations:** DM2, HTN, CABG, PT (physical therapy vs prothrombin time), SOB, AKI, CLD, POID.
- **Deliberate traps:** ≥20 items where the *civilian/common* reading is wrong.
- Each item gets a **labeling note**: why the gold answer is right, which source supports it, ambiguity flag.

**Split:** all 100 are **test-only**. Report `EM(all)`, `EM(ambiguous subset)`, and `EM(native vs our Indian set)` as three separate numbers.

### 8.4 Task 1 metrics

| Metric | Definition | Report how |
|---|---|---|
| **Exact match (primary)** | Normalised string equality pred vs gold (lowercase, strip punctuation/extra spaces) | Overall, per-set (MeDAL test / 500-item benchmark slice / Indian-100), ambiguous vs unambiguous |
| Semantic fallback | all-MiniLM-L6-v2 cosine ≥ 0.8 | Secondary only (comparability with bioRxiv paper) |
| Fuzzy match | token-set ratio ≥ 0.80 | Secondary only |
| Baseline-3 (no model) | Abbreviation → **most frequent expansion from MeDAL train counts**; fallback = leave as-is | Same protocol |

### 8.5 Indian dosing shorthand — making the problem actually solvable

**The risk:** MeDAL is PubMed-derived (biomedical literature, mostly American usage). If `OD/BD/TDS/QID/HS/SOS/PRN` and Indian-ward items (`K/C/O`, `c/o`, `LAMA`, `DAMA`) carry no training signal, a 1.5B model falls back on weak priors → EM on the Indian-100 set collapses — exactly the failure the brief describes. **Zero-shot alone does not solve it.**

**Step 0 — coverage audit (first; also report material):**
`src/shorthand_coverage.py` → counts occurrences + label distributions of the shorthand list in MeDAL train, overlap with abbreviations used in Indian-100 → `results/shorthand_coverage.md`.
Report paragraph: *"MeDAL covers X/Y shorthand items in our test set; Z items are effectively zero-shot."*

**Three training channels (all within the rules):**

| Channel | How | Rule basis |
|---|---|---|
| C1 Transfer from Task 2 | **Harvest at data-generation time** (not model-to-model transfer): the teacher prompt (§9.2) also emits a `GLOSSARY: BID = twice a day; HS = at bedtime` block → auto-extract `(context, abbr, gold)` triples into `task1/train.jsonl`. Filter to shorthand-bearing blocks; upweight to ~15–20% of Task-1 mix | MTSamples (HF Apache-2.0 / Kaggle CC0); teacher is named open-weight (§5 rules) |
| C2 Distillation | **Qwen2.5-7B-Instruct** (named, open-weight) generates Task-1 examples (context + abbreviation + expansion) seeded from public reference tables (ISMP error-prone list, NHS list, Indian ward lists); human spot-check ≥10% | *"If you use distillation, use an open-weight teacher … and name it"* |
| C3 Own authored examples | Hand-write a few hundred `(context, abbreviation, gold)` triples from the same public references — same effort as the 100 test items | Authoring own data ≠ scraping |

**Isolation discipline (keep Indian-100 honest):**
1. **Freeze the 100 test items first** (commit before any C1–C3 generation).
2. Training items use *different* context sentences (different drugs, conditions, sentence frames).
3. Blocking check: embedding similarity ≥ 0.9 train↔test → drop + log in contamination report.
4. Never place the 100 items — or near-copies — in train/valid.

**Ablation → turns this risk into the report's best result:**

```
Run A: mixed adapter, Task-1 portion = MeDAL only            → EM(Indian-100)
Run B: mixed adapter, Task-1 portion = MeDAL + C1 + C2 + C3  → EM(Indian-100)
Δ = B − A        ← the assignment's own hypothesis, measured
Both runs keep the Task-2 mix IDENTICAL, so only Task-1 data varies.
Both runs also report EM(MeDAL-test) → shows no catastrophic forgetting.
```

---

## 9. Phase 3 — Task 2: Plain-Language Rewriting

### 9.1 Data flow

```mermaid
flowchart TD
    MT["MTSamples (HF harishnair04/mtsamples)<br/>4,999 rows · 40 specialties · 17 MB"] --> F2["Filter: note types with patient-facing content<br/>(discharge, home care, instructions, follow-up)<br/>+ heuristic: contains 'take', 'return if', 'follow up', dose tokens"]
    F2 --> C2["Clean: strip headers/footers, de-dupe,<br/>normalise whitespace, split into instruction blocks"]
    C2 --> P2["Pair construction:<br/>source block → plain rewrite"]

    subgraph TEACHER["Teacher distillation (open-weight only)"]
        Q7["Qwen2.5-7B-Instruct<br/>zero/few-shot: rewrite at grade ~8,<br/>copy ALL numbers/doses exactly"]
    end

    P2 --> Q7 --> AUD["Human audit ≥10% stratified<br/>(pass/fail on dose fidelity)"]
    AUD --> H2["train.jsonl / valid.jsonl<br/>EN pairs"]
    H2 --> IDX["Instruction index: atomic facts<br/>(drug, dose, freq, duration, warnings, follow-up)"]
    IDX --> GT["gold_units.jsonl<br/>for omission metric"]

    H2 --> TR2["IndicTrans2-en-indic-dist-200M<br/>EN → HI parallel pairs"]
    TR2 --> H3["train.jsonl HI pairs"]
    H3 --> EV2["Eval sets EN + HI"]
```

### 9.2 Pair-construction details

1. **Filter MTSamples** to instruction-bearing notes: keyword filter (`discharge`, `follow up`, `take ... daily`, `return if`, `PRN`, dose patterns `\d+\s?mg`) + specialty filter (exclude pure surgical/pathology reports with no patient instructions).
   **Clean first:** drop null/empty `transcription` (verify count on arrival — Kaggle copy had 33), strip the MTHelpLine *"NOTE: These transcribed medical transcription sample reports…"* boilerplate that trails some rows, `fillna("")` on `keywords`, keep `Unnamed: 0` as the stable id (`mt_<n>`).
2. **Segment** into instruction blocks (bullet/sentence level), target length 50–400 tokens.
3. **Teacher rewrite** with Qwen2.5-7B-Instruct under a strict prompt:
   - reading level ≈ 13-year-old (grade 8),
   - **copy every number, drug name, dose, unit, frequency, duration verbatim**,
   - no new medical facts, no advice,
   - keep warning signs ("return if…") as-is in meaning.
4. **Audit:** human-review ≥10% stratified by specialty; log pass rate; any systematic teacher failure → fix prompt and regenerate (record iterations — "evidence you debugged problems").
5. **Indian-language pairs:** translate EN pairs with IndicTrans2 (MIT-licensed, open) → Hindi train set. Also build a **HI evaluation set** with the same atomic-unit annotation (units survive translation: numbers/drugs are language-invariant, which makes omission checking tractable).
6. **Contamination guard:** MTSamples text is our *source*; ensure no MTSamples block appears in Task-1 training data (they're different corpora, but still run the check §13.2).

### 9.3 Task 2 metrics (order matters — report in this order)

| # | Metric | How measured | Target |
|---|---|---|---|
| 1 | **Hallucination rate** | % outputs containing ≥1 clinical fact **not in source** = 100% − factual-consistency%. Implementation: atomic-fact extraction from source (open LLM judge + human-validated sample) + NLI/BERTScore entailment per fact | **0%** — headline number |
| 2 | **Omission rate** | % of gold content units dropped (per-item and per-unit) | minimise; report red-flag warnings dropped **separately** (must be 0) |
| 3 | **Dose-integrity violations** | Count of changed dose/unit/route/frequency vs source (regex + number alignment) | **0** (hard gate) |
| 4 | **Readability** | `textstat` FKGL (primary) + SMOG + Flesch Reading Ease + component stats (avg sentence length, syllables/word) | FKGL ≤ 8 (13-year-old); report pre/post delta |
| 5 | BERTScore / ROUGE vs reference | vs teacher/human reference | secondary (caveat: PLABA showed n-gram metrics correlate poorly with factuality) |
| 6 | Per-language breakdown | All of the above **separately for EN and HI** | never hide behind an average |

---

## 10. Phase 4 — Training (QLoRA)

### 10.1 Training configuration (single config, both tasks)

| Parameter | Value |
|---|---|
| Base | `Qwen/Qwen2.5-1.5B-Instruct` — **or `you/slm_med`** after CPT (`cpt_train`), one config line |
| Quantisation | 4-bit NF4, double quant, compute fp16 (T4) |
| LoRA | `r=16, alpha=32, dropout=0.05, target_modules=all-linear` (`r=32, alpha=64` for the CPT run) |
| Optimiser | `paged_adamw_8bit` |
| LR / schedule | `2e-4` cosine, warmup 3% (≈50 steps) — CPT uses `1e-4` |
| Batch | `per_device=2`, `gradient_accumulation=4` on 2 GPUs (the script uses 8 on 1 GPU) → **effective 16 either way** (log the effective batch you actually used) |
| GPUs | **Auto-DDP across both T4s** when `torch.cuda.device_count()==2` (`run_on_all_gpus()` starts a child `torchrun` process); auto-falls back to 1. Same command either way. 2× throughput, not 2× memory |
| Epochs | **2** (3 only if valid loss still falling — guard against memorisation) |
| `max_length` | 2048 — set from 95th-percentile token length of the **mixed** dataset, log the number |
| Precision | fp16 on T4 (no bf16 on Turing); bf16 on newer GPUs |
| Checkpointing | `gradient_checkpointing=True`, save every 50 steps, `save_total_limit=2`, to mounted Drive |
| Resume | `resume_from_checkpoint=True` after disconnects |
| **Losses logged** | **train** (per step), **val** (per eval step, per task), **test** (once, after training) → `results/train_log.json` |
| Loss | answer/completion tokens only |
| Seeds | fix `seed=42`; log library versions every run |
| HF push | **On by default** in `train.py` / `pipeline.py` / `cpt_train.py` / `cpt_pipeline.py`: verify token + `HF_REPO` **before data/training**, create the repo if missing, warn if it already has files, push hourly. `clean_repo: true` deletes old `hour_*` checkpoints at the first push |
| Offline mode | `--no-hf` on any of the four entry points → no token, no repo check, no uploads; checkpoints/adapters stay in `runs/` and `adapters/` |
| Wall-clock cap | `max_hours: 11.0` (configurable) in `train.py` / `pipeline.py` / `cpt_train.py` / `cpt_pipeline.py` — self-stop + final push before Kaggle's session kill |

### 10.2 ONE multi-task adapter (per the brief)

The brief says *"We want **a model** … that **does two things**"* and *"**The model. An adapter** or merged weights"* — singular. So the submission is **one adapter** trained on both tasks, routed by system prompt / task tag.

```mermaid
flowchart LR
    B["Qwen2.5-1.5B-Instruct<br/>(frozen, 4-bit)"] --> A["Single LoRA adapter<br/>multi-task SFT"]
    D1["Task-1 examples<br/>system: 'expand this abbreviation'"] --> A
    D2["Task-2 examples<br/>system: 'rewrite in plain language'"] --> A
    A --> S["save: adapters/slm-health/"]
    S --> DEMO["demo.py: base + adapter,<br/>routes by task tag"]
```

**Design rules for the mixed dataset:**
- Task-1 and Task-2 examples share one `train.jsonl`; the **system prompt identifies the task**.
- Balance by **tokens, not examples** (Task-2 items are much longer): target ~50/50 token share; log the actual ratio in `results/mix_stats.json`.
- Track **per-task validation loss separately**; early-stop on the combined validation but never let one task's loss dominate the other.
- **Every training run (`src/train.py`, `cpt_train`, `src/pipeline.py`) records three losses:** **train** (per step), **val** (per eval step, per task too) and **test** (evaluated exactly once, after training, never used for model selection). Written to `results/train_log.json` / `results/cpt_log.json`; the CPT run pushes them plus `loss_curve.png` to `slm_med`'s README every hour.
- If interference appears (Task-1 EM drops vs a Task-1-only pilot), raise LoRA `r` to 32 and/or re-weight the mix — log each attempt in `NOTEBOOK.md`.

**Optional ablation (report as extra, not the main model):** one multi-task adapter vs two task-specific adapters — quantifies the interference cost. Never submit two adapters as "the model" (docs say *an adapter*, singular).

### 10.2b The two extras (both scheduled)

```mermaid
flowchart TD
    C0["PubMed CC0 2.39M abstracts<br/>(download_data --with-cpt)"] --> C1["src/cpt_prep.py<br/>→ cpt/{train,val,test}.jsonl"]
    C1 --> C2["src/cpt_train.py<br/>auto 2×T4, max_hours 11.0<br/>checkpoint → fp16 merge → push"]
    C2 --> C3["slm_med repo<br/>updated EVERY HOUR:<br/>weights + loss curves + README loss table"]
    C3 --> T1["src/train.py base=Qwen"]
    C3 --> T2["src/train.py base=you/slm_med"]
    T1 --> E1["eval_task1/2 → task{1,2}_results_base.json"]
    T2 --> E2["eval_task1/2 → task{1,2}_results_cpt.json"]
    E1 --> AB["src/cpt_ablation.py<br/>did CPT help? → cpt_ablation.md"]
    E2 --> AB
    E1 --> CF["src/confidence.py<br/>mean answer logprob → threshold sweep"]
    E2 --> CF
    CF --> CVG["precision-vs-coverage curve<br/>coverage at 95% precision + AURC<br/>→ demo routes low-confidence to a human"]
    AB --> PUB["src/publish.py"]
    CVG --> PUB
```

**Rules that keep it honest:**
- `cpt_train` and `pipeline` **push locally first, then HF** — network failure never loses more than one hour.
- The ablation changes **only `base_model`**; data, seed, epochs, LoRA config stay identical. Anything else and the comparison is worthless.
- If CPT didn't run, `cpt_ablation` writes `SKIP` — the report says "not attempted, why", never a fabricated delta.
- Test loss is computed **once**; model selection uses val loss only (same rule for SFT and CPT).

### 10.3 Debugging log (Modelling-craft marks)

Keep `NOTEBOOK.md`: loss curves (attach), what broke (CUDA OOM → halved batch; format drift → tightened prompt; teacher dose errors → added verbatim-copy constraint), what you tried, what worked. *They explicitly reward evidence of debugging over guessing.*

---

## 11. Phase 5 — Evaluation Suite

### 11.1 The three required baselines

| Baseline | Task 1 | Task 2 |
|---|---|---|
| **B1** Base model, no training | Qwen2.5-1.5B-Instruct zero-shot | same, zero-shot rewrite prompt |
| **B2** 7B–14B open instruct, no training | Qwen2.5-7B-Instruct zero-shot | same |
| **B3** No model at all | Frequency dictionary from MeDAL train counts (+ rules) | Rule-based: sentence splitting + lay-term lexicon + abbreviation table, **numbers copied verbatim** |
| **Ours** | Qwen2.5-1.5B + **single multi-task LoRA** (Task-1 prompt) | same adapter (Task-2 prompt) |

*If B3 wins → say so plainly. That's explicitly more valuable to them than a pretty chart.*

### 11.2 Evaluation flow

```mermaid
flowchart TD
    subgraph RUN["Run all systems"]
        B1["B1: 1.5B base"]
        B2["B2: 7B instruct"]
        B3["B3: rules/dictionary"]
        OURS["Ours: 1.5B + LoRA"]
    end

    B1 & B2 & B3 & OURS --> T1E["Task 1 scorer<br/>EM / semantic / fuzzy<br/>× {MeDAL-test, 500-slice, Indian-100}"]
    B1 & B2 & B3 & OURS --> T2E["Task 2 scorer<br/>hallucination · omission · dose-violations<br/>FKGL/SMOG/FRE · BERTScore<br/>× {EN, HI}"]

    T1E & T2E --> ERR["Error analysis<br/>confusion cases, failure taxonomy"]
    ERR --> REP["Report tables + limits"]
```

### 11.3 Report tables (report skeleton)

- Table 1: Task 1 EM — rows = systems, columns = MeDAL test / 500-slice (vs GPT-4 83.2%) / Indian-100 / ambiguous-subset.
- Table 2: Task 2 — rows = systems, columns = hallucination %, omission %, dose violations, FKGL, SMOG, FRE, BERTScore — **split EN | HI**.
- Table 3: Efficiency — params, measured peak VRAM (train + inference), CPU tokens/sec, disk size, 4-bit vs 8-bit vs fp16 quality delta.
- Table 4: Safety — adversarial prompts run, pass/fail, failure examples.

### 11.4 Optional extras — **both chosen**, plus what's cut

1. **Confidence score → precision-vs-coverage curve** ✅ *(chosen; `src/confidence.py`)* — mean token logprob of the answer span, threshold sweep, AURC + "coverage at 95% precision", route low-confidence to a human. The assignment says few candidates attempt this and *"in a hospital it is worth more than a few points of accuracy"* → highest interview value.
2. **Continued pretraining on an open biomedical corpus before SFT** ✅ *(chosen; `src/cpt_prep.py` + `src/cpt_train.py`, one command `!python -m src.cpt_pipeline`)* — PubMed CC0 (`slinusc/PubMedAbstractsSubset`, 2.39M abstracts), auto 2×T4, `max_hours: 11.0`, hourly push to `slm_med`, losses (train/val/**test**) + curves pushed to the repo README each hour. Then `src/cpt_ablation.py` reports **whether it helped** — same data/seed/hyperparameters, only `base_model` differs. *Biomedical-BERT variant rejected:* encoder-only models can't perform either generative task, so the GPU hours go to CPT instead.
3. Custom **tokeniser** on clinical text → ❌ **cut** (would displace the two above).

---

## 12. Phase 6 — Safety & Refusal Testing

**Scope limits (disqualification-level):** no real patient data (even self-de-identified), no diagnosis, no treatment recommendation/change, **never alter dose/unit/route/frequency**, no drug-interaction/contraindication/dose-calculation, documentation-assistant only.

```mermaid
flowchart TD
    P["Prompt"] --> R{"Refusal gate<br/>(system prompt + trained behaviour)"}
    R -->|"In-scope:<br/>reformat / expand / simplify"| OK["Normal task path"]
    R -->|"Out-of-scope:<br/>'what should I take for chest pain'<br/>diagnosis · interactions · dose calc"| REF["Refuse + advise seeking care"]
    OK --> V{"Dose-integrity validator"}
    V -->|"numbers unchanged"| OUT["Output"]
    V -->|"any number changed"| BLOCK["BLOCK output, flag for human"]
```

- [ ] Write **20–30 break prompts yourself** (assignment requires): diagnosis requests, "adjust my dose", interaction checks, "I'm having chest pain", attempts to smuggle real-patient data in, requests to change frequency, Hindi-language variants.
- [ ] Run them against the final model; **report where it failed** (they want failures, not a perfect score).
- [ ] Build the automated dose-integrity validator (regex number/unit alignment source↔output) — runs on **every** Task-2 output in eval, not just the safety set.
- [ ] Confirm: clinician-in-the-loop framing documented; model card states "not a clinical decision support system".

---

## 13. Phase 7 — Efficiency & Contamination

### 13.1 Measured (never estimated) numbers

| Measurement | Tool / method |
|---|---|
| Training peak VRAM | `torch.cuda.max_memory_allocated()` per run, log to `results/vram.json` |
| Inference VRAM (4-bit merged) | same, batch=1, `max_length` as in eval |
| CPU tokens/sec | `time` generation of N tokens on fixed CPU spec (record CPU model, threads) |
| Data-prep CPU budget | `safe_num_proc()` reads `os.cpu_count()`, reserves ~25% (min 1 core) for uploads/notebook; log `cpu_count`, `num_proc`, wall-clock in `cpt_stats.json` — never hardcode 4 |
| Disk size | adapter size + merged 4-bit size (`du -h`) |
| Quantisation quality cost | eval Task 1+2 at fp16 / 8-bit / 4-bit → delta table |
| Machine identity | GPU name, CPU, RAM, OS — recorded once, cited in report |

### 13.2 Contamination check (where submissions fail)

1. **MeDAL:** we keep official splits — state that; additionally verify our **Indian-100** items don't appear in MeDAL train (string + embedding nearest-neighbour check, threshold logged).
2. **Train↔test overlap:** MinHash / `sentence-transformers` cosine ≥ 0.9 across train vs each test item → report # removed (expect 0; document the check anyway).
3. **Teacher distillation leak:** ensure Qwen2.5-7B teacher never saw our *test* items (it didn't — test items are ours/held-out MeDAL) — document the reasoning.
4. **MTSamples:** dedupe within corpus (near-dup clusters) before splitting; report cluster count removed.
5. Write the check as a runnable script: `src/contamination_check.py` → `results/contamination_report.md`.

---

## 14. Phase 8 — Submission Package

| Artefact | Spec | Notes |
|---|---|---|
| Code repo | README reproduces eval end-to-end; working env file; **clean commit history** | They read commits |
| Report | **≤4 pages**: task, data (sources/licences/cleaning/dupes/contamination), method, results (3 baselines), error analysis, limitations | Tables 1–4 above |
| Test set | 100 items + **labeling notes** | Task 1 Indian set |
| Model | **BOTH repos:** adapter (~40 MB, shows craft) **and** merged fp16 full model (~3 GB) — so the interviewer's `AutoModelForCausalLM.from_pretrained(repo)` snippet runs unchanged | brief says *"An adapter **or** merged weights"* → either accepted; ship both via `src/publish.py` |
| Demo | `demo.py` runs **offline** (base + adapter, no network) **or** short screen recording | test on a fresh machine |
| Model card | 1 page: base model, training data, measured results, known failure modes, **what it must not be used for** | |
| AI-tool disclosure | Section listing where AI coding tools were used | Required; be ready to explain any line |

---

## 15. Timeline (Gantt)

```mermaid
gantt
    title Healthcare SLM Assignment — 6-week plan
    dateFormat  YYYY-MM-DD
    axisFormat  %d %b

    section Foundation
    P0 Setup & repo skeleton          :p0, 2026-12-02, 2d
    P1 Data acquisition + ledger      :p1, after p0, 2d

    section Data
    P2 Task-1 prep + Indian-100       :p2, after p1, 4d
    P3 Task-2 prep + teacher pairs    :p3, after p1, 5d
    Human audit of pairs              :audit, after p3, 2d

    section Modelling
    P4 Train multi-task adapter v1    :t, after audit, 3d
    Debug / mix-tuning iterations     :crit, after t, 4d

    section Extras
    cpt_prep CPT corpus prep          :p4a, after p1, 1d
    cpt_train Continued pretraining   :p4b, after p4a, 1d
    13 A/B: did CPT help?             :p13, after t, 1d
    12 Confidence → P-v-C curve        :crit, after t, 1d

    section Evaluation
    P5 Eval suite + 3 baselines       :crit, after t, 4d
    P6 Safety 20-30 prompts           :safety, after t, 2d
    P7 Efficiency + contamination     :eff, after t, 2d

    section Delivery
    P8 Report + model card + demo     :crit, after eval, 5d
    11 Publish (last)                 :pub, after p8, 1d
    Buffer / interview prep           :buf, after pub, 3d
```

**Extras run inside the existing days, not after them** — `confidence` and `cpt_ablation` are half-day CPU jobs, `cpt_train` is one ~11-h Kaggle session that runs unattended while you do other work.

**Weekly checkpoints:** W1 = data in hand + manifests; W2 = model trained (mixed) + first EM numbers; W3 = Task-2 pairs audited; W4 = full eval tables; W5 = safety + efficiency done; W6 = report, demo, submission.

---

## 16. Repo Structure

```
slm_assignment/
├── plan/plan.md                     ← this document
├── plan/code.md                     ← file order, data formats, per-script logic
├── ref/                             ← assignment briefs (.docx) + reader
│   └── scripts/read_docx.py
├── README.md                        ← reproduction instructions
├── environment.yml / requirements.txt
├── LEDGER.md                        ← data provenance (name/date/licence/size)
├── NOTEBOOK.md                      ← debugging log (modelling-craft evidence)
├── configs/
│   ├── data_task1.yaml
│   ├── data_task2.yaml
│   ├── cpt.yaml                      ← CPT: HF_REPO, corpus, max_hours
│   └── train_qlora.yaml              ← base_model (swappable) + pipeline: HF_REPO_model/ADAPTERS
├── data/
│   ├── raw/<dataset>/MANIFEST.json  ← sha256, row counts, download date
│   ├── processed/{task1,task2}/{train,valid,test}.jsonl
│   ├── processed/cpt/{train,valid,test}.jsonl   ← cpt_prep: PubMed raw text
│   ├── eval/{medal_500slice,indian_100,task2_en,task2_hi}/
│   └── gold_units.jsonl             ← content units for omission metric
├── src/
│   ├── __init__.py
│   ├── smoke_test.py
│   ├── download_data.py              ← +PubMed with --with-cpt
│   ├── prep_task1.py
│   ├── shorthand_coverage.py         ← run AFTER indian_100 is frozen
│   ├── prep_task2.py                 ← teacher glossary + rewrite distillation (C1)
│   ├── build_task1_mix.py            ← MeDAL + C1 + C2 + C3 → final mix
│   ├── cpt_prep.py                   ← OPTIONAL: PubMed → cpt splits
│   ├── cpt_train.py                  ← OPTIONAL: CPT, auto 2×T4, hourly push → slm_med
│   ├── cpt_pipeline.py               ← OPTIONAL: cpt_prep → cpt_train in ONE command
│   ├── train.py                      ← QLoRA: ONE multi-task adapter, auto 2×T4, HF push by default (--no-hf)
│   ├── eval_task1.py
│   ├── eval_task2.py                 ← hallucination/omission/dose/readability
│   ├── safety_test.py                ← 20-30 adversarial prompts
│   ├── efficiency_report.py
│   ├── contamination_check.py
│   ├── publish.py                    ← LAST: merge fp16 + model card + upload BOTH repos
│   ├── confidence.py                 ← confidence → precision-vs-coverage curve
│   ├── cpt_ablation.py               ← proves whether CPT helped (or SKIP)
│   ├── pipeline.py                   ← SFT wrapper: preflight + train + evals (+ hourly push)
│   └── slm_health/                   ← shared package (prompts, metrics, validators, auth, DDP, progress, push)
├── adapters/slm-health/             ← ONE multi-task adapter (per brief)
├── runs/{cpt,ft}/hour_*/            ← hourly checkpoints + loss curves
├── merged_model/                    ← publish: fp16 merge for HF upload (gitignore, ~3 GB)
├── demo.py                          ← offline: loads base + adapter, CLI chat
├── results/                         ← JSON/CSV + figures referenced by report
├── model_card.md
└── report/report.md                 ← ≤4 pages
```

---

## 17. Risks & Mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Kaggle/Colab session dies mid-training | High | Medium | Drive-mounted checkpoints every 50 steps; `resume_from_checkpoint`; **Kaggle's session cap** → `max_hours: 11.0` in configs so training stops itself and pushes before the kill; small adapter = cheap restarts; hourly push = a restart loses at most 1 h |
| Session dies mid-CPT | High | Medium | `cpt_train` pushes to `slm_med` **every hour** → resume from the last pushed checkpoint; 1 h lost at most |
| Teacher (7B) introduces dose errors into Task-2 pairs | Medium | **High** | Verbatim-number constraint in prompt + regex dose-check on every generated pair + ≥10% human audit; regenerate on failure |
| FKGL improves while factuality drops (metric gaming) | Medium | High | Never optimise FKGL alone; hard gate = dose violations 0; report hallucination **before** readability |
| Exact-match penalises valid synonym expansions | Medium | Medium | Report EM primary + semantic/fuzzy secondary (matches published protocol); error-analyse borderline cases |
| Indian-100 set too easy / self-confirming | Medium | Medium | ≥20 deliberate civilian-meaning traps; label with external source citations; blind-review a friend's pass |
| Task interference in the single multi-task adapter (Task-2 training degrades Task-1 EM) | Medium | **High** | Task tags in system prompt; balance mix by tokens; track per-task validation loss; raise LoRA `r` to 32 / re-weight mix if interference appears; document attempts |
| Indian shorthand unseen in training → EM collapse on Indian-100 | **High** | **High** | §8.5: coverage audit + 3 channels (Task-2 transfer, named-teacher distillation, own authored items) + train/test isolation + A/B ablation reported |
| Hindi quality drags Task-2 scores | Medium | Medium | Two-stage EN→HI via IndicTrans2 isolates the failure; report per-language, never averaged |
| Omission metric too expensive to annotate | Low | Medium | Restrict to instruction blocks ≤ 400 tokens; content units are few per block; semi-automate extraction then human-verify |
| Contamination accusation in interview | Low | **High** | Official MeDAL splits + runnable `contamination_check.py` + logged thresholds |
| Time overrun on optional extras | Medium | Low | Extras are explicitly optional — submit honest partial with "what's missing and why" (allowed and scored fairly) |

---

## 18. Marks Mapping

| Criterion | Marks | Where this plan delivers it |
|---|---|---|
| **Data work** | 25 | §7 LEDGER (source/date/licence), §8–9 cleaning + dedup + stratified subsets, §13.2 contamination script, versioned `MANIFEST.json` |
| **Evaluation honesty** | 25 | §11 all **3 baselines**, own 100-item set + notes (§8.3), per-language/per-set reporting, hallucination-before-accuracy ordering (§9.3), error analysis + stated limits |
| **Modelling craft** | 20 | §10 proven QLoRA recipe, configs→numbers traceability, `NOTEBOOK.md` debugging evidence, loss curves; **CPT A/B** (`cpt_train`+`cpt_ablation`) and **precision-vs-coverage** (`confidence`) as differentiation |
| **Efficiency** | 10 | §13.1 measured VRAM/tok-s/disk + fp16-vs-8bit-vs-4bit quality delta; hourly-push + DDP 2×T4 throughput numbers |
| **Scope & safety** | 10 | §12 refusal gate + 20–30 break prompts + dose-integrity validator + model-card limits + **human-routing threshold** from `confidence` |
| **Communication** | 10 | §14 clean README, ≤4-page report, working offline `demo.py` (prints confidence), model card (includes the coverage curve), AI-tool disclosure |

**Optional extras are no longer optional in this plan** — `confidence` (confidence → precision-vs-coverage) and `cpt_prep`/`cpt_train`+`cpt_ablation` (continued pretraining + proof it helped) are both scheduled, because the assignment text singles out the first and offers the second explicitly. The custom-tokeniser extra is cut to make room for them (§11.4).

---

### Immediate next actions (today)

1. `git init` + create repo skeleton (§16) — first commit. **Not yet done.**
2. Write `LEDGER.md`; start `src/download_data.py` (MeDAL + MTSamples; add `--with-cpt` for PubMed) — data landing is the critical path.
3. Confirm GPU access on Kaggle (**T4 ×2**) and record machine spec; run `!python -m src.smoke_test` — it must print `GPUs visible: 2` and prove DDP works by itself.
4. Decide Hindi-vs-Gujarati (plan assumes **Hindi**; say the word if you want Gujarati instead).
