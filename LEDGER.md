# LEDGER — data provenance

> Every dataset used in training/evaluation. One row per source. Record **all** licence
> statements, not just the friendliest one. `MANIFEST.json` per dataset holds sha256 + rows.

| # | Source | URL | Download date | Licence | Size / rows | Used for | MANIFEST |
|---|---|---|---|---|---|---|---|
| 1 | MeDAL (`McGill-NLP/medal`) | https://huggingface.co/datasets/McGill-NLP/medal | pending | CC-BY-4.0 (paper) | 24,005 abbr↔expansion pairs | Task 1 train/valid/test | `data/raw/medal/MANIFEST.json` |
| 2 | MTSamples (`harishnair04/mtsamples`) | https://huggingface.co/datasets/harishnair04/mtsamples | pending | HF tag Apache-2.0 (README empty) · Kaggle original CC0 · source site "reference purpose only" | 4,999 rows, ~17 MB | Task 2 source notes | `data/raw/mtsamples/MANIFEST.json` |
| 3 | PubMed abstracts (`slinusc/PubMedAbstractsSubset`) | https://huggingface.co/datasets/slinusc/PubMedAbstractsSubset | pending | CC0-1.0 | 2,392,165 rows, 3.49 GB | CPT only (`--with-cpt`) | `data/raw/pubmed/MANIFEST.json` |
| 4 | Qwen2.5-1.5B-Instruct | https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct | pending | Apache-2.0 | 1.5B params | base model | model card |
| 5 | Qwen2.5-7B-Instruct | https://huggingface.co/Qwen/Qwen2.5-7B-Instruct | pending | Apache-2.0 | 7B params | named open-weight teacher (Task 2 pairs, C2) | model card |
| 6 | IndicTrans2 dist-200M | https://huggingface.co/ai4bharat/indictrans2-en-indic-dist-200M | pending | MIT | 200M params | EN→HI translation of Task-2 pairs | model card |
| 7 | IndicCorpV2 `hi` | https://huggingface.co/datasets/ai4bharat/IndicCorpV2 | pending | CC-0 | 481M rows / 22 langs | optional (not currently used) | — |
| 8 | Public Indian abbreviation references (M.I.C.E Labs, Medabha, ISMP 2021, Vitels) | see `data/SOURCES_INDIAN.md` | 2026-12-02 | cited fair use; used only to *design* labels, not as training text | — | Indian-100 + C3 authoring | `data/SOURCES_INDIAN.md` |

**Rules:** public data only; nothing behind login/paywall/robots.txt. Datasets 1–3 are
downloaded by `python -m src.download_data [--with-cpt]`, which writes the manifests.
MeDAL is fetched as the official `pretrain_subset.zip` and extracted, because its HF
repo still uses a legacy dataset script unsupported by modern `datasets`.

> Note: `data/eval/indian_100.jsonl` and `data/raw/c3_authored.jsonl` are **synthetic,
> de-identified** examples authored from the public reference tables above — no patient data.
