# Provenance: Indian Task-1 data

Files:
- `data/eval/indian_100.jsonl` — **100 test-only** items (frozen before C1/C2/C3).
- `data/raw/c3_authored.jsonl` — **300 C3 training triples**, chat format, different contexts from the test set.

**These are synthetic, de-identified examples written from public reference tables. No patient records, names, identifiers, or real clinical details were used.**

## Public sources used to choose abbreviations and gold expansions

| Source | Used for | URL |
|---|---|---|
| M.I.C.E Labs, *Medical Abbreviations Used on Indian Wards: A Working List* (2026) | Ward shorthand: `c/o`, `h/o`, `k/c/o`, `PR`, `MS`, `PE`, `PT`, `OT`, `RA`, `ICD`, `DC`, `CA`, `BM`, `LAMA`, `DAMA`, `OT` | https://micelabs.in/medical-abbreviations-used-on-indian-wards-a-working-list/ |
| Medabha, *Prescription Abbreviations in India: Meanings and Safe Prescribing* (medically reviewed, 2026) | `OD`, `BD`, `TDS`, `QID/QDS`, `HS`, `SOS/PRN`, `STAT`, `Q4H`, `AC`, `PC`, `PO`, `IV`, `IM`, `SC` | https://medabha.com/tools/prescription-abbreviations |
| Vitels, *Medical abbreviations list with full forms* (Indian clinics) | Cross-check of 46 prescription abbreviations and Latin expansions | https://www.vitels.in/medical-abbreviations |
| ISMP, *List of Error-Prone Abbreviations, Symbols, and Dose Designations* (2021), via Medabha | Error-prone senses: `OD` = right eye, `HS` = half-strength, `QOD`, `U`, `IU` | https://www.ismp.org/system/files/resources/2021-02/Error%20Prone%20Abbreviations%202021_0.pdf |
| `semantichealth/medical_abbreviations` (HF, 857 rows) | General abbreviation → expansion reference only; **not** copied into our files | https://huggingface.co/datasets/semantichealth/medical_abbreviations |
| `ekacare/Eka-IndicMTEB` (CC BY-SA 4.0) | Evidence that Indian clinical shorthand/terms vary by language; **not** used as training data | https://huggingface.co/datasets/ekacare/Eka-IndicMTEB |
| `ekacare/indian_drug_mcqa` (MIT) | Checked for Indian drug naming conventions; **not** used | https://huggingface.co/datasets/ekacare/indian_drug_mcqa |

## Guarantees checked by the generator

- 100 test rows / 300 train rows.
- **46** test rows have a non-empty `trap` (brief requires ≥20 where the civilian reading is wrong).
- Every `abbr` occurs as a standalone token in its context.
- The `gold` expansion never appears in the context (no answer leakage).
- Zero exact overlap between test contexts and C3 contexts; different drug lists and sentence frames were used.
- Test file was generated and frozen **before** any C3 rows.

## Still required before use

A clinician should spot-check the gold labels (especially the ambiguous senses) and record the pass rate. Until then, treat the label notes as provisional. Do not use these files for clinical decisions — they exist only to measure abbreviation expansion.
