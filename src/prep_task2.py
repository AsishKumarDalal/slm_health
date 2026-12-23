"""MTSamples -> plain-language Task-2 pairs + C1 Task-1 triples (teacher distillation).

Input : data/raw/mtsamples/mtsamples.csv (HF harishnair04/mtsamples schema)
Teacher: model from ``teacher.model`` (fast default Qwen2.5-3B-Instruct;
         7B also supported for maximum-quality data generation)
Output: data/processed/task2/{train,valid,test}.jsonl (+ optional *_hi.jsonl)
        data/processed/task1/from_task2.jsonl   (C1 glossary harvest)
        data/gold_units.jsonl                   (omission metric; + _hi variant)
        data/processed/task2/c1_audit_sample.jsonl

Run: python -m src.prep_task2 --config configs/data_task2.yaml
     python -m src.prep_task2 --config configs/data_task2.yaml --dry-run   # CPU: counts only
     python -m src.prep_task2 --config configs/data_task2.yaml --limit 20  # smoke run

GPU required for the teacher. `--dry-run` never loads a model. Every accepted
row is appended to a .partial file, so a crash resumes instead of restarting.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from src.slm_health.data_utils import load_yaml, read_jsonl, write_json, write_jsonl
from src.slm_health.progress import doc_bar
from src.slm_health.prompts import TEACHER_TASK2_PROMPT, task2_messages
from src.slm_health.validators import dose_integrity

NOTE_BOILERPLATE = re.compile(
    r"NOTE:\s*These transcribed medical transcription sample reports.*?(?:\n|$)",
    re.IGNORECASE | re.DOTALL,
)
DOSE_UNIT = re.compile(
    r"\d+(?:\.\d+)?\s*(?:mg|mcg|µg|ug|g|ml|units?|tabs?|caps?|tablets?)", re.IGNORECASE
)


# --------------------------------------------------------------------------- #
# pure cleaning / filtering / segmentation
# --------------------------------------------------------------------------- #
def clean_transcription(text: str) -> str:
    text = NOTE_BOILERPLATE.sub(" ", text or "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def read_mtsamples(path: str | Path) -> tuple[list[dict], Counter]:
    """Rows as dicts with a stable ``mt_<n>`` id; drop empties + exact duplicates."""
    import csv

    rows: list[dict] = []
    dropped: Counter = Counter()
    seen: set[str] = set()
    with open(path, "r", encoding="utf-8", newline="") as fh:
        for i, raw in enumerate(csv.DictReader(fh)):
            transcription = clean_transcription(raw.get("transcription") or "")
            if len(transcription) < 40:
                dropped["empty_transcription"] += 1
                continue
            if transcription in seen:
                dropped["duplicate"] += 1
                continue
            seen.add(transcription)
            idx = raw.get("Unnamed: 0") or i
            rows.append({
                "id": f"mt_{idx}",
                "description": (raw.get("description") or "").strip(),
                "specialty": (raw.get("medical_specialty") or "").strip(),
                "sample_name": (raw.get("sample_name") or "").strip(),
                "transcription": transcription,
                "keywords": (raw.get("keywords") or "").strip(),
            })
    return rows, dropped


def is_instruction_bearing(text: str, require_any: Iterable[str],
                           dose_pattern: str | None = None) -> bool:
    low = text.lower()
    if any(k.lower() in low for k in require_any):
        return True
    return bool(dose_pattern and re.search(dose_pattern, text, re.IGNORECASE))


_BLOCK_SPLIT = re.compile(r"\n\s*\n|(?=^\s*(?:[A-Z][A-Z /&]{2,}|[0-9]+[.)])\s*[:\-])",
                          re.MULTILINE)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def segment_blocks(text: str, min_tokens: int = 50, max_tokens: int = 400) -> list[str]:
    """Split a note into 50-400 word instruction blocks (whitespace token proxy)."""
    blocks: list[str] = []
    for chunk in _BLOCK_SPLIT.split(text):
        words = chunk.split()
        if not words:
            continue
        if len(words) <= max_tokens:
            if len(words) >= min_tokens:
                blocks.append(chunk.strip())
            continue
        # too long: split into sentence-sized pieces, hard-splitting a single
        # sentence that alone exceeds max_tokens (no punctuation in some notes).
        pieces: list[str] = []
        for sent in _SENT_SPLIT.split(chunk):
            words_s = sent.split()
            if len(words_s) > max_tokens:
                pieces.extend(" ".join(words_s[i:i + max_tokens])
                              for i in range(0, len(words_s), max_tokens))
            elif words_s:
                pieces.append(sent.strip())

        buf: list[str] = []
        size = 0
        for piece in pieces:
            sw = len(piece.split())
            if size + sw > max_tokens and buf:
                blocks.append(" ".join(buf).strip())
                buf, size = [], 0
            buf.append(piece)
            size += sw
        if buf and size >= min_tokens:
            blocks.append(" ".join(buf).strip())
    return [b for b in blocks if 40 <= len(b) <= 3000]


# --------------------------------------------------------------------------- #
# teacher output parsing + validation
# --------------------------------------------------------------------------- #
def parse_teacher_output(reply: str) -> tuple[dict[str, str], str]:
    """Parse ``GLOSSARY: a = b`` + ``REWRITE: ...``; returns ({}, '') on failure."""
    text = (reply or "").strip()
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    match = re.search(r"REWRITE\s*:\s*(.*)$", text, re.IGNORECASE | re.DOTALL)
    if not match:
        return {}, ""
    rewrite = match.group(1).strip()
    glossary: dict[str, str] = {}
    gmatch = re.search(r"GLOSSARY\s*:\s*(.*?)(?=REWRITE\s*:)", text,
                       re.IGNORECASE | re.DOTALL)
    if gmatch:
        for line in gmatch.group(1).splitlines():
            line = line.strip().lstrip("-*• ").strip()
            if "=" not in line:
                continue
            abbr, expansion = line.split("=", 1)
            abbr, expansion = abbr.strip().strip('"'), expansion.strip().strip('"').rstrip(";,")
            if abbr and expansion and len(abbr) <= 20:
                glossary[abbr] = expansion
    return glossary, rewrite


def _abbr_in(text: str, abbr: str) -> bool:
    return bool(re.search(rf"(?<![\w/]){re.escape(abbr)}(?![\w/])", text, re.IGNORECASE))


def build_c1_triples(block_id: str, source: str,
                     glossary: dict[str, str]) -> list[dict]:
    """C1 channel: glossary lines become Task-1 (context, abbr, gold) triples."""
    triples: list[dict] = []
    for abbr, expansion in glossary.items():
        if not _abbr_in(source, abbr):
            continue
        if expansion.lower() in source.lower():  # answer leakage
            continue
        slug = re.sub(r"[^a-z0-9]+", "_", abbr.lower()).strip("_")
        triples.append({
            "id": f"c1_{block_id}_{slug}",
            "task": "task1",
            "src": "task2_glossary",
            "input": source,
            "abbr": abbr,
            "gold": expansion,
        })
    return triples


RED_FLAG_TERMS = (
    "chest pain", "shortness of breath", "difficulty breathing", "fever",
    "bleeding", "severe bleeding", "seizure", "unconscious", "overdose",
    "suicidal", "anaphylaxis", "worse", "emergency", "immediately",
)
FOLLOW_RE = re.compile(
    r"\b(?:follow[- ]?up|review|come back|r/v)\b[^.;\n]{0,40}",
    re.IGNORECASE)
TIME_RE = re.compile(
    r"\b(?:in|within|after)\s+\d+\s+(?:days?|weeks?|months?)\b",
    re.IGNORECASE)


def extract_content_units(source: str) -> list[dict]:
    """Atomic gold units so paraphrase does not look like omission.

    Dose tokens and warning terms are language-stable; follow-up timing is kept
    as its time expression (``in 2 weeks``) rather than the whole sentence. This
    is what ``metrics.unit_present`` can actually verify in a rewrite.
    """
    units: list[dict] = []
    seen: set[tuple[str, str]] = set()

    def add(kind: str, value: str, critical: bool) -> None:
        value = value.strip(" ,;")
        if not value or (kind, value) in seen:
            return
        seen.add((kind, value))
        units.append({"type": kind, "value": value, "critical": critical})

    for sent in re.split(r"(?<=[.!?])\s+|\n+", source):
        sent = sent.strip()
        if not sent:
            continue
        low = sent.lower()
        for match in DOSE_UNIT.finditer(sent):
            add("dose", match.group(0).lower(), False)
        for match in FOLLOW_RE.finditer(sent):
            timing = TIME_RE.search(match.group(0))
            if timing:
                add("follow_up", timing.group(0).lower(), False)
            else:
                add("follow_up", "follow up", False)
        for term in RED_FLAG_TERMS:
            if term in low:
                add("red_flag", term, True)
    return units


# --------------------------------------------------------------------------- #
# partial store (crash-resumable teacher loop)
# --------------------------------------------------------------------------- #
class PartialStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rows: list[dict] = read_jsonl(self.path) if self.path.exists() else []
        self.done = {row["id"] for row in self.rows}

    def add(self, row: dict) -> None:
        if row["id"] in self.done:
            return
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.rows.append(row)
        self.done.add(row["id"])

    def archive(self, tag: str) -> str | None:
        """Move the partial file aside (e.g. the teacher model changed)."""
        if not self.path.exists() or not self.rows:
            return None
        target = self.path.with_name(
            f"{self.path.stem}.{tag}.bak{self.path.suffix}")
        self.path.replace(target)
        self.rows, self.done = [], set()
        return str(target)


# --------------------------------------------------------------------------- #
# GPU: teacher + translator
# --------------------------------------------------------------------------- #
_TEACHER_CACHE: dict[tuple[str, bool, str], tuple] = {}


def _release_cuda() -> None:
    """Drop cached CUDA blocks after a model goes out of scope."""
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:  # CPU-only dev box
        pass


def _load_teacher(model_name: str, load_in_4bit: bool, device: str | int = "auto"):
    """Load the teacher once; retries reuse the same weights (not 1 load each).

    ``device`` accepts ``"auto"`` (spread over the visible GPUs) or a GPU index
    such as ``0`` (one card; faster than pipeline-splitting a small model).
    """
    device_map = {"": int(device)} if isinstance(device, int) else device
    key = (model_name, load_in_4bit, str(device_map))
    if key not in _TEACHER_CACHE:
        from src.slm_health.models import load_model, load_tokenizer

        tok = load_tokenizer(model_name)
        tok.padding_side = "left"
        model = load_model(model_name, load_in_4bit=load_in_4bit, compute="fp16",
                           device_map=device_map)
        _TEACHER_CACHE[key] = (tok, model)
    return _TEACHER_CACHE[key]


def release_teacher() -> None:
    """Free the teacher (and any cached CUDA blocks) before the next phase."""
    _TEACHER_CACHE.clear()
    _release_cuda()


def budget_capacity(done: int, elapsed_s: float, max_hours: float,
                    safety: float = 0.9) -> int:
    """Blocks that fit in ``max_hours`` at the measured ``done / elapsed_s`` rate."""
    if done <= 0 or elapsed_s <= 0 or max_hours <= 0:
        return 0
    rate = done / elapsed_s
    return max(done, int(rate * max_hours * 3600.0 * safety))


def _generate_batch(batch: list[str], tok, model, max_new: int,
                    temperature: float) -> list[str]:
    import torch

    chats = [tok.apply_chat_template(
        [{"role": "user", "content": p}], tokenize=False,
        add_generation_prompt=True) for p in batch]
    enc = tok(chats, return_tensors="pt", padding=True, truncation=True,
              max_length=2048).to(model.device)
    with torch.inference_mode():
        out = model.generate(
            **enc, max_new_tokens=max_new, do_sample=temperature > 0,
            temperature=max(temperature, 1e-5), top_p=0.9,
            pad_token_id=tok.pad_token_id,
        )
    gen = out[:, enc["input_ids"].shape[1]:]
    return tok.batch_decode(gen, skip_special_tokens=True)


def run_teacher(prompts: list[str], cfg: dict,
                desc: str = "teacher") -> list[str]:
    """Batch-generate with the named open-weight teacher (GPU only).

    Uses the shared ``doc_bar`` (notebook-safe IPython display bar) so the same
    bar renders as a widget in a notebook and as plain text in a terminal. The
    bar counts *blocks*, not batches, which matches the unit shown by the other
    data phases.

    Batches that OOM on a T4 are split in half and retried, so a large
    ``teacher.batch_size`` is safe (it only costs a few extra prefill passes).
    """
    import torch

    tcfg = cfg.get("teacher", {})
    model_name = tcfg.get("model", "Qwen/Qwen2.5-7B-Instruct")
    load_in_4bit = bool(tcfg.get("load_in_4bit", True))
    device = tcfg.get("device", "auto")
    batch_size = max(1, int(tcfg.get("batch_size", 4)))
    max_new = int(tcfg.get("max_new_tokens", 512))
    temperature = float(tcfg.get("temperature", 0.2))

    if not prompts:
        return []
    n_batches = math.ceil(len(prompts) / batch_size)
    print(f"[task2] {desc}: {len(prompts)} blocks in {n_batches} batches "
          f"(batch={batch_size}, max_new_tokens={max_new}, "
          f"4bit={load_in_4bit}, device={device})", flush=True)
    tok, model = _load_teacher(model_name, load_in_4bit, device)

    replies: list[str | None] = [None] * len(prompts)
    queue = [(start, min(start + batch_size, len(prompts)))
             for start in range(0, len(prompts), batch_size)]
    bar = doc_bar(total=len(prompts), desc=desc, unit=" block", unit_scale=True)
    ooms = 0
    try:
        while queue:
            start, end = queue.pop(0)
            try:
                outs = _generate_batch(prompts[start:end], tok, model,
                                       max_new, temperature)
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower() or end - start <= 1:
                    raise
                torch.cuda.empty_cache()
                ooms += 1
                mid = (start + end) // 2
                queue[:0] = [(start, mid), (mid, end)]
                print(f"[task2] {desc}: OOM on a {end - start}-block batch — "
                      f"splitting into {mid - start}+{end - mid}", flush=True)
                continue
            replies[start:end] = outs
            bar.update(end - start)
    finally:
        bar.close()
    if ooms:
        print(f"[task2] {desc}: recovered from {ooms} OOM split(s)")
    return [reply if reply is not None else "" for reply in replies]


def translate_to_hindi(texts: list[str], cfg: dict) -> list[str]:
    """IndicTrans2 EN->HI (GPU only). Returns [] if the model cannot be loaded.

    Loads the translator once per call; callers batch all splits into one call.
    Uses IndicProcessor when installed (recommended by AI4Bharat) and otherwise
    falls back to direct tokenizer/model calls.
    """
    from src.slm_health.compat import disable_broken_torchvision

    disable_broken_torchvision()
    tok = model = processor = None
    try:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        tcfg = cfg.get("translator", {})
        model_name = tcfg.get("model", "ai4bharat/indictrans2-en-indic-dist-200M")
        target_lang = tcfg.get("target_lang", "hin_Deva")
        tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name, trust_remote_code=True).to(
                "cuda" if torch.cuda.is_available() else "cpu")
        processor = None
        try:
            from IndicTransToolkit import IndicProcessor

            processor = IndicProcessor(inference=True)
        except ImportError:
            pass

        out: list[str] = []
        bar = doc_bar(total=len(texts), desc="translate hi", unit=" text")
        try:
            for start in range(0, len(texts), 8):
                batch = [t for t in texts[start:start + 8]]
                if processor is not None:
                    batch = processor.preprocess_batch(batch, src_lang="eng_Latn",
                                                       tgt_lang=target_lang)
                enc_kwargs = {"return_tensors": "pt", "padding": True,
                              "truncation": True, "max_length": 512}
                try:
                    enc = tok(batch, src_lang="eng_Latn", tgt_lang=target_lang,
                              **enc_kwargs)
                except TypeError:
                    enc = tok(batch, **enc_kwargs)
                enc = enc.to(model.device)
                with torch.inference_mode():
                    gen = model.generate(**enc, max_length=512, num_beams=5)
                decoded = tok.batch_decode(gen, skip_special_tokens=True)
                if processor is not None:
                    decoded = processor.postprocess_batch(decoded, lang=target_lang)
                out.extend(decoded)
                bar.update(len(batch))
        finally:
            bar.close()
        return out
    except Exception as exc:  # pragma: no cover - GPU box only
        print(f"[task2] WARNING: translation skipped ({type(exc).__name__}: {exc})")
        return []
    finally:
        # The translator is not needed after this call; hand its VRAM back.
        del tok, model, processor
        _release_cuda()


# --------------------------------------------------------------------------- #
# splits + audit
# --------------------------------------------------------------------------- #
def split_train_valid(rows: list[dict], valid_frac: float = 0.05) -> tuple[list[dict], list[dict]]:
    train, valid, _ = split_train_valid_test(rows, valid_frac, 0.0)
    return train, valid


def split_train_valid_test(rows: list[dict], valid_frac: float = 0.05,
                           test_frac: float = 0.05) -> tuple[list[dict], list[dict], list[dict]]:
    """Deterministic 90/5/5 split by id hash (stable across reruns)."""
    valid_cut = round(valid_frac * 100)
    test_cut = round((valid_frac + test_frac) * 100)
    splits: tuple[list[dict], list[dict], list[dict]] = ([], [], [])
    for row in rows:
        bucket = int(hashlib.sha256(row["id"].encode()).hexdigest(), 16) % 100
        if bucket < valid_cut:
            splits[1].append(row)
        elif bucket < test_cut:
            splits[2].append(row)
        else:
            splits[0].append(row)
    return splits


def mark_audit(rows: list[dict], fraction: float, seed: int = 42) -> list[dict]:
    """Mark a stratified ~fraction sample as audit:pending; return those rows."""
    rng = random.Random(seed)
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row.get("specialty", "")].append(row)
    audit: list[dict] = []
    for bucket in groups.values():
        take = max(1, math.ceil(len(bucket) * fraction)) if bucket else 0
        for row in rng.sample(bucket, min(take, len(bucket))):
            row["audit"] = "pending"
            audit.append(row)
    return audit


def _persist_replies(jobs: list[dict], prompts: list[str], replies: list[str],
                     config: dict, rejected: Counter, partial: PartialStore,
                     retry: bool = True) -> tuple[int, int]:
    """Accept one batch of teacher replies, persist rows, batch-retry rejects.

    Returns ``(accepted_rows, rejected_rows)``. Every accepted row is written to
    the ``.partial`` store immediately, so a budget stop/crash is resumable.
    """
    retry_jobs: list[tuple[dict, str]] = []
    accepted = 0
    for block, prompt, reply in zip(jobs, prompts, replies):
        row, c1_rows, units = _accept(block, reply, config, rejected)
        if row is None:
            # Any rejected reply (parse/dose/too-short) gets exactly one retry.
            retry_jobs.append((block, prompt))
            continue
        row["_c1"] = c1_rows
        row["_units"] = units
        partial.add(row)
        accepted += 1

    if retry and retry_jobs:
        # One batched second pass instead of a generate() call per rejection.
        retry_replies = run_teacher([prompt for _, prompt in retry_jobs], config,
                                    desc="teacher retry")
        for (block, _prompt), reply in zip(retry_jobs, retry_replies):
            row, c1_rows, units = _accept(block, reply, config, rejected)
            if row is None:
                continue
            row["_c1"] = c1_rows
            row["_units"] = units
            partial.add(row)
            accepted += 1
    return accepted, len(retry_jobs)


# --------------------------------------------------------------------------- #
# build
# --------------------------------------------------------------------------- #
def build(config: dict, limit: int | None = None, dry_run: bool = False,
          no_translate: bool = False) -> dict:
    paths = config["paths"]
    filt = config.get("filters", {})
    seed = int(config.get("seed", 42))

    rows, dropped = read_mtsamples(paths["raw"])
    blocks: list[dict] = []
    for row in rows:
        if not is_instruction_bearing(row["transcription"], filt.get("require_any", []),
                                      filt.get("dose_pattern")):
            dropped["not_instruction_bearing"] += 1
            continue
        for j, block in enumerate(segment_blocks(
                row["transcription"],
                int(filt.get("min_block_tokens", 50)),
                int(filt.get("max_block_tokens", 400)))):
            blocks.append({
                "id": f"{row['id']}_b{j}",
                "text": block,
                "specialty": row["specialty"],
            })
    if limit:
        blocks = blocks[:limit]
    assert blocks, "no instruction blocks found — check the MTSamples columns/filters"
    print(f"[task2] {len(rows)} notes -> {len(blocks)} blocks "
          f"({dict(dropped)})")

    stats = {"raw_rows": len(rows), "dropped": dict(dropped),
             "instruction_notes": len(rows) - dropped.get("not_instruction_bearing", 0),
             "blocks": len(blocks)}
    if dry_run:
        print("[task2] --dry-run: no model loaded, no files written")
        return stats

    partial = PartialStore(Path(paths["out_dir"]) / ".partial" / "train.jsonl")
    model_name = str(config.get("teacher", {}).get("model", ""))
    if partial.rows and model_name:
        old_models = {str(row.get("teacher", "")) for row in partial.rows}
        if old_models != {model_name}:
            tag = re.sub(r"[^a-z0-9]+", "_",
                         "_".join(sorted(old_models))).strip("_")[:40] or "old"
            moved = partial.archive(tag)
            print(f"[task2] teacher changed {sorted(old_models)} → {model_name}; "
                  f"archived previous partial rows to {moved}", flush=True)
    todo = [b for b in blocks if b["id"] not in partial.done]
    print(f"[task2] resuming: {len(blocks) - len(todo)} blocks already done, {len(todo)} to go")

    rejected = Counter()
    budget = config.get("budget", {}) or {}
    max_hours = float(budget.get("max_hours", 0) or 0)
    calib_n = int(budget.get("calibrate_blocks", 0) or 0)
    safety = float(budget.get("safety", 0.9))
    budget_stats: dict = {"max_hours": max_hours,
                          "calibrate_blocks": calib_n,
                          "done_before": len(blocks) - len(todo)}

    if todo:
        prompts = [TEACHER_TASK2_PROMPT + "\n\nSOURCE:\n" + b["text"] for b in todo]
        start_idx = 0
        # 1) Calibration: measure the real blocks/s on a small sample, then cap
        #    the run to what fits in `budget.max_hours`. A later run resumes the
        #    deferred blocks from the .partial store.
        if max_hours > 0 and calib_n and len(todo) > calib_n:
            t0 = time.monotonic()
            replies = run_teacher(prompts[:calib_n], config,
                                  desc="teacher calibrate")
            _persist_replies(todo[:calib_n], prompts[:calib_n], replies,
                             config, rejected, partial)
            elapsed = max(time.monotonic() - t0, 1e-9)
            rate = calib_n / elapsed
            capacity = budget_capacity(calib_n, elapsed, max_hours, safety)
            planned = min(len(todo), capacity)
            start_idx = calib_n
            print(f"[task2] calibration: {calib_n} blocks in {elapsed:.1f}s "
                  f"= {rate:.2f} blocks/s; {max_hours:.1f}h budget fits "
                  f"~{capacity} blocks (safety {safety:.2f})", flush=True)
            if planned < len(todo):
                print(f"[task2] budget cap: processing {planned} of {len(todo)} "
                      f"blocks; {len(todo) - planned} deferred to a later run",
                      flush=True)
            budget_stats.update({
                "calibrated_blocks": calib_n,
                "calibration_seconds": round(elapsed, 1),
                "blocks_per_second": round(rate, 3),
                "capacity": capacity,
                "planned": planned,
                "deferred": len(todo) - planned,
            })
            todo = todo[:planned]
            prompts = prompts[:planned]

        # 2) Main pass for everything the budget allows.
        if start_idx < len(todo):
            replies = run_teacher(prompts[start_idx:], config, desc="teacher")
            _persist_replies(todo[start_idx:], prompts[start_idx:], replies,
                             config, rejected, partial)
        budget_stats["processed"] = len(todo)

    accepted = partial.rows
    assert accepted, "teacher produced no accepted pairs — inspect the rejected counts"

    # strip helper fields before writing
    c1_all: list[dict] = []
    units_all: list[dict] = []
    clean: list[dict] = []
    for row in accepted:
        c1_all.extend(row.pop("_c1", []))
        units = row.pop("_units", [])
        if units:
            units_all.append({"id": row["id"], "units": units})
        clean.append(row)

    train, valid, test = split_train_valid_test(clean, valid_frac=0.05)
    audit = mark_audit(train + valid, float(config.get("audit", {}).get("fraction", 0.10)), seed)

    out_dir = Path(paths["out_dir"])
    write_jsonl(train, out_dir / "train.jsonl")
    write_jsonl(valid, out_dir / "valid.jsonl")
    write_jsonl(test, out_dir / "test.jsonl")
    write_jsonl(c1_all, Path(paths["task1_dir"]) / "from_task2.jsonl")
    write_jsonl(units_all, paths["gold_units"])
    write_jsonl(audit, out_dir / "c1_audit_sample.jsonl")

    if config.get("translator", {}).get("enabled", True) and not no_translate:
        # ONE translator load for every split + gold unit (loading it 4x is brutal).
        splits = {"train": train, "valid": valid, "test": test}
        all_texts: list[str] = []
        spans: dict[str, tuple[int, int]] = {}
        for split_name, split_rows_ in splits.items():
            if not split_rows_:
                spans[split_name] = (0, 0)
                continue
            texts = ([row["source"] for row in split_rows_] +
                     [row["messages"][-1]["content"] for row in split_rows_])
            spans[split_name] = (len(all_texts), len(split_rows_))
            all_texts.extend(texts)
        unit_values = list(dict.fromkeys(
            u["value"] for row in units_all for u in row.get("units", [])))
        unit_start = len(all_texts)
        all_texts.extend(unit_values)

        translated = translate_to_hindi(all_texts, config)
        if translated and len(translated) == len(all_texts):
            for split_name, (start, n) in spans.items():
                if not n:
                    continue
                hi_rows = []
                for i, row in enumerate(splits[split_name]):
                    hi_answer = translated[start + n + i]
                    # Translation may not change a dose; gate against the ORIGINAL
                    # English source as well as the translated source.
                    if not dose_integrity(row["source"], hi_answer)["ok"]:
                        continue
                    hi_messages = task2_messages(translated[start + i])
                    hi_messages.append({"role": "assistant", "content": hi_answer})
                    hi_rows.append({
                        "id": row["id"] + "_hi", "task": "task2", "lang": "hi",
                        "messages": hi_messages, "source": translated[start + i],
                        "teacher": config.get("teacher", {}).get("model", ""),
                    })
                write_jsonl(hi_rows, out_dir / f"{split_name}_hi.jsonl")
                stats[f"hi_{split_name}"] = len(hi_rows)
            if unit_values:
                value_map = dict(zip(unit_values, translated[unit_start:]))
                hi_units = [
                    {"id": row["id"] + "_hi",
                     "units": [{**u, "value": value_map.get(u["value"], u["value"])}
                               for u in row.get("units", [])]}
                    for row in units_all if row.get("units")
                ]
                write_jsonl(hi_units,
                            Path(paths["gold_units"]).with_name("gold_units_hi.jsonl"))
                stats["gold_unit_rows_hi"] = len(hi_units)

    stats.update({
        "accepted": len(clean), "train": len(train), "valid": len(valid),
        "test": len(test),
        "audit": len(audit), "rejected": dict(rejected),
        "c1_triples": len(c1_all), "gold_unit_rows": len(units_all),
    })
    if budget_stats:
        stats["budget"] = budget_stats
    write_json(out_dir / "stats.json", stats)
    release_teacher()
    print(f"[task2] accepted={len(clean)} train={len(train)} valid={len(valid)} "
          f"c1={len(c1_all)} rejected={dict(rejected)}")
    return stats


def _accept(block: dict, reply: str, config: dict,
            rejected: Counter) -> tuple[dict | None, list[dict], list[dict]]:
    glossary, rewrite = parse_teacher_output(reply)
    if not rewrite:
        rejected["parse_failure"] += 1
        return None, [], []
    gate = dose_integrity(block["text"], rewrite)
    if not gate["ok"]:
        rejected["dose_integrity"] += 1
        return None, [], []
    if len(rewrite) < 20:
        rejected["too_short"] += 1
        return None, [], []

    messages = task2_messages(block["text"])
    messages.append({"role": "assistant", "content": rewrite})
    task2_row = {
        "id": block["id"],
        "task": "task2",
        "lang": "en",
        "messages": messages,
        "source": block["text"],
        "specialty": block["specialty"],
        "glossary": glossary,
        "teacher": config.get("teacher", {}).get("model", "Qwen/Qwen2.5-7B-Instruct"),
    }
    return task2_row, build_c1_triples(block["id"], block["text"], glossary), \
        extract_content_units(block["text"])


def _ensure_mtsamples(cfg: dict) -> None:
    """Download MTSamples on first direct CLI use (pipeline does this too)."""
    target = Path(cfg["paths"]["raw"])
    if target.exists() and target.stat().st_size > 0:
        return
    from src.download_data import MTSAMPLES, download_mtsamples

    print(f"[task2] MTSamples missing at {target} — downloading from "
          f"{MTSAMPLES['url']}", flush=True)
    download_mtsamples(target.parent.parent, out_dir=target.parent)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MTSamples -> Task-2 pairs")
    parser.add_argument("--config", default="configs/data_task2.yaml")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true",
                        help="CPU: print counts and exit without loading a model")
    parser.add_argument("--no-translate", action="store_true")
    args = parser.parse_args(argv)
    config = load_yaml(args.config)
    try:
        if not args.dry_run:
            _ensure_mtsamples(config)
        build(config, limit=args.limit, dry_run=args.dry_run,
              no_translate=args.no_translate)
    finally:
        release_teacher()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
