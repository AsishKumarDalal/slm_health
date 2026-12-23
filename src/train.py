"""QLoRA SFT — ONE multi-task adapter (Task 1 + Task 2), auto 2×T4.

Input : configs/train_qlora.yaml
        data/processed/task1/train.jsonl (final mix)
        data/processed/task2/train.jsonl
Output: adapters/slm-health/ (LoRA, ~40 MB), runs/ft/hour_*/ (hourly snapshots),
        merged_model/ (final fp16 merge), results/train_log.json

Run: python -m src.train --config configs/train_qlora.yaml
     python -m src.train --config configs/train_qlora.yaml --no-hf

Loss is on assistant tokens only. Train/val/test losses are all recorded; test is
evaluated exactly once, after training, and never used for checkpoint selection.
Both T4s are used automatically (auto-DDP). Hourly pushes upload the adapter;
the full fp16 merge happens once at the end (bandwidth: measure, don't assume).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

from src.slm_health.data_utils import (
    load_yaml, read_jsonl, safe_num_workers, write_json,
)
from src.slm_health.distributed import local_rank, run_on_all_gpus, visible_gpu_count
from src.slm_health.models import (
    load_model, load_tokenizer, merge_adapter_to_fp16, resolve_base_model,
)
from src.slm_health.push import preflight_hf, push_folder
from src.slm_health.training import (
    adjusted_grad_accum, effective_batch, library_versions, make_hour_callback,
    make_progress_callback, warmup_steps_for,
)


# --------------------------------------------------------------------------- #
# pure helpers (CPU-tested)
# --------------------------------------------------------------------------- #
def encode_chat_example(messages: list[dict], tokenizer, max_length: int = 2048) -> dict:
    """Tokenize a chat row and mask the prompt: loss on the assistant turn only."""
    if not messages or messages[-1].get("role") != "assistant":
        raise ValueError("row must end with an assistant message")
    prompt_text = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True)
    eos = tokenizer.eos_token or ""
    full_text = prompt_text + messages[-1]["content"] + eos

    enc = tokenizer(full_text, truncation=True, max_length=max_length,
                    add_special_tokens=False)
    penc = tokenizer(prompt_text, truncation=True, max_length=max_length,
                     add_special_tokens=False)
    ids = list(enc["input_ids"])
    prompt_len = min(len(penc["input_ids"]), len(ids))
    if prompt_len >= len(ids):
        raise ValueError("no answer tokens left after truncation — raise max_length")
    labels = [-100] * prompt_len + ids[prompt_len:]
    return {"input_ids": ids, "labels": labels,
            "attention_mask": [1] * len(ids)}


def row_tokens(row: dict, encode_fn) -> int:
    return int(encode_fn(row))


def trim_to_budget(rows: list[dict], costs: list[int], budget: int) -> tuple[list[dict], int]:
    """Greedily keep whole rows until the token budget is reached."""
    chosen, total = [], 0
    for row, cost in zip(rows, costs):
        if chosen and total + cost > budget:
            continue
        chosen.append(row)
        total += cost
    return chosen, total


def mix_by_token_share(task1: list[dict], task2: list[dict], share: float,
                       cost_fn, seed: int = 42) -> tuple[list[dict], dict]:
    """Trim the larger task so each side is ~``share`` of the training tokens."""
    rng = random.Random(seed)
    t1, t2 = list(task1), list(task2)
    rng.shuffle(t1)
    rng.shuffle(t2)
    c1 = [cost_fn(r) for r in t1]
    c2 = [cost_fn(r) for r in t2]
    sum1, sum2 = sum(c1), sum(c2)
    total = sum1 + sum2
    target1 = share * total

    # Trim the *larger* side down to the smaller side's actual budget. Using
    # ``share * total`` here is wrong when the smaller side cannot grow (e.g. a
    # tiny smoke corpus): it leaves the mix at 30/70 instead of ~50/50.
    if sum1 > target1:
        target1 = (sum2 * share / (1.0 - share)) if share < 1 else sum1
        t1, sum1 = trim_to_budget(t1, c1, int(target1))
    else:
        target2 = (sum1 * (1.0 - share) / share) if share > 0 else sum2
        t2, sum2 = trim_to_budget(t2, c2, int(target2))

    rows = t1 + t2
    rng.shuffle(rows)
    actual = sum1 / (sum1 + sum2) if (sum1 + sum2) else 0.0
    return rows, {
        "task1_rows": len(t1), "task2_rows": len(t2),
        "task1_tokens": sum1, "task2_tokens": sum2,
        "actual_token_share": actual, "target_token_share": share,
    }


def train_log_payload(**kw) -> dict:
    keys = [
        "train_loss", "val_loss", "test_loss", "val_loss_task1", "val_loss_task2",
        "test_loss_task1", "test_loss_task2", "epochs", "steps", "effective_batch",
        "n_gpus", "peak_vram_gb", "tokens_per_sec", "clean_repo", "hf_repos",
        "hours_trained", "push_seconds", "base_model",
    ]
    payload = {k: kw.get(k) for k in keys}
    payload["mix"] = kw.get("mix", {})
    payload["library_versions"] = kw.get("library_versions", {})
    return payload


def _dataset(rows: list[dict], tok, max_length: int):
    from datasets import Dataset

    examples = [encode_chat_example(r["messages"], tok, max_length) for r in rows]
    return Dataset.from_list(examples)


# --------------------------------------------------------------------------- #
# GPU training
# --------------------------------------------------------------------------- #
def train(cfg: dict, api=None, no_hf: bool = False) -> dict:
    from src.slm_health.compat import disable_broken_torchvision

    disable_broken_torchvision()
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments

    tcfg = cfg.get("training", {})
    lcfg = cfg.get("lora", {})
    pcfg = cfg.get("pipeline", {})
    base_name = resolve_base_model(cfg)
    seed = int(tcfg.get("seed", 42))
    n_gpus = max(1, visible_gpu_count())
    per_device = int(tcfg.get("per_device_batch", 2))
    per_device_eval = int(tcfg.get("per_device_eval_batch", 1))
    grad_accum = adjusted_grad_accum(int(tcfg.get("grad_accum", 4)), n_gpus)
    max_hours = float(pcfg.get("max_hours", 11.0))
    push_every = float(pcfg.get("push_every_hours", 1))
    clean_repo = bool(pcfg.get("clean_repo", True))
    max_length = int(tcfg.get("max_length", 2048))
    runs_dir = Path("runs/ft")
    runs_dir.mkdir(parents=True, exist_ok=True)

    tok = load_tokenizer(base_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    task1 = read_jsonl(cfg["data"]["task1"])
    task2 = read_jsonl(cfg["data"]["task2"])
    assert task1 and task2, "task1/task2 training files are empty — run the data phases"
    cost_fn = lambda row: len(tok(" ".join(m["content"] for m in row["messages"]),
                                 add_special_tokens=False)["input_ids"])
    mixed, mix_stats = mix_by_token_share(
        task1, task2, float(cfg["data"].get("task1_token_share", 0.5)),
        cost_fn, seed)

    ds_train = _dataset(mixed, tok, max_length)
    val1 = _dataset(read_jsonl(cfg["data"]["task1_val"]), tok, max_length)
    val2 = _dataset(read_jsonl(cfg["data"]["task2_val"]), tok, max_length)
    # Periodic val is for checkpoint comparison; a few hundred rows is enough.
    eval_max_rows = int(tcfg.get("eval_max_rows", 512))
    if eval_max_rows > 0:
        val1 = val1.select(range(min(len(val1), eval_max_rows)))
        val2 = val2.select(range(min(len(val2), eval_max_rows)))
    test1 = _dataset(read_jsonl(cfg["data"]["task1_test"]), tok, max_length)
    test2 = _dataset(read_jsonl(cfg["data"]["task2_test"]), tok, max_length)

    qcfg = cfg.get("quantization", {})
    # DDP: every worker must own exactly one GPU. ``device_map="auto"`` would
    # let each worker claim both T4s and double-allocate VRAM.
    device_map = {"": local_rank()} if torch.cuda.is_available() else None
    model = load_model(
        base_name, load_in_4bit=bool(qcfg.get("load_in_4bit", True)),
        quant_type=str(qcfg.get("quant_type", "nf4")),
        double_quant=bool(qcfg.get("double_quant", True)),
        compute=str(qcfg.get("compute", "fp16")), device_map=device_map)
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(
        r=int(lcfg.get("r", 16)), lora_alpha=int(lcfg.get("alpha", 32)),
        lora_dropout=float(lcfg.get("dropout", 0.05)),
        target_modules=lcfg.get("target_modules", "all-linear"),
        bias="none", task_type="CAUSAL_LM",
    ))
    model.print_trainable_parameters()

    pushes: list[str] = []
    push_seconds: list[float] = []
    start = time.monotonic()

    def on_push(step: int, metrics: dict) -> None:
        ckpt = runs_dir / f"hour_{len(pushes) + 1:02d}"
        model.save_pretrained(str(ckpt))
        write_json(ckpt / "losses.json", {
            "step": step, "train": metrics.get("loss"),
            "val": metrics.get("eval_loss"),
        })
        pushes.append(ckpt.name)
        print(f"[sft] saved {ckpt}")
        repo = pcfg.get("HF_REPO_ADAPTERS")
        if api is not None and repo:
            t0 = time.monotonic()
            push_folder(str(ckpt), repo, api=api)
            push_seconds.append(round(time.monotonic() - t0, 1))

    warmup_steps = warmup_steps_for(
        len(ds_train), per_device, grad_accum, n_gpus,
        float(tcfg.get("epochs", 2)), float(tcfg.get("warmup_ratio", 0.03)))
    args_kwargs = dict(
        output_dir=str(runs_dir),
        num_train_epochs=float(tcfg.get("epochs", 2)),
        per_device_train_batch_size=per_device,
        # Eval defaults to 8 in Transformers, which OOMs a T4: 8 x 2048 tokens x
        # 152k vocab fp32 logits is ~10 GiB on top of the 4-bit training model.
        per_device_eval_batch_size=per_device_eval,
        eval_accumulation_steps=int(tcfg.get("eval_accumulation_steps", 1)),
        prediction_loss_only=True,
        gradient_accumulation_steps=grad_accum,
        learning_rate=float(tcfg.get("lr", 2e-4)),
        lr_scheduler_type=tcfg.get("scheduler", "cosine"),
        warmup_steps=warmup_steps,
        eval_steps=int(tcfg.get("eval_steps", 100)),
        logging_steps=int(tcfg.get("logging_steps", 10)),
        save_strategy="no",
        fp16=torch.cuda.is_available(),
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        report_to=[],
        remove_unused_columns=False,
        dataloader_num_workers=safe_num_workers(),
        ddp_find_unused_parameters=False,
        # tqdm's Trainer bar breaks in the notebook; our callback draws the one
        # step-based bar (step/total_steps) on rank 0 with slm_health.progress.
        disable_tqdm=True,
        seed=seed,
    )
    try:  # transformers renamed evaluation_strategy -> eval_strategy
        args = TrainingArguments(**args_kwargs, eval_strategy="steps")
    except TypeError:
        args = TrainingArguments(**args_kwargs, evaluation_strategy="steps")
    trainer = Trainer(
        model=model, args=args, train_dataset=ds_train, eval_dataset=val1,
        data_collator=DataCollatorForSeq2Seq(tok, padding=True),
        callbacks=[make_hour_callback(max_hours, push_every, on_push),
                   make_progress_callback("sft")],
    )
    trainer.train()
    hours = (time.monotonic() - start) / 3600.0
    peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0

    # Validation first (checkpoint choice), test exactly once afterwards.
    val1_m = trainer.evaluate(eval_dataset=val1, metric_key_prefix="task1")
    val2_m = trainer.evaluate(eval_dataset=val2, metric_key_prefix="task2")
    test1_m = trainer.evaluate(eval_dataset=test1, metric_key_prefix="task1")
    test2_m = trainer.evaluate(eval_dataset=test2, metric_key_prefix="task2")

    output = cfg.get("output", "adapters/slm-health")
    if trainer.is_world_process_zero():
        model.save_pretrained(output)
        merge_adapter_to_fp16(base_name, output, "merged_model")
        if api is not None and pcfg.get("HF_REPO_model"):
            push_folder("merged_model", pcfg["HF_REPO_model"])

    train_loss = next((h.get("loss") for h in reversed(trainer.state.log_history)
                       if "loss" in h), None)
    # ``metric_key_prefix="task1"`` yields ``task1_loss`` (not ``task1_eval_loss``).
    val1_loss = val1_m.get("task1_loss")
    val2_loss = val2_m.get("task2_loss")
    val_loss = ((val1_loss or 0) + (val2_loss or 0)) / 2 if (val1_loss or val2_loss) else None
    test1_loss = test1_m.get("task1_loss")
    test2_loss = test2_m.get("task2_loss")
    test_loss = ((test1_loss or 0) + (test2_loss or 0)) / 2 if (test1_loss or test2_loss) else None
    total_train_tokens = sum(len(row["input_ids"]) for row in ds_train)
    tokens_per_sec = (total_train_tokens * float(tcfg.get("epochs", 2)) /
                      max(1.0, hours * 3600))
    payload = train_log_payload(
        train_loss=train_loss, val_loss=val_loss, test_loss=test_loss,
        val_loss_task1=val1_loss, val_loss_task2=val2_loss,
        test_loss_task1=test1_loss, test_loss_task2=test2_loss,
        epochs=float(tcfg.get("epochs", 2)), steps=int(trainer.state.global_step),
        effective_batch=effective_batch(per_device, int(tcfg.get("grad_accum", 4)), n_gpus),
        n_gpus=n_gpus, peak_vram_gb=peak, tokens_per_sec=tokens_per_sec,
        clean_repo=clean_repo,
        hf_repos=[r for r in (pcfg.get("HF_REPO_model"), pcfg.get("HF_REPO_ADAPTERS"))
                  if r] if api else [],
        mix=mix_stats, library_versions=library_versions(),
        hours_trained=round(hours, 3), push_seconds=push_seconds,
        base_model=base_name,
    )
    if trainer.is_world_process_zero():
        write_json("results/train_log.json", payload)
    print(f"[sft] done in {hours:.2f}h — {json.dumps(payload)}")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="QLoRA SFT (GPU)")
    parser.add_argument("--config", default="configs/train_qlora.yaml")
    parser.add_argument("--no-hf", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_yaml(args.config)
    pcfg = cfg.get("pipeline", {})
    repos = [r for r in (pcfg.get("HF_REPO_model"), pcfg.get("HF_REPO_ADAPTERS")) if r]
    api = preflight_hf(repos, args.no_hf, bool(pcfg.get("clean_repo", True)))
    run_on_all_gpus(train, cfg, api=api, no_hf=args.no_hf, module="src.train")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
