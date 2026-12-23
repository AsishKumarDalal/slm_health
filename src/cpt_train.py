"""Continued pretraining (CPT) on open biomedical text — GPU only.

Input : configs/cpt.yaml + data/processed/cpt/{train,val}.jsonl
Output: runs/cpt/hour_*/ (adapter + losses), models/slm_med/ (fp16 merge),
        results/cpt_log.json, optional hourly pushes to HF_REPO.

Run: python -m src.cpt_train --config configs/cpt.yaml
     python -m src.cpt_train --config configs/cpt.yaml --no-hf

Both T4s are used automatically (auto-DDP). Losses logged: train per step, val
per eval, test ONLY in src.cpt_eval (never used for model selection).
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

from src.slm_health.data_utils import (
    load_yaml, safe_num_workers, write_json,
)
from src.slm_health.distributed import local_rank, run_on_all_gpus, visible_gpu_count
from src.slm_health.models import (
    load_model, load_tokenizer, merge_adapter_to_fp16, resolve_base_model,
    validate_causal_lm_dir,
)
from src.slm_health.push import preflight_hf, push_folder, push_model_repo
from src.slm_health.training import (
    adjusted_grad_accum, effective_batch, make_hour_callback,
    make_progress_callback, warmup_steps_for,
)


# --------------------------------------------------------------------------- #
# pure helpers (tested on CPU)
# --------------------------------------------------------------------------- #
def cpt_log_payload(*, status: str, train_loss: float | None, val_loss: float | None,
                    hours_trained: float, steps: int, n_gpus: int,
                    eff_batch: int, peak_vram_gb: float, pushes: list[str],
                    push_seconds: list[float], clean_repo: bool,
                    hf_repo: str | None, final_model_dir: str) -> dict:
    return {
        "status": status,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "test_loss": None,  # filled by src.cpt_eval
        "hours_trained": round(hours_trained, 3),
        "steps": steps,
        "n_gpus": n_gpus,
        "world_size": n_gpus,
        "effective_batch": eff_batch,
        "peak_vram_gb": round(peak_vram_gb, 2),
        "pushes": pushes,
        "push_seconds": push_seconds,
        "clean_repo": clean_repo,
        "hf_repo": hf_repo,
        "final_model_dir": final_model_dir,
    }


def loss_curve(points: list[dict]):
    """Matplotlib loss curve (lazy; returns None when matplotlib is missing)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    fig, ax = plt.subplots(figsize=(6, 3))
    for key in ("train", "val"):
        ys = [(p["step"], p[key]) for p in points if p.get(key) is not None]
        if ys:
            ax.plot([x for x, _ in ys], [y for _, y in ys], label=key)
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.legend()
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# GPU training
# --------------------------------------------------------------------------- #
def load_cpt_dataset(path: str | Path):
    """Memory-mapped Arrow dataset from a JSONL split.

    ``read_jsonl`` + ``Dataset.from_list`` held ~1.2M Python dicts in RAM per
    DDP worker, and eager tokenisation added a multi-GB token-id table. On a
    31 GB Kaggle box that was killed by the OOM reaper. ``load_dataset`` maps
    the text from disk, and ``TokenizeCollator`` tokenises one batch at a time.
    """
    from datasets import load_dataset

    return load_dataset("json", data_files=str(path), split="train")


class TokenizeCollator:
    """Tokenise raw ``text`` rows on the fly and mask padding labels.

    Keeps token ids out of the dataset (and out of RAM); the tokenizer runs on
    one batch of ``per_device_batch`` documents at a time.
    """

    def __init__(self, tokenizer, max_length: int = 1024):
        self.tokenizer = tokenizer
        self.max_length = int(max_length)

    def __call__(self, features: list[dict]) -> dict:
        texts = [str(row.get("text") or "") for row in features]
        batch = self.tokenizer(
            texts, truncation=True, max_length=self.max_length,
            padding=True, return_tensors="pt",
        )
        input_ids = batch["input_ids"]
        mask = batch["attention_mask"]
        if hasattr(input_ids, "clone"):  # torch tensors (GPU path)
            labels = input_ids.clone()
            labels[mask == 0] = -100
        else:  # plain lists (unit tests / slow tokenizers)
            labels = [[-100 if m == 0 else t for t, m in zip(ids, row_mask)]
                      for ids, row_mask in zip(input_ids, mask)]
        batch["labels"] = labels
        return batch


def train(cfg: dict, api=None, no_hf: bool = False) -> dict:
    from src.slm_health.compat import disable_broken_torchvision

    disable_broken_torchvision()
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import Trainer, TrainingArguments

    tcfg = cfg["training"]
    lcfg = cfg.get("lora", {})
    base_name = resolve_base_model(cfg)
    seed = int(tcfg.get("seed", 42))
    n_gpus = max(1, visible_gpu_count())
    per_device = int(tcfg.get("per_device_batch", 4))
    per_device_eval = int(tcfg.get("per_device_eval_batch", 2))
    eval_max_rows = int(tcfg.get("eval_max_rows", 512))
    grad_accum = adjusted_grad_accum(int(tcfg.get("grad_accum", 4)), n_gpus)
    max_hours = float(tcfg.get("max_hours", 11.0))
    push_every = float(tcfg.get("push_every_hours", 1))
    clean_repo = bool(tcfg.get("clean_repo", True))
    runs_dir = Path("runs/cpt")
    runs_dir.mkdir(parents=True, exist_ok=True)

    tok = load_tokenizer(base_name)
    max_length = int(tcfg.get("max_length", 1024))
    train_ds = load_cpt_dataset(cfg["data"]["train"])
    val_ds = load_cpt_dataset(cfg["data"]["val"])
    assert len(train_ds) and len(val_ds), "CPT train/val splits are empty — run cpt_prep"
    # 1% of a 2.4M corpus is ~24k docs: far more than needed to compare runs,
    # and at ~1 step/s that would dominate the GPU budget.
    if eval_max_rows > 0:
        val_ds = val_ds.select(range(min(len(val_ds), eval_max_rows)))

    qcfg = cfg.get("quantization", {})
    # DDP: every worker must own exactly one GPU. ``device_map="auto"`` would
    # let each worker claim both T4s and double-allocate VRAM.
    device_map = {"": local_rank()} if torch.cuda.is_available() else None
    model = load_model(
        base_name, load_in_4bit=bool(qcfg.get("load_in_4bit", True)),
        quant_type=str(qcfg.get("quant_type", "nf4")),
        double_quant=bool(qcfg.get("double_quant", True)),
        compute=str(qcfg.get("compute", "fp16")), device_map=device_map)
    grad_ckpt = bool(tcfg.get("gradient_checkpointing", True))
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=grad_ckpt)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=int(lcfg.get("r", 32)), lora_alpha=int(lcfg.get("alpha", 64)),
        lora_dropout=float(lcfg.get("dropout", 0.05)),
        target_modules=lcfg.get("target_modules", "all-linear"),
        bias="none", task_type="CAUSAL_LM",
    ))
    model.print_trainable_parameters()

    pushes: list[str] = []
    push_seconds: list[float] = []
    start = time.monotonic()

    def on_push(step: int, metrics: dict) -> None:
        idx = len(pushes) + 1
        ckpt = runs_dir / f"hour_{idx:02d}"
        model.save_pretrained(str(ckpt))
        record = {"step": step, "train": metrics.get("loss"),
                  "val": metrics.get("eval_loss")}
        write_json(ckpt / "losses.json", record)
        pushes.append(ckpt.name)
        print(f"[cpt] saved {ckpt}")
        if api is not None and cfg.get("HF_REPO"):
            t0 = time.monotonic()
            if clean_repo and idx == 1:
                from src.slm_health.push import delete_hour_checkpoints
                delete_hour_checkpoints(api, cfg["HF_REPO"])
            # Adapter snapshot goes in a subfolder so the repo ROOT stays a
            # normal merged model that AutoModelForCausalLM can load.
            push_folder(str(ckpt), cfg["HF_REPO"],
                        path_in_repo=ckpt.name, api=api)
            push_seconds.append(round(time.monotonic() - t0, 1))

    warmup_steps = warmup_steps_for(
        len(train_ds), per_device, grad_accum, n_gpus,
        float(tcfg.get("epochs", 1)), float(tcfg.get("warmup_ratio", 0.03)))
    args_kwargs = dict(
        output_dir=str(runs_dir),
        num_train_epochs=float(tcfg.get("epochs", 1)),
        per_device_train_batch_size=per_device,
        # Eval defaults to 8 in Transformers, which OOMs a T4: 8 x 1024 tokens x
        # 152k vocab fp32 logits is ~5 GiB on top of the 4-bit training model.
        per_device_eval_batch_size=per_device_eval,
        eval_accumulation_steps=int(tcfg.get("eval_accumulation_steps", 1)),
        prediction_loss_only=True,
        gradient_accumulation_steps=grad_accum,
        learning_rate=float(tcfg.get("lr", 1e-4)),
        lr_scheduler_type=tcfg.get("scheduler", "cosine"),
        warmup_steps=warmup_steps,
        eval_steps=int(tcfg.get("eval_steps", 200)),
        logging_steps=int(tcfg.get("logging_steps", 10)),
        save_strategy="no",
        fp16=torch.cuda.is_available(),
        gradient_checkpointing=grad_ckpt,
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
    if grad_ckpt:
        # Non-reentrant checkpointing is the PEFT/LoRA-safe variant.
        args_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    try:  # transformers renamed evaluation_strategy -> eval_strategy
        args = TrainingArguments(**args_kwargs, eval_strategy="steps")
    except TypeError:
        args = TrainingArguments(**args_kwargs, evaluation_strategy="steps")
    trainer = Trainer(
        model=model, args=args,
        train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=TokenizeCollator(tok, max_length),
        callbacks=[make_hour_callback(max_hours, push_every, on_push),
                   make_progress_callback("cpt")],
    )
    trainer.train()
    peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    final_metrics = trainer.evaluate()
    hours = (time.monotonic() - start) / 3600.0

    # Capture everything before the merge frees the trainer/model.
    is_main = trainer.is_world_process_zero()
    steps = int(trainer.state.global_step)
    train_loss = next((h.get("loss") for h in reversed(trainer.state.log_history)
                       if "loss" in h), None)
    curve_points = [
        {"step": h.get("step", 0), "train": h.get("loss"), "val": h.get("eval_loss")}
        for h in trainer.state.log_history
        if "loss" in h or "eval_loss" in h
    ]
    adapter_dir = runs_dir / "final_adapter"
    final_dir = "models/slm_med"
    if is_main:
        model.save_pretrained(str(adapter_dir))
        # Free the 4-bit model, optimizer state and Arrow datasets before the
        # fp16 merge; otherwise the merge's extra ~3 GB can OOM a 16 GB T4.
        del trainer, model, on_push, train_ds, val_ds
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        merge_adapter_to_fp16(base_name, str(adapter_dir), final_dir)
        if api is not None and cfg.get("HF_REPO"):
            # Root becomes a plain CausalLM (config.json + weights + tokenizer)
            # so the SFT pipeline can use `base_model: <user>/cpt_slm_model`.
            validate_causal_lm_dir(final_dir)
            push_model_repo(final_dir, cfg["HF_REPO"], api=api)
        fig = loss_curve(curve_points)
        if fig is not None:
            fig.savefig(runs_dir / "loss_curve.png", dpi=120)

    payload = cpt_log_payload(
        status="done", train_loss=train_loss,
        val_loss=final_metrics.get("eval_loss"), hours_trained=hours,
        steps=steps, n_gpus=n_gpus,
        eff_batch=effective_batch(per_device, int(tcfg.get("grad_accum", 4)), n_gpus),
        peak_vram_gb=peak, pushes=pushes, push_seconds=push_seconds,
        clean_repo=clean_repo, hf_repo=cfg.get("HF_REPO") if api else None,
        final_model_dir=final_dir,
    )
    if is_main:
        write_json("results/cpt_log.json", payload)
    print(f"[cpt] done: {json_dumps(payload)}")
    return payload


def json_dumps(obj: dict) -> str:  # tiny helper so logs stay one line
    import json
    return json.dumps(obj)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CPT on PubMed text (GPU)")
    parser.add_argument("--config", default="configs/cpt.yaml")
    parser.add_argument("--no-hf", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_yaml(args.config)
    api = preflight_hf(cfg["HF_REPO"], args.no_hf,
                       bool(cfg.get("training", {}).get("clean_repo", True)))
    run_on_all_gpus(train, cfg, api=api, no_hf=args.no_hf,
                    module="src.cpt_train")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
