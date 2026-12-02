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
import math
import time
from pathlib import Path

from src.slm_health.data_utils import (
    load_yaml, read_jsonl, safe_num_workers, write_json,
)
from src.slm_health.distributed import run_on_all_gpus, visible_gpu_count
from src.slm_health.models import load_model, load_tokenizer, merge_adapter_to_fp16
from src.slm_health.progress import hour_budget_bar
from src.slm_health.push import preflight_hf, push_folder
from src.slm_health.training import adjusted_grad_accum, effective_batch, make_hour_callback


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
def _tokenize(rows: list[dict], tok, max_length: int):
    from datasets import Dataset

    ds = Dataset.from_list(rows)
    return ds.map(
        lambda ex: tok(ex["text"], truncation=True, max_length=max_length),
        batched=True,
        remove_columns=ds.column_names,
    )


def train(cfg: dict, api=None, no_hf: bool = False) -> dict:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import DataCollatorForLanguageModeling, Trainer, TrainingArguments

    tcfg = cfg["training"]
    lcfg = cfg.get("lora", {})
    base_name = cfg["base_model"]
    seed = int(tcfg.get("seed", 42))
    n_gpus = max(1, visible_gpu_count())
    per_device = int(tcfg.get("per_device_batch", 4))
    grad_accum = adjusted_grad_accum(int(tcfg.get("grad_accum", 4)), n_gpus)
    max_hours = float(tcfg.get("max_hours", 11.0))
    push_every = float(tcfg.get("push_every_hours", 1))
    clean_repo = bool(tcfg.get("clean_repo", True))
    runs_dir = Path("runs/cpt")
    runs_dir.mkdir(parents=True, exist_ok=True)

    tok = load_tokenizer(base_name)
    train_rows = read_jsonl(cfg["data"]["train"])
    val_rows = read_jsonl(cfg["data"]["val"])
    assert train_rows and val_rows, "CPT train/val splits are empty — run cpt_prep"
    max_length = int(tcfg.get("max_length", 1024))
    train_ds = _tokenize(train_rows, tok, max_length)
    val_ds = _tokenize(val_rows, tok, max_length)

    qcfg = cfg.get("quantization", {})
    model = load_model(
        base_name, load_in_4bit=bool(qcfg.get("load_in_4bit", True)),
        quant_type=str(qcfg.get("quant_type", "nf4")),
        double_quant=bool(qcfg.get("double_quant", True)),
        compute=str(qcfg.get("compute", "fp16")))
    model = prepare_model_for_kbit_training(model)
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
            # Small adapter; upload synchronously so push_seconds is measured truthfully.
            push_folder(str(ckpt), cfg["HF_REPO"], api=api)
            push_seconds.append(round(time.monotonic() - t0, 1))

    bar = hour_budget_bar(max_hours, desc=f"CPT budget {max_hours:.2f}h")
    args_kwargs = dict(
        output_dir=str(runs_dir),
        num_train_epochs=float(tcfg.get("epochs", 1)),
        per_device_train_batch_size=per_device,
        gradient_accumulation_steps=grad_accum,
        learning_rate=float(tcfg.get("lr", 1e-4)),
        lr_scheduler_type=tcfg.get("scheduler", "cosine"),
        warmup_ratio=float(tcfg.get("warmup_ratio", 0.03)),
        eval_steps=int(tcfg.get("eval_steps", 200)),
        logging_steps=10,
        save_strategy="no",
        fp16=torch.cuda.is_available(),
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        report_to=[],
        remove_unused_columns=False,
        dataloader_num_workers=safe_num_workers(),
        ddp_find_unused_parameters=False,
        seed=seed,
    )
    try:  # transformers renamed evaluation_strategy -> eval_strategy
        args = TrainingArguments(**args_kwargs, eval_strategy="steps")
    except TypeError:
        args = TrainingArguments(**args_kwargs, evaluation_strategy="steps")
    trainer = Trainer(
        model=model, args=args,
        train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=DataCollatorForLanguageModeling(tok, mlm=False),
        callbacks=[make_hour_callback(max_hours, push_every, on_push, bar)],
    )
    trainer.train()
    peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    final_metrics = trainer.evaluate()
    hours = (time.monotonic() - start) / 3600.0
    bar.close()

    curve_points = [
        {"step": h.get("step", 0), "train": h.get("loss"), "val": h.get("eval_loss")}
        for h in trainer.state.log_history
        if "loss" in h or "eval_loss" in h
    ]
    adapter_dir = runs_dir / "final_adapter"
    final_dir = "models/slm_med"
    if trainer.is_world_process_zero():
        model.save_pretrained(str(adapter_dir))
        merge_adapter_to_fp16(base_name, str(adapter_dir), final_dir)
        if api is not None and cfg.get("HF_REPO"):
            push_folder(final_dir, cfg["HF_REPO"])
        fig = loss_curve(curve_points)
        if fig is not None:
            fig.savefig(runs_dir / "loss_curve.png", dpi=120)

    train_loss = next((h.get("loss") for h in reversed(trainer.state.log_history)
                       if "loss" in h), None)
    payload = cpt_log_payload(
        status="done", train_loss=train_loss,
        val_loss=final_metrics.get("eval_loss"), hours_trained=hours,
        steps=int(trainer.state.global_step), n_gpus=n_gpus,
        eff_batch=effective_batch(per_device, int(tcfg.get("grad_accum", 4)), n_gpus),
        peak_vram_gb=peak, pushes=pushes, push_seconds=push_seconds,
        clean_repo=clean_repo, hf_repo=cfg.get("HF_REPO") if api else None,
        final_model_dir=final_dir,
    )
    if trainer.is_world_process_zero():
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
