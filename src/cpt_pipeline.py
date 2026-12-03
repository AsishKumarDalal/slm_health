"""Resumable CPT phase runner: data -> model -> eval in one command.

Run: python -m src.cpt_pipeline [--data-prep|--model|--eval|--only S|--dry-run|--no-hf]

HF preflight runs BEFORE data prep, so a bad token fails in seconds. If the
PubMed shards are absent, data_cpt downloads them before calling cpt_prep. Deep
work stays in cpt_prep / cpt_train / cpt_eval; this file only orchestrates.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.slm_health.data_utils import load_yaml
from src.slm_health.phases import Phase, hash_config, run_phases
from src.slm_health.push import preflight_hf


def _paths(cfg: dict) -> dict:
    data = cfg.get("data", {})
    train = data.get("train", "data/processed/cpt/train.jsonl")
    return {
        "raw_dir": data.get("raw_dir", "data/raw/pubmed"),
        "train": train,
        "val": data.get("val", "data/processed/cpt/val.jsonl"),
        "test": data.get("test", "data/processed/cpt/test.jsonl"),
        "stats": data.get("stats", str(Path(train).parent / "cpt_stats.json")),
        "max_shards": data.get("max_shards", 6),
        "model": "models/slm_med",
        "log": "results/cpt_log.json",
        "eval": "results/cpt_eval.json",
    }


def _ensure_pubmed(raw_dir: Path) -> None:
    """Download the CPT corpus when its shards are absent (one-time, ~3.5 GB)."""
    if any(raw_dir.glob("shard_*.jsonl")):
        return
    from src.download_data import PUBMED, download_pubmed

    print(f"[cpt_pipeline] no PubMed shards in {raw_dir} — downloading from "
          f"{PUBMED['url']} (this is a ~3.5 GB one-time step)")
    download_pubmed(raw_dir.parent, out_dir=raw_dir)


def build_phases(cfg: dict, cfg_path: str, no_hf: bool, api) -> list[Phase]:
    """Declare the three phases; closures are imports so construction is cheap."""
    p = _paths(cfg)
    child_args = ["--config", cfg_path] + (["--no-hf"] if no_hf else [])

    def run_data() -> None:
        from src.cpt_prep import build

        _ensure_pubmed(Path(p["raw_dir"]))
        data_cfg = cfg.get("data", {})
        split = tuple(float(x) for x in data_cfg.get("split", [0.98, 0.01, 0.01]))
        build(raw_dir=p["raw_dir"], out_dir=Path(p["train"]).parent,
              min_chars=int(data_cfg.get("min_chars", 200)),
              seed=int(cfg.get("training", {}).get("seed", 42)),
              max_shards=p["max_shards"], split=split,
              tokenizer_name=str(cfg.get("base_model",
                                         "Qwen/Qwen2.5-1.5B-Instruct")))

    def run_model() -> None:
        from src.cpt_train import train
        from src.slm_health.distributed import run_on_all_gpus

        run_on_all_gpus(train, cfg, api=api, no_hf=no_hf,
                        module="src.cpt_train", child_args=child_args)

    def run_eval() -> None:
        from src.cpt_eval import evaluate

        evaluate(cfg, no_hf=no_hf)

    return [
        Phase(
            name="data_cpt", stage="data", run=run_data,
            outputs=[Path(p["train"]), Path(p["val"]), Path(p["test"]),
                     Path(p["stats"])],
        ),
        Phase(
            name="model_cpt", stage="model", run=run_model,
            inputs=[Path(p["train"]), Path(p["val"])],
            outputs=[Path(p["model"]), Path(p["log"])],
        ),
        Phase(
            name="eval_cpt", stage="eval", run=run_eval,
            inputs=[Path(p["test"]), Path(p["model"])],
            outputs=[Path(p["eval"])],
        ),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CPT: data -> model -> eval")
    parser.add_argument("--config", default="configs/cpt.yaml")
    parser.add_argument("--data-prep", action="store_true")
    parser.add_argument("--model", action="store_true")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--only", choices=["data", "model", "eval"], default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-hf", action="store_true")
    parser.add_argument("--background", action="store_true",
                        help="detach: run in a new session, log to "
                             "runs/cpt_pipeline.log, survive terminal/tab disconnects")
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    args = parser.parse_args(raw_argv)

    if args.background:
        from src.slm_health.detach import relaunch_detached

        if relaunch_detached("src.cpt_pipeline", raw_argv,
                             "runs/cpt_pipeline.log"):
            return 0

    # Broken Kaggle torchvision must not break text-only Transformers imports.
    from src.slm_health.compat import disable_broken_torchvision

    disable_broken_torchvision()

    cfg = load_yaml(args.config)
    api = preflight_hf(cfg["HF_REPO"], args.no_hf,
                       bool(cfg.get("training", {}).get("clean_repo", True)))

    force = {stage for flag, stage in
             ((args.data_prep, "data"), (args.model, "model"), (args.eval, "eval"))
             if flag}
    phases = build_phases(cfg, args.config, args.no_hf, api)
    result = run_phases(phases, force_stages=force, only=args.only,
                        dry_run=args.dry_run, config_sha=hash_config(cfg))
    print(f"[cpt_pipeline] ran={result['ran']} skipped={result['skipped']} "
          f"planned={result['planned']}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
