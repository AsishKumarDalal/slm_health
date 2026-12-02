"""Resumable CPT phase runner: data -> model -> eval in one command.

Run: python -m src.cpt_pipeline [--data-prep|--model|--eval|--only S|--dry-run|--no-hf]

HF preflight runs BEFORE data prep, so a bad token fails in seconds. Deep work
stays in cpt_prep / cpt_train / cpt_eval; this file only orchestrates.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.slm_health.data_utils import load_yaml
from src.slm_health.phases import Phase, hash_config, run_phases
from src.slm_health.push import preflight_hf


def _paths(cfg: dict) -> dict:
    data = cfg.get("data", {})
    return {
        "raw_dir": data.get("raw_dir", "data/raw/pubmed"),
        "train": data.get("train", "data/processed/cpt/train.jsonl"),
        "val": data.get("val", "data/processed/cpt/val.jsonl"),
        "test": data.get("test", "data/processed/cpt/test.jsonl"),
        "stats": "data/processed/cpt/cpt_stats.json",
        "model": "models/slm_med",
        "log": "results/cpt_log.json",
        "eval": "results/cpt_eval.json",
    }


def build_phases(cfg: dict, cfg_path: str, no_hf: bool, api) -> list[Phase]:
    """Declare the three phases; closures are imports so construction is cheap."""
    p = _paths(cfg)
    child_args = ["--config", cfg_path] + (["--no-hf"] if no_hf else [])

    def run_data() -> None:
        from src.cpt_prep import build

        build(raw_dir=p["raw_dir"], out_dir=Path(p["train"]).parent,
              min_chars=int(cfg.get("data", {}).get("min_chars", 200)),
              seed=int(cfg.get("training", {}).get("seed", 42)))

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
            external_inputs=[Path(p["raw_dir"])],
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
    args = parser.parse_args(argv)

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
