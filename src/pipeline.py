"""Resumable SFT pipeline: data -> mix -> model -> evals in one command.

Run: python -m src.pipeline --config configs/train_qlora.yaml
     ... --data-prep | --model | --eval | --only data|model|eval | --dry-run | --no-hf

The phase runner is shared with CPT (`src/slm_health/phases.py`). Each phase
writes ``results/phases/<name>.json``; rerunning skips what is already done.
Raw MeDAL/MTSamples files are downloaded automatically when missing.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.slm_health.data_utils import exists_nonempty, load_yaml
from src.slm_health.phases import Phase, hash_config, run_phases
from src.slm_health.push import preflight_hf

TASK1_CFG = "configs/data_task1.yaml"
TASK2_CFG = "configs/data_task2.yaml"


def _ensure_medal(cfg1: dict) -> None:
    """Download the raw MeDAL splits on first use; no-op when all are present."""
    paths = cfg1["paths"]
    targets = [Path(paths[f"raw_{split}"]) for split in ("train", "valid", "test")]
    if all(exists_nonempty(path) for path in targets):
        return
    from src.download_data import MEDAL, download_medal

    out_dir = targets[0].parent
    print(f"[pipeline] MeDAL raw files missing in {out_dir} — downloading from "
          f"{MEDAL['url']}")
    download_medal(out_dir.parent, out_dir=out_dir)


def _ensure_mtsamples(cfg2: dict) -> None:
    """Download MTSamples on first use; no-op when the CSV is present."""
    target = Path(cfg2["paths"]["raw"])
    if exists_nonempty(target):
        return
    from src.download_data import MTSAMPLES, download_mtsamples

    print(f"[pipeline] MTSamples missing at {target} — downloading from "
          f"{MTSAMPLES['url']}")
    download_mtsamples(target.parent.parent, out_dir=target.parent)


def build_phases(cfg: dict, cfg1: dict, cfg2: dict, cfg_path: str,
                 no_hf: bool, api, regenerate_c2: bool = False) -> list[Phase]:
    p1 = cfg1["paths"]
    p2 = cfg2["paths"]
    pcfg = cfg.get("pipeline", {})
    task1_dir = Path(p1["out_dir"])
    task2_dir = Path(p2["out_dir"])
    adapter = Path(cfg.get("output", "adapters/slm-health"))
    child_args = ["--config", cfg_path] + (["--no-hf"] if no_hf else [])

    def data_task1() -> None:
        from src.prep_task1 import build

        _ensure_medal(cfg1)
        build(cfg1)

    def data_task2() -> None:
        from src.prep_task2 import build, release_teacher

        _ensure_mtsamples(cfg2)
        try:
            build(cfg2, no_translate=False)
        finally:
            # The teacher (and translator) must not sit in VRAM while SFT
            # training starts, even if the phase raised.
            release_teacher()

    def data_mix() -> None:
        from src.build_task1_mix import build

        build(cfg1, regenerate_c2=regenerate_c2)

    def model_sft() -> None:
        from src.slm_health.distributed import run_on_all_gpus
        from src.train import train

        run_on_all_gpus(train, cfg, api=api, no_hf=no_hf,
                        module="src.train", child_args=child_args)

    def eval_task1_phase() -> None:
        from src.eval_task1 import evaluate

        evaluate(cfg)

    def eval_task2_phase() -> None:
        from src.eval_task2 import evaluate

        evaluate(cfg)

    def eval_safety_phase() -> None:
        from src.safety_test import run

        run(cfg)

    def eval_confidence_phase() -> None:
        from src.confidence import run

        run(cfg)

    def eval_efficiency_phase() -> None:
        from src.efficiency_report import run

        run(cfg)

    return [
        Phase(
            name="data_task1", stage="data", run=data_task1,
            outputs=[task1_dir / "medal_train.jsonl", task1_dir / "valid.jsonl",
                     task1_dir / "test.jsonl", task1_dir / "abbr_freq.json",
                     Path(p1["eval_dir"]) / "test_500.jsonl"],
        ),
        Phase(
            name="data_task2", stage="data", run=data_task2,
            outputs=[task2_dir / "train.jsonl", task2_dir / "valid.jsonl",
                     task2_dir / "test.jsonl", Path(p2["gold_units"]),
                     task1_dir / "from_task2.jsonl"],
        ),
        Phase(
            name="data_mix", stage="data", run=data_mix,
            inputs=[task1_dir / "medal_train.jsonl",
                    task1_dir / "from_task2.jsonl"],
            outputs=[task1_dir / "train.jsonl", task1_dir / "mix_stats.json"],
            # Paths follow the Task-1 config so a smoke/renamed corpus works.
            # reference_abbrevs is optional: without it the C2 channel is empty.
            external_inputs=[Path(p1.get("indian_100", "data/eval/indian_100.jsonl")),
                             Path(p1.get("c3", "data/raw/c3_authored.jsonl"))]
                            + ([Path(p1.get("reference_abbrevs",
                                            "data/raw/reference_abbrevs.jsonl"))]
                               if Path(p1.get("reference_abbrevs",
                                              "data/raw/reference_abbrevs.jsonl")).exists()
                               else []),
        ),
        Phase(
            name="model_sft", stage="model", run=model_sft,
            inputs=[task1_dir / "train.jsonl", task2_dir / "train.jsonl",
                    Path(cfg["data"]["task1_val"]), Path(cfg["data"]["task2_val"])],
            outputs=[adapter / "adapter_config.json", Path("results/train_log.json")],
        ),
        Phase(name="eval_task1", stage="eval", run=eval_task1_phase,
              inputs=[adapter], outputs=[Path("results/task1_results.json")]),
        Phase(name="eval_task2", stage="eval", run=eval_task2_phase,
              inputs=[adapter], outputs=[Path("results/task2_results.json")]),
        Phase(name="eval_safety", stage="eval", run=eval_safety_phase,
              inputs=[adapter], outputs=[Path("results/safety_results.json")]),
        Phase(name="eval_confidence", stage="eval", run=eval_confidence_phase,
              inputs=[adapter], outputs=[Path("results/confidence.json")]),
        Phase(name="eval_efficiency", stage="eval", run=eval_efficiency_phase,
              inputs=[adapter], outputs=[Path("results/efficiency.json")]),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SFT: data -> model -> eval")
    parser.add_argument("--config", default="configs/train_qlora.yaml")
    parser.add_argument("--data-task1-config", default=TASK1_CFG)
    parser.add_argument("--data-task2-config", default=TASK2_CFG)
    parser.add_argument("--data-prep", action="store_true")
    parser.add_argument("--model", action="store_true")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--only", choices=["data", "model", "eval"], default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-hf", action="store_true")
    parser.add_argument("--regenerate-c2", action="store_true")
    parser.add_argument("--background", action="store_true",
                        help="detach: run in a new session, log to "
                             "runs/pipeline.log, survive terminal/tab disconnects")
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    args = parser.parse_args(raw_argv)

    if args.background:
        from src.slm_health.detach import relaunch_detached

        if relaunch_detached("src.pipeline", raw_argv, "runs/pipeline.log"):
            return 0

    # Broken Kaggle torchvision must not break text-only Transformers imports.
    from src.slm_health.compat import disable_broken_torchvision

    disable_broken_torchvision()

    cfg = load_yaml(args.config)
    cfg1 = load_yaml(args.data_task1_config)
    cfg2 = load_yaml(args.data_task2_config)
    pcfg = cfg.get("pipeline", {})
    repos = [r for r in (pcfg.get("HF_REPO_model"), pcfg.get("HF_REPO_ADAPTERS")) if r]
    api = preflight_hf(repos, args.no_hf, bool(pcfg.get("clean_repo", True)))

    force = {stage for flag, stage in
             ((args.data_prep, "data"), (args.model, "model"), (args.eval, "eval"))
             if flag}
    phases = build_phases(cfg, cfg1, cfg2, args.config, args.no_hf, api,
                          regenerate_c2=args.regenerate_c2)
    result = run_phases(
        phases, force_stages=force, only=args.only, dry_run=args.dry_run,
        config_sha=hash_config({"train": cfg, "task1": cfg1, "task2": cfg2}),
    )
    print(f"[pipeline] ran={result['ran']} skipped={result['skipped']} "
          f"planned={result['planned']}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
