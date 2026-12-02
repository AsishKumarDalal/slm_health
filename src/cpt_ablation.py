"""CPT A/B ablation table (only real numbers; never invent a comparison).

Input : results/train_log_{base,cpt}.json, results/task{1,2}_results_{base,cpt}.json,
        configs/ablation_base.yaml, configs/ablation_cpt.yaml (optional)
Output: results/cpt_ablation.md

Run: python -m src.cpt_ablation

If the CPT run did not happen, writes a SKIP note and exits 0. The verdict rule is
fixed before looking at numbers: helped only if test loss drops AND medal_test EM
does not drop.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.slm_health.data_utils import load_yaml, read_json

RESULTS = Path("results")


def _load_results() -> dict:
    files = {
        "base_log": RESULTS / "train_log_base.json",
        "cpt_log": RESULTS / "train_log_cpt.json",
        "base_t1": RESULTS / "task1_results_base.json",
        "cpt_t1": RESULTS / "task1_results_cpt.json",
        "base_t2": RESULTS / "task2_results_base.json",
        "cpt_t2": RESULTS / "task2_results_cpt.json",
    }
    return {name: (read_json(path) if path.exists() else None)
            for name, path in files.items()}


def _em(payload: dict | None, set_name: str) -> float | None:
    if not payload:
        return None
    return (payload.get("sets", {}).get(set_name) or {}).get("em")


def _task2(payload: dict | None, key: str) -> float | None:
    if not payload:
        return None
    return payload.get("per_lang", {}).get("en", {}).get(key)


def build_rows(data: dict) -> list[dict]:
    base_log, cpt_log = data.get("base_log"), data.get("cpt_log")
    base_t1, cpt_t1 = data.get("base_t1"), data.get("cpt_t1")
    base_t2, cpt_t2 = data.get("base_t2"), data.get("cpt_t2")
    specs = [
        ("val_loss", (base_log or {}).get("val_loss"), (cpt_log or {}).get("val_loss")),
        ("test_loss", (base_log or {}).get("test_loss"), (cpt_log or {}).get("test_loss")),
        ("medal_test EM", _em(base_t1, "medal_test"), _em(cpt_t1, "medal_test")),
        ("indian_100 EM", _em(base_t1, "indian_100"), _em(cpt_t1, "indian_100")),
        ("hallucination", _task2(base_t2, "hallucination"),
         _task2(cpt_t2, "hallucination")),
        ("omission", _task2(base_t2, "omission"), _task2(cpt_t2, "omission")),
    ]
    rows = []
    for metric, base, cpt in specs:
        delta = (cpt - base) if (base is not None and cpt is not None) else None
        rows.append({"metric": metric, "base": base, "cpt": cpt,
                     "delta": round(delta, 4) if delta is not None else None})
    return rows


def verdict(rows: list[dict]) -> str:
    by_name = {row["metric"]: row for row in rows}
    test = by_name["test_loss"]
    em = by_name["medal_test EM"]
    if test["delta"] is None or em["delta"] is None:
        return "insufficient data"
    if test["delta"] < 0 and em["delta"] >= 0:
        return "helped"
    if test["delta"] > 0 and em["delta"] < 0:
        return "did not help"
    return "mixed"


def render_markdown(rows: list[dict], verdict_line: str,
                    base_cfg: dict | None = None, cpt_cfg: dict | None = None) -> str:
    lines = [
        "# CPT ablation (Qwen2.5-1.5B vs CPT Qwen/slm_med)",
        "",
        "Rule fixed before looking: *helped only if test loss drops AND medal_test EM "
        "does not drop*.",
        "",
        "| metric | base | CPT | delta (CPT - base) |",
        "|---|---|---|---|",
    ]
    for row in rows:
        lines.append(f"| {row['metric']} | {row['base']} | {row['cpt']} | {row['delta']} |")
    lines += ["", f"**Verdict: {verdict_line}**", ""]
    if base_cfg or cpt_cfg:
        lines += ["## Run configs", "```yaml"]
        if base_cfg:
            lines.append(f"base: {base_cfg.get('base_model')}")
        if cpt_cfg:
            lines.append(f"cpt: {cpt_cfg.get('base_model')}")
        lines += ["# same data, seed and hyperparameters; only the base differs", "```", ""]
    return "\n".join(lines)


def run(base_cfg_path: str = "configs/ablation_base.yaml",
        cpt_cfg_path: str = "configs/ablation_cpt.yaml") -> dict:
    data = _load_results()
    if not data["cpt_log"] or not data["base_log"]:
        text = ("# CPT ablation\n\n**SKIP: cpt_train not run** (or train logs are missing).\n\n"
                "The report will say: CPT not attempted, here is why — no comparison is "
                "invented.\n")
        (RESULTS / "cpt_ablation.md").write_text(text, encoding="utf-8")
        print("[cpt_ablation] SKIP: missing train logs")
        return {"status": "skip"}

    rows = build_rows(data)
    verdict_line = verdict(rows)
    base_cfg = load_yaml(base_cfg_path) if Path(base_cfg_path).exists() else None
    cpt_cfg = load_yaml(cpt_cfg_path) if Path(cpt_cfg_path).exists() else None
    text = render_markdown(rows, verdict_line, base_cfg, cpt_cfg)
    (RESULTS / "cpt_ablation.md").write_text(text, encoding="utf-8")
    print(f"[cpt_ablation] {verdict_line}")
    return {"status": "done", "verdict": verdict_line, "rows": rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CPT A/B ablation")
    parser.add_argument("--base-config", default="configs/ablation_base.yaml")
    parser.add_argument("--cpt-config", default="configs/ablation_cpt.yaml")
    args = parser.parse_args(argv)
    run(args.base_config, args.cpt_config)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
