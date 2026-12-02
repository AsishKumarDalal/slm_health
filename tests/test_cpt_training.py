import json

import pytest

from src.cpt_eval import perplexity
from src.cpt_pipeline import build_phases
from src.cpt_train import cpt_log_payload
from src.slm_health.training import (
    adjusted_grad_accum, effective_batch, latest_checkpoint, library_versions,
    should_stop,
)


def test_effective_batch_is_constant_on_one_or_two_gpus():
    assert effective_batch(2, 4, 2) == 16
    assert effective_batch(2, 4, 1) == 16
    assert adjusted_grad_accum(4, 1) == 8
    assert adjusted_grad_accum(4, 2) == 4


def test_latest_checkpoint(tmp_path):
    assert latest_checkpoint(tmp_path) is None
    (tmp_path / "hour_01").mkdir()
    (tmp_path / "hour_10").mkdir()
    (tmp_path / "not_a_ckpt").mkdir()
    assert latest_checkpoint(tmp_path).endswith("hour_10")


def test_should_stop_and_perplexity():
    assert not should_stop(10.9, 11.0)
    assert should_stop(11.0, 11.0)
    assert perplexity(0.0) == 1.0
    assert perplexity(1.0) == pytest.approx(2.718281828, rel=1e-6)


def test_library_versions_returns_all_keys():
    versions = library_versions()
    assert set(versions) == {"torch", "transformers", "peft", "trl", "datasets",
                             "bitsandbytes"}
    assert versions["torch"] is None  # dev box deliberately has no torch


def test_cpt_log_payload():
    payload = cpt_log_payload(
        status="done", train_loss=1.2, val_loss=1.1, hours_trained=3.4567,
        steps=100, n_gpus=2, eff_batch=32, peak_vram_gb=3.7, pushes=["hour_01"],
        push_seconds=[12.0], clean_repo=True, hf_repo="me/slm_med",
        final_model_dir="models/slm_med",
    )
    assert payload["status"] == "done"
    assert payload["hours_trained"] == 3.457
    assert payload["world_size"] == 2
    assert payload["test_loss"] is None  # filled by cpt_eval only
    assert payload["hf_repo"] == "me/slm_med"
    json.dumps(payload)  # must be serialisable


def test_build_phases_shape(tmp_path):
    cfg = {"data": {"raw_dir": str(tmp_path), "train": str(tmp_path / "t.jsonl"),
                    "val": str(tmp_path / "v.jsonl"), "test": str(tmp_path / "te.jsonl")},
           "training": {"seed": 42}}
    phases = build_phases(cfg, "configs/cpt.yaml", no_hf=True, api=None)
    assert [p.name for p in phases] == ["data_cpt", "model_cpt", "eval_cpt"]
    assert [p.stage for p in phases] == ["data", "model", "eval"]
    assert phases[0].external_inputs == [tmp_path]
    assert phases[-1].outputs[0].name == "cpt_eval.json"
