import json
from pathlib import Path

import pytest

from src.cpt_eval import perplexity
from src.cpt_pipeline import build_phases
from src.cpt_train import (
    TokenizeCollator, cpt_log_payload, local_rank, warmup_steps_for,
)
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
    if versions["torch"] is not None:
        pytest.skip("GPU box has torch; this assertion is for the CPU dev box")
    assert versions["torch"] is None  # dev box deliberately has no torch


class _FakeTokenizer:
    """Mimics a fast tokenizer with right padding, no torch needed."""

    def __call__(self, texts, truncation=True, max_length=None, padding=True,
                 return_tensors=None):
        seqs = [[1, 2, 3] if "long" in text else [7] for text in texts]
        if max_length is not None:
            seqs = [seq[:max_length] for seq in seqs]
        width = max(len(seq) for seq in seqs)
        return {
            "input_ids": [seq + [0] * (width - len(seq)) for seq in seqs],
            "attention_mask": [[1] * len(seq) + [0] * (width - len(seq))
                               for seq in seqs],
        }


def test_tokenize_collator_masks_padding_labels():
    collator = TokenizeCollator(_FakeTokenizer(), max_length=8)
    batch = collator([{"text": "long doc"}, {"text": "short"}])
    assert batch["input_ids"] == [[1, 2, 3], [7, 0, 0]]
    assert batch["labels"] == [[1, 2, 3], [7, -100, -100]]


def test_warmup_steps_from_ratio():
    # 1.17M rows, 2 GPUs, batch 2 x accum 8 -> ~36.6k steps; 3% ~= 1099.
    assert warmup_steps_for(1_172_427, 2, 8, 2, 1.0, 0.03) == 1099
    assert warmup_steps_for(100, 2, 8, 1, 1.0, 0.03) == 1
    assert warmup_steps_for(100, 2, 8, 1, 1.0, 0.0) == 0


def test_local_rank_defaults_to_zero(monkeypatch):
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    assert local_rank() == 0
    monkeypatch.setenv("LOCAL_RANK", "1")
    assert local_rank() == 1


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
    assert phases[0].external_inputs == []
    assert phases[-1].outputs[0].name == "cpt_eval.json"


def test_data_cpt_downloads_pubmed_when_missing(tmp_path, monkeypatch):
    import src.cpt_prep as cp
    import src.download_data as dd

    raw = tmp_path / "raw" / "pubmed"
    cfg = {"data": {"raw_dir": str(raw), "train": str(tmp_path / "out" / "t.jsonl"),
                    "val": str(tmp_path / "out" / "v.jsonl"),
                    "test": str(tmp_path / "out" / "te.jsonl")},
           "training": {"seed": 42}}
    calls = []

    def fake_download(raw_root, force=False, loader=None, out_dir=None):
        calls.append(("download", Path(raw_root), Path(out_dir)))
        return {}

    def fake_build(**kwargs):
        calls.append(("build", kwargs["raw_dir"], kwargs["max_shards"]))

    monkeypatch.setattr(dd, "download_pubmed", fake_download)
    monkeypatch.setattr(cp, "build", fake_build)

    phases = build_phases(cfg, "configs/cpt.yaml", no_hf=True, api=None)
    phases[0].run()
    assert calls[0] == ("download", raw.parent, raw)
    assert calls[1] == ("build", str(raw), 6)


def test_data_cpt_skips_download_when_shards_exist(tmp_path, monkeypatch):
    import src.cpt_prep as cp
    import src.download_data as dd

    raw = tmp_path / "raw" / "pubmed"
    raw.mkdir(parents=True)
    (raw / "shard_00000.jsonl").write_text("{}\n", encoding="utf-8")
    cfg = {"data": {"raw_dir": str(raw), "train": str(tmp_path / "out" / "t.jsonl"),
                    "val": str(tmp_path / "out" / "v.jsonl"),
                    "test": str(tmp_path / "out" / "te.jsonl")},
           "training": {"seed": 42}}
    calls = []

    def fail_download(*args, **kwargs):
        raise AssertionError("download must be skipped when shards exist")

    monkeypatch.setattr(dd, "download_pubmed", fail_download)
    monkeypatch.setattr(cp, "build", lambda **kwargs: calls.append("build"))

    phases = build_phases(cfg, "configs/cpt.yaml", no_hf=True, api=None)
    phases[0].run()
    assert calls == ["build"]
