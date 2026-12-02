import json
from pathlib import Path

import pytest

from src.pipeline import build_phases
from src.train import encode_chat_example, mix_by_token_share, train_log_payload


class FakeTokenizer:
    """Deterministic word-id tokenizer; enough to test masking/truncation."""

    eos_token = "<eos>"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "PROMPT " + " ".join(m["content"] for m in messages) + " "

    def __call__(self, text, truncation=False, max_length=None, add_special_tokens=False):
        ids = [len(w) for w in text.split()]
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return {"input_ids": ids}

    def encode(self, text, add_special_tokens=False):
        return [len(w) for w in text.split(" ")]


def test_encode_chat_masks_prompt_only():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "question here"},
        {"role": "assistant", "content": "final answer"},
    ]
    enc = encode_chat_example(messages, FakeTokenizer(), max_length=64)
    assert len(enc["input_ids"]) == len(enc["labels"]) == len(enc["attention_mask"])
    prompt_len = sum(1 for x in enc["labels"] if x == -100)
    assert prompt_len > 0
    assert any(x != -100 for x in enc["labels"])
    # mask is a prefix
    assert enc["labels"][:prompt_len] == [-100] * prompt_len


def test_encode_chat_truncates_but_keeps_answer_tokens():
    messages = [{"role": "user", "content": "x"},
                {"role": "assistant", "content": "one two three"}]
    enc = encode_chat_example(messages, FakeTokenizer(), max_length=4)
    assert len(enc["input_ids"]) == 4
    assert sum(1 for x in enc["labels"] if x != -100) == 2
    with pytest.raises(ValueError):
        encode_chat_example(messages, FakeTokenizer(), max_length=2)


def test_mix_by_token_share_trims_larger_task():
    task1 = [{"m": 1}, {"m": 2}, {"m": 3}]
    task2 = [{"m": 10}, {"m": 20}]

    def cost_fn(row):
        return 10

    rows, stats = mix_by_token_share(task1, task2, 0.5, cost_fn, seed=42)
    # target 25 tokens for task1 -> two whole rows kept, task2 untouched
    assert stats["task1_tokens"] == stats["task2_tokens"] == 20
    assert len(rows) == 4
    assert stats["actual_token_share"] == pytest.approx(0.5)
    assert len(stats) == 6


def test_train_log_payload_is_serialisable():
    payload = train_log_payload(
        train_loss=1.0, val_loss=0.9, test_loss=0.95,
        val_loss_task1=0.8, val_loss_task2=1.0,
        test_loss_task1=0.85, test_loss_task2=1.05,
        epochs=2, steps=50, effective_batch=16, n_gpus=2, peak_vram_gb=3.9,
        tokens_per_sec=1234.5, clean_repo=True, hf_repos=["a/b"],
        mix={"actual_token_share": 0.5}, library_versions={"torch": "2.3"},
        hours_trained=2.5,
    )
    json.dumps(payload)
    assert payload["mix"]["actual_token_share"] == 0.5
    assert payload["hours_trained"] == 2.5


def test_pipeline_phase_names_and_stages():
    cfg = {"output": "adapters/slm-health",
           "data": {"task1_val": "data/processed/task1/val.jsonl",
                    "task2_val": "data/processed/task2/val.jsonl"},
           "pipeline": {"HF_REPO_model": "me/model", "HF_REPO_ADAPTERS": "me/adapter"}}
    cfg1 = {"paths": {"out_dir": "data/processed/task1",
                      "eval_dir": "data/eval/medal_500slice"}}
    cfg2 = {"paths": {"raw": "data/raw/mtsamples/mtsamples.csv",
                      "out_dir": "data/processed/task2",
                      "gold_units": "data/gold_units.jsonl"}}
    phases = build_phases(cfg, cfg1, cfg2, "configs/train_qlora.yaml",
                          no_hf=True, api=None)
    assert [p.name for p in phases] == [
        "data_task1", "data_task2", "data_mix", "model_sft",
        "eval_task1", "eval_task2", "eval_safety", "eval_confidence",
        "eval_efficiency",
    ]
    assert [p.stage for p in phases] == ["data", "data", "data", "model",
                                         "eval", "eval", "eval", "eval", "eval"]
    assert Path("data/eval/indian_100.jsonl") in phases[2].external_inputs
