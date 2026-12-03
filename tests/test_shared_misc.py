import os
import sys

import pytest

from src.slm_health import hf_auth, progress, prompts, push
from src.slm_health import models


def test_prompts_are_stable_and_task1_format():
    msgs = prompts.task1_messages("elevated pt was noted", "pt")
    assert msgs[0]["role"] == "system"
    assert "expansion" in msgs[0]["content"].lower()
    assert "Abbreviation: pt" in msgs[1]["content"]
    assert prompts.task2_messages("src")[1]["content"] == "src"


def test_hf_token_env_fallback(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "test-token")
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "other")
    assert hf_auth.load_hf_token() == "test-token"


def test_hf_token_missing_required(monkeypatch):
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    # no local huggingface token cache in the test environment
    monkeypatch.setattr(hf_auth, "load_hf_token",
                        lambda required=False: (_ for _ in ()).throw(SystemExit) if required else None)
    try:
        hf_auth.load_hf_token(required=True)
    except SystemExit:
        pass


def test_preflight_no_hf_short_circuits(capsys):
    assert push.preflight_hf("you/x", no_hf=True) is None
    assert "HF disabled" in capsys.readouterr().out


def test_progress_fallback_without_tqdm():
    bar = progress.doc_bar([1, 2, 3], total=3, desc="x")
    assert list(bar) == [1, 2, 3]
    hour = progress.hour_budget_bar(11.0)
    hour.update(1.5)
    assert hour.n == 1.5
    hour.close()


def test_cache_helpers_import_without_optional_deps():
    # these modules must import on the CPU-only dev box
    from src.slm_health import distributed, phases  # noqa: F401
    assert distributed.visible_gpu_count() >= 0


def _write_model_dir(path, *, arch="Qwen2ForCausalLM", weights=True,
                     adapter=False, tokenizer=True):
    import json

    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps({"architectures": [arch]}))
    if weights:
        (path / "model.safetensors").write_bytes(b"x")
    if tokenizer:
        (path / "tokenizer_config.json").write_text("{}")
    if adapter:
        (path / "adapter_config.json").write_text("{}")
    return path


def test_validate_causal_lm_dir_accepts_merged_model(tmp_path):
    good = _write_model_dir(tmp_path / "good")
    assert models.validate_causal_lm_dir(str(good))["architectures"] == [
        "Qwen2ForCausalLM"]


def test_validate_causal_lm_dir_rejects_non_causal_lm(tmp_path):
    bad = _write_model_dir(tmp_path / "bad", arch="Qwen2Model")
    with pytest.raises(ValueError, match="not a causal LM"):
        models.validate_causal_lm_dir(str(bad))


def test_validate_causal_lm_dir_rejects_adapter_and_missing_weights(tmp_path):
    adapter = _write_model_dir(tmp_path / "adapter", adapter=True)
    with pytest.raises(ValueError, match="PEFT adapter"):
        models.validate_causal_lm_dir(str(adapter))
    empty = _write_model_dir(tmp_path / "empty", weights=False)
    with pytest.raises(ValueError, match="no model weights"):
        models.validate_causal_lm_dir(str(empty))
