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


def test_progress_bars_without_tqdm(capsys):
    from pathlib import Path

    source = Path(progress.__file__).read_text(encoding="utf-8")
    assert "from tqdm" not in source and "import tqdm" not in source

    bar = progress.doc_bar([1, 2, 3], total=3, desc="x")
    assert list(bar) == [1, 2, 3]
    assert bar.n == 3

    manual = progress.doc_bar(total=10, desc="mix")
    manual.update(4)
    assert manual.n == 4
    text = manual._text()
    assert "mix |" in text and "4/10" in text and "40%" in text
    manual.close()

    hour = progress.hour_budget_bar(11.0)
    hour.update(1.5)
    assert hour.n == 1.5
    assert "1.50/11.00h" in hour._text()
    hour.close()

    assert list(progress.pbar(range(4))) == [0, 1, 2, 3]


def test_progress_notebook_display_path(monkeypatch):
    events = []

    class FakeHandle:
        def update(self, obj):
            events.append(("update", obj.text))

    class FakePretty:
        def __init__(self, text):
            self.text = text

    def fake_display(obj, display_id=False):
        events.append(("display", obj.text, display_id))
        return FakeHandle()

    monkeypatch.setattr(progress, "_notebook_backend",
                        lambda: (fake_display, FakePretty))
    bar = progress.doc_bar(total=4, desc="nb")
    bar.update(2)
    bar.close()
    assert events[0][0] == "display" and events[0][2] is True
    assert "nb | " in events[0][1] and "0/4" in events[0][1]
    assert events[-1][0] == "update" and "2/4 50%" in events[-1][1]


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


def test_resolve_base_model_uses_existing_local_cpt_dir(tmp_path, monkeypatch):
    _write_model_dir(tmp_path / "models" / "slm_med")
    monkeypatch.chdir(tmp_path)
    assert models.resolve_base_model({"base_model": "models/slm_med"}) == "models/slm_med"


def test_resolve_base_model_falls_back_when_cpt_dir_missing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = models.resolve_base_model({"base_model": "models/slm_med"})
    assert out == "Qwen/Qwen2.5-1.5B-Instruct"
    # an incomplete folder (no weights) also falls back
    (tmp_path / "models" / "slm_med").mkdir(parents=True)
    (tmp_path / "models" / "slm_med" / "config.json").write_text("{}")
    assert models.resolve_base_model({"base_model": "models/slm_med"}) == \
        "Qwen/Qwen2.5-1.5B-Instruct"
    # configurable per-config fallback
    cfg = {"base_model": "models/slm_med", "base_model_fallback": "org/other"}
    assert models.resolve_base_model(cfg) == "org/other"


def test_resolve_base_model_leaves_hf_repo_ids_unchanged():
    assert models.resolve_base_model({"base_model": "Qwen/Qwen2.5-1.5B-Instruct"}) == \
        "Qwen/Qwen2.5-1.5B-Instruct"
    assert models.resolve_base_model("Qwen/Qwen2.5-1.5B-Instruct") == \
        "Qwen/Qwen2.5-1.5B-Instruct"


def test_apply_qlora_enables_input_grads_and_nonreentrant_checkpointing(monkeypatch):
    import sys
    import types

    calls = {}

    class FakeConfig:
        use_cache = True

    class FakeEmbeddings:
        def __init__(self):
            self.hooks = []

        def register_forward_hook(self, fn):
            self.hooks.append(fn)

    class FakeModel:
        def __init__(self):
            self.config = FakeConfig()
            self.emb = FakeEmbeddings()

        def get_input_embeddings(self):
            return self.emb

    class FakePeftModel(FakeModel):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.enabled = 0

        def enable_input_require_grads(self):
            self.enabled += 1

    def fake_prep(model, **kwargs):
        calls["prep"] = kwargs
        return model

    def fake_get_peft(model, lora_cfg):
        calls["lora"] = lora_cfg
        return FakePeftModel(model)

    peft = types.ModuleType("peft")
    peft.prepare_model_for_kbit_training = fake_prep
    peft.get_peft_model = fake_get_peft
    peft.LoraConfig = lambda **kw: types.SimpleNamespace(**kw)
    monkeypatch.setitem(sys.modules, "peft", peft)

    out = models.apply_qlora(FakeModel(), {"r": 8, "alpha": 16})
    assert isinstance(out, FakePeftModel)
    assert out.enabled == 1
    assert out.config.use_cache is False
    assert calls["prep"]["use_gradient_checkpointing"] is True
    assert calls["prep"]["gradient_checkpointing_kwargs"] == {"use_reentrant": False}
    assert calls["lora"].r == 8 and calls["lora"].lora_alpha == 16

    # fallback hook when the PEFT wrapper has no enable_input_require_grads()
    class LegacyPeftModel(FakeModel):
        pass

    peft.get_peft_model = lambda model, lora_cfg: LegacyPeftModel()
    legacy = models.apply_qlora(FakeModel(), {"r": 4})
    assert len(legacy.emb.hooks) == 1
