import os
import sys
import types

import pytest

from src.slm_health import hf_auth, secret_store


def _fake_colab(secret_name: str, value: str):
    class FakeUserdata:
        @staticmethod
        def get(name):
            if name == secret_name:
                return value
            raise RuntimeError("SecretNotFoundError")

    fake_colab = types.ModuleType("google.colab")
    fake_colab.userdata = FakeUserdata
    fake_google = types.ModuleType("google")
    fake_google.colab = fake_colab
    return fake_google, fake_colab


def test_detect_environment(monkeypatch):
    for key in list(os.environ):
        if key.startswith(("KAGGLE_", "COLAB_")):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(secret_store, "_colab_installed", lambda: False)
    assert secret_store.detect_environment() == "local"

    monkeypatch.setenv("COLAB_RELEASE_TAG", "2026")
    assert secret_store.detect_environment() == "colab"

    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    assert secret_store.detect_environment() == "kaggle"


def test_env_var_wins_and_aliases_work(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "  hub-token  ")
    monkeypatch.setattr(secret_store, "detect_environment", lambda: "kaggle")
    assert secret_store.get_secret(
        "HF_TOKEN",
        env_vars=("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"),
    ) == "hub-token"


def test_kaggle_secrets_path(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    calls = []

    class FakeClient:
        def get_secret(self, name):
            calls.append(name)
            if name == "HF_TOKEN":
                return "kaggle-tok"
            raise RuntimeError("no secret")

    fake = types.ModuleType("kaggle_secrets")
    fake.UserSecretsClient = FakeClient
    monkeypatch.setitem(sys.modules, "kaggle_secrets", fake)
    monkeypatch.setattr(secret_store, "detect_environment", lambda: "kaggle")

    assert secret_store.get_secret(("HF_TOKEN", "alt")) == "kaggle-tok"
    assert calls == ["HF_TOKEN"]


def test_colab_userdata_path(monkeypatch):
    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.delenv("gh_token", raising=False)
    fake_google, fake_colab = _fake_colab("gh_token", "colab-tok")
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.colab", fake_colab)
    monkeypatch.setattr(secret_store, "detect_environment", lambda: "colab")

    assert secret_store.get_secret(("GH_TOKEN", "gh_token")) == "colab-tok"


def test_missing_required_and_default(monkeypatch):
    monkeypatch.delenv("NOPE_SECRET", raising=False)
    monkeypatch.setattr(secret_store, "detect_environment", lambda: "local")
    assert secret_store.get_secret("NOPE_SECRET") is None
    assert secret_store.get_secret("NOPE_SECRET", default="fallback") == "fallback"
    with pytest.raises(secret_store.SecretNotFoundError):
        secret_store.get_secret("NOPE_SECRET", required=True)


def test_hf_auth_uses_platform_secret(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    fake_google, fake_colab = _fake_colab("HF_TOKEN", "hf-colab-token")
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.colab", fake_colab)
    monkeypatch.setattr(secret_store, "detect_environment", lambda: "colab")
    try:
        assert hf_auth.load_hf_token() == "hf-colab-token"
    finally:
        os.environ.pop("HF_TOKEN", None)
