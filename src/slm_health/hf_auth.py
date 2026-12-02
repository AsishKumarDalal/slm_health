"""Hugging Face token loading — Kaggle secrets first, local fallback second.

Never hardcode a token. On Kaggle the token lives in Notebook Secrets; locally
it comes from ``HF_TOKEN`` or the ``huggingface-cli login`` cache.
"""

from __future__ import annotations

import os


def load_hf_token(required: bool = False) -> str | None:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    if not token:
        try:  # Kaggle only; the package does not exist elsewhere
            from kaggle_secrets import UserSecretsClient

            token = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception:
            pass

    if not token:
        try:  # token saved by `huggingface-cli login`
            from huggingface_hub import HfApi

            token = HfApi().token
        except Exception:
            token = None

    if token:
        os.environ.setdefault("HF_TOKEN", token)
    elif required:
        raise SystemExit(
            "no Hugging Face token found. Add HF_TOKEN to Kaggle Secrets / the "
            "environment, or rerun with --no-hf for a local-only run."
        )
    return token
