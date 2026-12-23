"""Hugging Face token loading — env / Kaggle / Colab secrets, local cache last.

Never hardcode a token. Resolution order:
1. ``HF_TOKEN`` / ``HUGGING_FACE_HUB_TOKEN`` environment variables.
2. Platform secret store via ``secret_store`` (Kaggle Secrets or Colab userdata).
3. The ``huggingface-cli login`` cache.
"""

from __future__ import annotations

import os

from .secret_store import get_secret


def load_hf_token(required: bool = False) -> str | None:
    token = get_secret("HF_TOKEN",
                       env_vars=("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"))

    if not token:
        try:  # token saved by `huggingface-cli login`
            from huggingface_hub import HfApi

            token = HfApi().token
        except Exception:
            token = None

    if token:
        os.environ.setdefault("HF_TOKEN", str(token).strip())
    elif required:
        raise SystemExit(
            "no Hugging Face token found. Add HF_TOKEN to Kaggle Secrets / "
            "Colab userdata / the environment, or rerun with --no-hf for a "
            "local-only run."
        )
    return token
