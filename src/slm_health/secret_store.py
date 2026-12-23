"""Platform-aware secret loading for Kaggle, Colab and local runs.

Resolution order:
1. Environment variables (explicit override, CI, local development).
2. The notebook platform's secret store:
   - Kaggle: ``kaggle_secrets.UserSecretsClient().get_secret(name)``
   - Google Colab: ``google.colab.userdata.get(name)``
3. ``default`` (or ``SecretNotFoundError`` when ``required=True``).

No credential is ever hardcoded or logged. Platform packages are imported
lazily, so this module imports anywhere (CPU dev box, tests, detached runs).

Usage:
    from src.slm_health.secret_store import get_secret

    token = get_secret("HF_TOKEN")
    gh_token = get_secret(("gh_token", "GH_TOKEN"))   # try several names
"""

from __future__ import annotations

import os
from typing import Sequence


class SecretNotFoundError(RuntimeError):
    """A required secret was not found in the environment or platform store."""


def _clean(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value or None


def _colab_installed() -> bool:
    try:
        import google.colab  # noqa: F401

        return True
    except Exception:
        return False


def detect_environment() -> str:
    """Return ``"kaggle"``, ``"colab"`` or ``"local"``."""
    env = os.environ
    if any(env.get(k) for k in ("KAGGLE_KERNEL_RUN_TYPE", "KAGGLE_URL_BASE",
                                "KAGGLE_DATA_PROXY_TOKEN")):
        return "kaggle"
    if any(env.get(k) for k in ("COLAB_RELEASE_TAG", "COLAB_BACKEND_VERSION",
                                "COLAB_GPU")):
        return "colab"
    if _colab_installed():
        return "colab"
    return "local"


def _platform_secret(names: tuple[str, ...], environment: str) -> str | None:
    if environment == "kaggle":
        try:
            from kaggle_secrets import UserSecretsClient

            client = UserSecretsClient()
        except Exception:
            return None
        for name in names:
            try:
                value = _clean(client.get_secret(name))
            except Exception:
                continue
            if value:
                return value
    elif environment == "colab":
        try:
            from google.colab import userdata
        except Exception:
            return None
        for name in names:
            try:
                value = _clean(userdata.get(name))
            except Exception:
                continue
            if value:
                return value
    return None


def get_secret(name: str | Sequence[str], *, required: bool = False,
               default: str | None = None,
               env_vars: Sequence[str] | None = None) -> str | None:
    """Fetch a secret by name (or try several names in order).

    ``env_vars`` overrides which environment variables are checked first
    (defaults to the secret names themselves). Platform secrets are looked up
    only in the detected Kaggle/Colab environment.
    """
    names = (name,) if isinstance(name, str) else tuple(name)
    if not names:
        raise ValueError("at least one secret name is required")
    env_candidates = tuple(env_vars) if env_vars is not None else names

    for var in env_candidates:
        value = _clean(os.environ.get(var))
        if value:
            return value

    environment = detect_environment()
    value = _platform_secret(names, environment)
    if value:
        return value

    if default is not None:
        return default
    if required:
        where = {"kaggle": "Kaggle Secrets", "colab": "Colab userdata"}.get(
            environment, "environment variables")
        raise SecretNotFoundError(
            f"secret {names!r} not found (checked env {list(env_candidates)} "
            f"and {where})"
        )
    return None
