"""HF preflight + upload helpers shared by train / cpt_train / pipeline.

The preflight runs **before** data prep or training so a bad token or an unset
repo fails in seconds, not after ten GPU hours. ``--no-hf`` skips everything.

huggingface_hub is imported lazily so this module imports on the dev box.
"""

from __future__ import annotations

import os
import threading
from typing import Callable

from .hf_auth import load_hf_token


def preflight_hf(repo_ids: str | list[str], no_hf: bool, clean_repo: bool = True):
    """Verify token + repo(s), create missing repos, warn about overwrites.

    Returns an ``HfApi`` or ``None`` when HF is disabled. Raises ``SystemExit``
    for a missing/unset repo or a bad token.
    """
    if no_hf:
        print("[preflight] HF disabled (--no-hf): checkpoints stay in runs/, "
              "nothing is uploaded.")
        return None

    from huggingface_hub import HfApi  # lazy, network library

    if os.environ.get("SLM_HF_PREFLIGHT") == "1":
        return HfApi(token=load_hf_token(required=True))

    ids = [repo_ids] if isinstance(repo_ids, str) else list(repo_ids or [])
    if not ids or any((not r) or r.startswith("you/") for r in ids):
        raise SystemExit(
            "HF_REPO is not set (or still the 'you/...' placeholder). "
            "Set it in the config, or rerun with --no-hf."
        )

    api = HfApi(token=load_hf_token(required=True))
    who = api.whoami()  # raises on a bad token
    print(f"[preflight] HF token ok — user: {who.get('name', '?')}")

    for repo_id in ids:
        api.create_repo(repo_id, repo_type="model", exist_ok=True)
        files = api.list_repo_files(repo_id)
        if files:
            action = "DELETE" if clean_repo else "KEEP"
            print(f"[preflight] {repo_id} already contains {len(files)} files.")
            print(f"[preflight] this run will OVERWRITE the model files and "
                  f"{action} previous hour_* checkpoints.")
            print("[preflight] old runs cannot be recovered from the Hub; "
                  "use --no-hf for local-only.")

    os.environ["SLM_HF_PREFLIGHT"] = "1"
    return api


def delete_hour_checkpoints(api, repo_id: str) -> None:
    """Remove previous ``hour_*`` snapshots (clean_repo=true, first push only)."""
    try:
        api.delete_files(repo_id, delete_patterns=["hour_*", "hour_*/*",
                                                   "runs/hour_*", "runs/hour_*/*"])
        print(f"[push] deleted previous hour_* snapshots from {repo_id}")
    except Exception as exc:
        print(f"[push] WARNING: could not clean {repo_id}: {exc}")


def push_folder(local_dir: str, repo_id: str, path_in_repo: str | None = None,
                api=None) -> str | None:
    """Upload a folder; returns the commit id (or None on failure)."""
    from huggingface_hub import HfApi

    api = api or HfApi(token=load_hf_token(required=True))
    kwargs = {"folder_path": local_dir, "repo_id": repo_id}
    if path_in_repo:
        kwargs["path_in_repo"] = path_in_repo
    info = api.upload_folder(**kwargs)
    commit = getattr(info, "commit_id", None)
    print(f"[push] {local_dir} → {repo_id}{'/' + path_in_repo if path_in_repo else ''}"
          f" ({commit})")
    return commit


# Files a previous adapter-only push may have left at the repo root. They must
# not survive next to a merged model: ``AutoModelForCausalLM`` would still load,
# but the repo claims to be a PEFT adapter as well (ambiguous for humans/tools).
_STALE_ROOT_FILES = ("adapter_config.json", "adapter_model.safetensors",
                     "adapter_model.bin", "losses.json")


def push_model_repo(local_dir: str, repo_id: str, api=None) -> str | None:
    """Upload a merged model to the repo root, clearing stale adapter files.

    Only root files are touched; ``hour_*/`` adapter snapshots are preserved.
    """
    from huggingface_hub import HfApi

    api = api or HfApi(token=load_hf_token(required=True))
    info = api.upload_folder(folder_path=local_dir, repo_id=repo_id,
                             delete_patterns=list(_STALE_ROOT_FILES))
    commit = getattr(info, "commit_id", None)
    print(f"[push] {local_dir} → {repo_id} (merged model, {commit})")
    return commit


def append_readme_row(repo_id: str, row: str, header: str | None = None,
                      api=None) -> None:
    """Append one markdown table row to a repo's README (loss tables)."""
    from huggingface_hub import HfApi

    api = api or HfApi(token=load_hf_token(required=True))
    path = api.hf_hub_download(repo_id, "README.md")
    with open(path, "r", encoding="utf-8") as fh:
        text = fh.read()
    if header and header not in text:
        text = text.rstrip() + "\n\n" + header + "\n"
    text = text.rstrip() + "\n" + row + "\n"
    api.upload_file(path_or_fileobj=text.encode("utf-8"), path_in_repo="README.md",
                    repo_id=repo_id)


def checkpoint_then_push(save_fn: Callable, local_dir: str, repo_id: str,
                         *args, api=None, **kwargs):
    """Small shared wrapper: save locally first, then upload (never the reverse)."""
    save_fn(local_dir, *args, **kwargs)
    return push_folder(local_dir, repo_id, api=api)


def push_in_background(fn: Callable, *args, **kwargs) -> threading.Thread:
    """Run an upload in a daemon thread so training keeps going."""
    thread = threading.Thread(target=fn, args=args, kwargs=kwargs, daemon=True)
    thread.start()
    return thread
