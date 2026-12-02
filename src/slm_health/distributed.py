"""Automatic multi-GPU launch (no torchrun flags in the notebook).

If two GPUs are visible, re-run this module with ``torch.distributed.run`` in a
fresh child process; otherwise call the training function directly. Fresh
interpreters avoid the bitsandbytes/CUDA fork problems of notebook launchers.

Torch is imported lazily so this module imports on the CPU-only dev box.
"""

from __future__ import annotations

import os
import subprocess
import sys
from typing import Callable


def local_rank() -> int:
    """Rank on this node (0 when running single-process)."""
    return int(os.environ.get("LOCAL_RANK", 0))


def visible_gpu_count() -> int:
    try:
        import torch  # lazy
    except ImportError:
        return 0
    try:
        return int(torch.cuda.device_count())
    except Exception:
        return 0


def gpu_names() -> list[str]:
    try:
        import torch  # lazy
    except ImportError:
        return []
    try:
        return [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:
        return []


def in_ddp_worker() -> bool:
    return "LOCAL_RANK" in os.environ or os.environ.get("SLM_DDP_LAUNCHED") == "1"


def run_on_all_gpus(train_fn: Callable, *args, module: str,
                    child_args: list[str] | None = None, **kwargs):
    """Run ``train_fn`` on 1 GPU directly, or launch a 2-worker DDP child.

    Keyword args are used only in the direct (single-GPU) path; the DDP child
    re-enters ``module``'s ``main`` and rebuilds them from argv/config.
    """
    n = visible_gpu_count()
    if n <= 1 or in_ddp_worker():
        return train_fn(*args, **kwargs)

    if not module:
        raise ValueError("module is required to launch the DDP child")

    args = list(sys.argv[1:] if child_args is None else child_args)
    cmd = [
        sys.executable, "-m", "torch.distributed.run",
        "--standalone", "--nproc_per_node", str(n),
        "--module", module, *args,
    ]
    print(f"GPUs visible: {n}  ({', '.join(gpu_names())})")
    print(f"[ddp] launching: {' '.join(cmd)}")
    subprocess.run(cmd, check=True, env={**os.environ, "SLM_DDP_LAUNCHED": "1"})
    return None
