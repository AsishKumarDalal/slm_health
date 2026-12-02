"""Re-launch long pipelines detached from the calling terminal.

Kaggle notebooks and Jupyter terminals send ``SIGHUP`` to foreground children
when a browser tab closes, the websocket reconnects, or the user switches tabs,
and a dropped terminal can swallow output. ``run_phases`` already makes work
resumable (per-phase manifests + ``.partial`` checkpoints), but a killed parent
still aborts the current phase.

``relaunch_detached`` spawns ``python -m <module> <argv>`` in a **new session**
with stdin from ``/dev/null`` and stdout/stderr appended to a log file. The child
is immune to SIGHUP on the caller's terminal, keeps running after the caller
returns or disconnects, and can be re-attached with ``tail -f``.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

DETACHED_ENV = "SLM_DETACHED"


def is_detached() -> bool:
    """True when this process was itself spawned by ``relaunch_detached``."""
    return os.environ.get(DETACHED_ENV) == "1"


def relaunch_detached(module: str, argv: list[str],
                      log_path: str | Path) -> bool:
    """Spawn ``python -u -m module argv`` detached; return True if spawned.

    Returns False without doing anything when already running inside a detached
    child (``SLM_DETACHED=1``), so callers can ``if relaunch_detached(...):
    return 0``.
    """
    if is_detached():
        return False

    log = Path(log_path)
    log.parent.mkdir(parents=True, exist_ok=True)

    env = {**os.environ, DETACHED_ENV: "1", "PYTHONUNBUFFERED": "1"}
    with open(log, "ab") as out:
        proc = subprocess.Popen(
            [sys.executable, "-u", "-m", module, *argv],
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # new session: no SIGHUP from our terminal
            env=env,
            cwd=os.getcwd(),
        )

    print(f"[detach] started pid {proc.pid} -> {log}")
    print(f"[detach] follow progress: tail -f {log}")
    print("[detach] phase manifests:  results/phases/*.json")
    return True
