"""Small training helpers shared by SFT and CPT (no torch at import time).

Pure helpers (batch math, checkpoint discovery, log payloads) are unit-tested on
the CPU box; ``make_hour_callback`` builds a ``TrainerCallback`` lazily.
"""

from __future__ import annotations

import math
import time
from pathlib import Path


def effective_batch(per_device: int, grad_accum: int, n_gpus: int) -> int:
    """Effective batch; double grad-accum on 1 GPU to keep it constant."""
    grad_accum = grad_accum * 2 if n_gpus <= 1 else grad_accum
    return per_device * grad_accum * max(1, n_gpus)


def adjusted_grad_accum(grad_accum: int, n_gpus: int) -> int:
    return grad_accum * 2 if n_gpus <= 1 else grad_accum


def warmup_steps_for(n_rows: int, per_device: int, grad_accum: int, n_gpus: int,
                     epochs: float, ratio: float) -> int:
    """Translate ``warmup_ratio`` into steps.

    Transformers 5.x removed ``warmup_ratio`` from ``TrainingArguments`` (4.x
    accepted it), so compute the step count ourselves and pass ``warmup_steps``,
    which both versions accept.
    """
    if ratio <= 0 or n_rows <= 0:
        return 0
    per_step = max(1, per_device * grad_accum * max(1, n_gpus))
    total_steps = max(1, int(math.ceil(math.ceil(n_rows / per_step) * epochs)))
    return max(1, int(round(total_steps * ratio)))


def latest_checkpoint(runs_dir: str | Path) -> str | None:
    """Highest-numbered ``hour_*`` checkpoint, or None."""
    root = Path(runs_dir)
    if not root.exists():
        return None
    ckpts = [p for p in root.glob("hour_*") if p.is_dir()]
    if not ckpts:
        return None
    return str(sorted(ckpts, key=lambda p: p.name)[-1])


def should_stop(elapsed_hours: float, max_hours: float) -> bool:
    return elapsed_hours >= max_hours


def library_versions() -> dict:
    out = {}
    for name in ("torch", "transformers", "peft", "trl", "datasets", "bitsandbytes"):
        try:
            module = __import__(name)
            out[name] = getattr(module, "__version__", "?")
        except ImportError:
            out[name] = None
    return out


def make_hour_callback(max_hours: float, push_every_hours: float, on_push):
    """Hour-budget stop + periodic push callback (built lazily).

    Progress itself is Trainer's single step-based bar (step/total_steps).
    """
    from .compat import disable_broken_torchvision

    disable_broken_torchvision()
    from transformers import TrainerCallback

    class HourBudgetCallback(TrainerCallback):
        def __init__(self):
            self.start = time.monotonic()
            self.last_push = self.start
            self.stopped = False

        def elapsed_hours(self) -> float:
            return (time.monotonic() - self.start) / 3600.0

        def on_step_end(self, args, state, control, **kwargs):
            hours = self.elapsed_hours()
            if should_stop(hours, max_hours) and not self.stopped:
                self.stopped = True
                control.should_training_stop = True
                print(f"[budget] {hours:.2f}h >= max_hours={max_hours} — stopping cleanly")
            return control

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if not state.is_world_process_zero:
                return control
            hours = self.elapsed_hours()
            if (hours - self._last_push_hours()) >= push_every_hours:
                self.last_push = time.monotonic()
                on_push(state.global_step, metrics or {})
            return control

        def _last_push_hours(self) -> float:
            return (self.last_push - self.start) / 3600.0

    return HourBudgetCallback()


def make_progress_callback(desc: str = "train"):
    """Step-based training bar via ``slm_health.progress`` (no tqdm/Trainer bar).

    Trainer's own tqdm bar is disabled in the SFT/CPT scripts; this callback
    draws ``global_step / max_steps`` on rank 0 with the notebook-safe bar.
    """
    from .compat import disable_broken_torchvision
    from .progress import doc_bar

    disable_broken_torchvision()
    from transformers import TrainerCallback

    class StepProgressCallback(TrainerCallback):
        def __init__(self):
            self.bar = None

        def on_train_begin(self, args, state, control, **kwargs):
            if not getattr(state, "is_world_process_zero", True):
                return control
            total = int(state.max_steps) if getattr(state, "max_steps", 0) else None
            self.bar = doc_bar(total=total, desc=desc, unit=" step")
            step = int(getattr(state, "global_step", 0) or 0)
            if step:
                self.bar.update(step)
            return control

        def on_step_end(self, args, state, control, **kwargs):
            if self.bar is not None and getattr(state, "is_world_process_zero", True):
                step = int(getattr(state, "global_step", 0) or 0)
                delta = step - self.bar.n
                if delta > 0:
                    self.bar.update(delta)
            return control

        def on_train_end(self, args, state, control, **kwargs):
            if self.bar is not None:
                self.bar.close()
                self.bar = None
            return control

    return StepProgressCallback()
