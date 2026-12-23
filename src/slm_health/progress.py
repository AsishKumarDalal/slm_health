"""Notebook-safe progress bars (no tqdm).

Inside a Jupyter/Kaggle kernel the bar is a single ``IPython.display.Pretty``
output updated in place via ``display_id``, so tqdm's widget/auto bar cannot
break the notebook output. Outside a kernel (terminal, tests, a detached
subprocess with redirected logs) it falls back to a plain ``\\r`` line.

Public API (kept compatible with the old tqdm wrapper):
    doc_bar(iterable=None, total=None, desc="", unit=" doc", unit_scale=True)
    hour_budget_bar(max_hours, desc="budget")
    pbar(iterable, total=None, every=0.5)   # the minimal generator form
"""

from __future__ import annotations

import sys
import time
from typing import Iterable, Iterator


def _notebook_backend():
    """Return (display, Pretty) only inside a Jupyter/Kaggle kernel."""
    try:
        from IPython import get_ipython

        shell = get_ipython()
        if shell is None or "IPKernelApp" not in getattr(shell, "config", {}):
            return None, None
        from IPython.display import Pretty, display

        return display, Pretty
    except Exception:
        return None, None


class ProgressBar:
    """tqdm-like bar rendered with ``IPython.display`` in notebooks.

    Supports iteration (``for x in bar``) and manual ``update(n)``/``close()``.
    Refreshes at most every ``every`` seconds and always on close.
    """

    WIDTH = 30

    def __init__(self, iterable: Iterable | None = None,
                 total: int | float | None = None, desc: str = "",
                 unit: str = " it", every: float = 0.5, **_: object):
        self.iterable = iterable
        if total is None and iterable is not None and hasattr(iterable, "__len__"):
            try:
                total = len(iterable)  # type: ignore[arg-type]
            except TypeError:
                total = None
        self.total = total
        self.desc = desc
        self.unit = unit
        self.every = every
        self.n = 0
        self.start = self.last = time.time()
        self._closed = False
        self._plain_len = 0
        self._display, self._Pretty = _notebook_backend()
        self._handle = None
        if self._display is not None:
            self._show()  # show 0/total immediately in notebooks

    # -- formatting ------------------------------------------------------- #
    def _text(self) -> str:
        elapsed = max(time.time() - self.start, 1e-9)
        if self.unit.strip() == "h":
            total = float(self.total or 0)
            frac = min(self.n / total, 1.0) if total else 0.0
            body = (f"[{'█' * int(self.WIDTH * frac):<{self.WIDTH}}] "
                    f"{self.n:.2f}/{total:.2f}h {frac:.0%}")
            body += f" | {elapsed:.0f}s"
        else:
            unit = (self.unit or "it").strip() or "it"
            if self.total:
                frac = min(self.n / self.total, 1.0)
                body = (f"[{'█' * int(self.WIDTH * frac):<{self.WIDTH}}] "
                        f"{self.n}/{self.total} {frac:.0%}")
            else:
                body = f"{self.n} {unit}"
            body += f" | {self.n / elapsed:.1f} {unit}/s | {elapsed:.0f}s"
        return f"{self.desc} | {body}" if self.desc else body

    # -- rendering -------------------------------------------------------- #
    def _show(self, final: bool = False) -> None:
        text = self._text()
        if self._display is not None:
            if self._handle is None:
                self._handle = self._display(self._Pretty(text), display_id=True)
            else:
                self._handle.update(self._Pretty(text))
            return
        pad = max(0, self._plain_len - len(text))
        sys.stdout.write("\r" + text + " " * pad + ("\n" if final else ""))
        sys.stdout.flush()
        self._plain_len = 0 if final else len(text)

    def _tick(self) -> None:
        now = time.time()
        if not self.every or now - self.last >= self.every:
            self._show()
            self.last = now

    # -- tqdm-like API ---------------------------------------------------- #
    def update(self, n: int | float = 1) -> None:
        self.n += n
        self._tick()

    def set_postfix_str(self, *args: object, **kwargs: object) -> None:
        return None

    def refresh(self) -> None:
        self._show()

    def close(self) -> None:
        if self._closed:
            return
        self._show(final=True)
        self._closed = True

    def __iter__(self) -> Iterator:
        if self.iterable is None:
            return
        try:
            for item in self.iterable:
                self.n += 1
                yield item
                self._tick()
        finally:
            self.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def doc_bar(iterable: Iterable | None = None, total: int | None = None,
            desc: str = "", unit: str = " doc", unit_scale: bool = True,
            every: float = 0.5) -> ProgressBar:
    """Row/doc bar: shows rows and rows/second."""
    return ProgressBar(iterable, total=total, desc=desc, unit=unit, every=every)


def hour_budget_bar(max_hours: float, desc: str = "budget",
                    every: float = 0.5) -> ProgressBar:
    """Wall-clock budget bar: shows hours consumed and percentage."""
    return ProgressBar(total=max_hours, desc=desc, unit="h", every=every)


def pbar(it: Iterable, total: int | None = None, every: float = 0.5,
         **kwargs: object) -> ProgressBar:
    """Minimal generator form: ``for x in pbar(items): ...``."""
    return ProgressBar(it, total=total, every=every, **kwargs)
