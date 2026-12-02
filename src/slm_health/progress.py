"""Notebook-safe progress bars.

``tqdm.auto`` renders an HTML widget in a notebook and plain text in a terminal.
tqdm is optional so the dev box can import this module without it.
"""

from __future__ import annotations

from typing import Iterable, Iterator


class _NullBar:
    """Minimal stand-in with the tqdm API used by our scripts."""

    def __init__(self, iterable=None, total: int | float | None = None, **_: object):
        self.iterable = iterable
        self.total = total
        self.n = 0

    def __iter__(self) -> Iterator:
        if self.iterable is None:
            return iter(())
        for item in self.iterable:
            self.n += 1
            yield item

    def update(self, n: int = 1) -> None:
        self.n += n

    def set_postfix_str(self, *args: object, **kwargs: object) -> None:
        return None

    def close(self) -> None:
        return None

    def __enter__(self):
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _tqdm():
    try:
        from tqdm.auto import tqdm  # lazy: not installed on the dev box

        return tqdm
    except ImportError:
        return None


def doc_bar(iterable: Iterable | None = None, total: int | None = None,
            desc: str = "", unit: str = " doc", unit_scale: bool = True):
    """Row/doc bar: shows rows and rows/second."""
    tqdm = _tqdm()
    if tqdm is None:
        return _NullBar(iterable, total)
    return tqdm(iterable, total=total, desc=desc, unit=unit, unit_scale=unit_scale)


def hour_budget_bar(max_hours: float, desc: str = "budget"):
    """Bar 1 of training: percentage of the wall-clock budget consumed."""
    tqdm = _tqdm()
    if tqdm is None:
        return _NullBar(total=max_hours)
    fmt = "{l_bar}{bar}| {n:.2f}/{total}h {percentage:3.0f}% [{elapsed}<{remaining}]"
    return tqdm(total=max_hours, desc=desc, unit="h", bar_format=fmt)
