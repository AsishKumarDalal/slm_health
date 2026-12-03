"""Runtime workarounds for broken optional dependencies on shared GPU hosts.

Kaggle images sometimes ship a ``torchvision`` build that does not match the
installed ``torch`` ABI. Importing it raises ``RuntimeError: operator
torchvision::nms does not exist``. Transformers then fails while importing a
text model because its vision utilities are imported eagerly.

``timm`` is the usual trigger: ``transformers.models.timm_wrapper`` imports
``timm.data`` whenever ``is_timm_available()`` is true, and ``timm`` imports
``torchvision``. Hiding only ``torchvision`` is therefore not enough — the
``is_timm_available`` gate must be forced off as well.

This project is text-only. When torchvision is broken, hide it (and timm) from
Transformers before the first model import so Qwen/IndicTrans continue to work.
"""

from __future__ import annotations

import sys

_STATE: bool | None = None


def _torchvision_imports() -> bool:
    """True when the installed torchvision actually imports cleanly."""
    try:
        import torchvision  # noqa: F401
    except Exception:
        return False
    return True


def _patch_transformers_availability() -> bool:
    """Force torchvision/timm to look unavailable inside Transformers."""
    import transformers
    import transformers.utils as tf_utils
    import transformers.utils.import_utils as tf_imports

    def unavailable(*_args, **_kwargs) -> bool:
        return False

    for module in (tf_imports, tf_utils, transformers):
        for name in ("is_torchvision_available", "is_timm_available"):
            if hasattr(module, name):
                setattr(module, name, unavailable)
    # Keep the cached flags consistent for code that reads them directly.
    for name in ("_torchvision_available", "_timm_available"):
        if hasattr(tf_imports, name):
            setattr(tf_imports, name, False)
    return True


def disable_broken_torchvision() -> bool:
    """Return True when a broken torchvision was disabled for Transformers.

    A working torchvision is left untouched. The check is cached after the first
    call. Importing this module is cheap and does not touch torch/transformers.
    """
    global _STATE
    if _STATE is not None:
        return _STATE

    if _torchvision_imports():
        _STATE = False
        return _STATE

    try:
        import importlib.util

        if "transformers" not in sys.modules:
            original_find_spec = importlib.util.find_spec

            def _find_spec(name, *args, **kwargs):
                # Both packages are vision-only for this project. Hiding timm
                # stops the eager `from timm.data import ...` in the config.
                if name in ("torchvision", "timm"):
                    return None
                return original_find_spec(name, *args, **kwargs)

            importlib.util.find_spec = _find_spec
            try:
                import transformers  # noqa: F401
            finally:
                importlib.util.find_spec = original_find_spec

        _patch_transformers_availability()
    except Exception:
        _STATE = False
        return _STATE

    print("[compat] broken torchvision detected; hid torchvision/timm from "
          "text-only Transformers imports")
    _STATE = True
    return _STATE
