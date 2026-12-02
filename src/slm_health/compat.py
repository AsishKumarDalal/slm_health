"""Runtime workarounds for broken optional dependencies on shared GPU hosts.

Kaggle images sometimes ship a ``torchvision`` build that does not match the
installed ``torch`` ABI. Importing it raises ``RuntimeError: operator
torchvision::nms does not exist``. Transformers then fails while importing a
text model because its vision utilities are imported eagerly.

This project is text-only. When torchvision is broken, hide it from Transformers
before the first model import so Qwen/IndicTrans continue to work.
"""

from __future__ import annotations

import sys

_STATE: bool | None = None


def disable_broken_torchvision() -> bool:
    """Return True when a broken torchvision was disabled for Transformers.

    A working torchvision is left untouched. The check is cached after the first
    call. Importing this module is cheap and does not touch torch/transformers.
    """
    global _STATE
    if _STATE is not None:
        return _STATE

    try:
        import torchvision  # noqa: F401
    except Exception:
        pass
    else:
        _STATE = False
        return _STATE

    try:
        import importlib.util

        if "transformers" not in sys.modules:
            original_find_spec = importlib.util.find_spec

            def _find_spec(name, *args, **kwargs):
                if name == "torchvision":
                    return None
                return original_find_spec(name, *args, **kwargs)

            importlib.util.find_spec = _find_spec
            try:
                import transformers  # noqa: F401
            finally:
                importlib.util.find_spec = original_find_spec

        import transformers
        import transformers.utils as tf_utils
        import transformers.utils.import_utils as tf_imports

        unavailable = lambda: False  # noqa: E731
        for module in (tf_imports, tf_utils, transformers):
            if hasattr(module, "is_torchvision_available"):
                module.is_torchvision_available = unavailable
        tf_imports._torchvision_available = False
    except Exception:
        _STATE = False
        return _STATE

    print("[compat] broken torchvision detected; disabled it for text-only "
          "Transformers imports")
    _STATE = True
    return _STATE
