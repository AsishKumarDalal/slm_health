import subprocess
import sys
import types
from pathlib import Path

import src.slm_health.compat as compat

REPO = Path(__file__).resolve().parents[1]


def _fake_transformers(monkeypatch, available=True):
    transformers = types.ModuleType("transformers")
    utils = types.ModuleType("transformers.utils")
    imports = types.ModuleType("transformers.utils.import_utils")
    transformers.utils = utils
    utils.import_utils = imports

    for module in (transformers, utils, imports):
        module.is_torchvision_available = lambda: available
        module.is_timm_available = lambda: available
    imports._torchvision_available = available
    imports._timm_available = available

    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "transformers.utils", utils)
    monkeypatch.setitem(sys.modules, "transformers.utils.import_utils", imports)
    return transformers, utils, imports


def test_working_torchvision_is_left_alone(monkeypatch):
    monkeypatch.setattr(compat, "_STATE", None)
    monkeypatch.setitem(sys.modules, "torchvision", types.ModuleType("torchvision"))
    _, _, imports = _fake_transformers(monkeypatch)

    assert compat.disable_broken_torchvision() is False
    assert imports.is_torchvision_available() is True
    assert imports.is_timm_available() is True
    assert imports._torchvision_available is True


def test_broken_torchvision_is_hidden_from_transformers(monkeypatch):
    monkeypatch.setattr(compat, "_STATE", None)
    # None in sys.modules makes `import torchvision` raise ImportError.
    monkeypatch.setitem(sys.modules, "torchvision", None)
    transformers, utils, imports = _fake_transformers(monkeypatch)

    assert compat.disable_broken_torchvision() is True
    assert transformers.is_torchvision_available() is False
    assert utils.is_torchvision_available() is False
    assert imports.is_torchvision_available() is False
    assert imports._torchvision_available is False
    # timm imports torchvision, so it must look unavailable too
    assert transformers.is_timm_available() is False
    assert utils.is_timm_available() is False
    assert imports.is_timm_available() is False
    assert imports._timm_available is False


def test_timm_wrapper_imports_with_broken_torchvision(tmp_path):
    """Regression: sentence-transformers imports TimmWrapperConfig eagerly.

    Simulate the Kaggle image by shadowing the real torchvision with a package
    that raises the ABI error at import time; compat must keep the text-only
    Transformers import working.
    """
    pkg = tmp_path / "torchvision"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        "raise RuntimeError('operator torchvision::nms does not exist')\n")
    script = f"""
import sys
sys.path.insert(0, {str(tmp_path)!r})
from src.slm_health.compat import disable_broken_torchvision
assert disable_broken_torchvision() is True
from transformers import TimmWrapperConfig
print("loaded", TimmWrapperConfig.__name__)
"""
    out = subprocess.run([sys.executable, "-c", script], cwd=REPO,
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "loaded TimmWrapperConfig" in out.stdout
