import sys
import types

import src.slm_health.compat as compat


def _fake_transformers(monkeypatch, available=True):
    transformers = types.ModuleType("transformers")
    utils = types.ModuleType("transformers.utils")
    imports = types.ModuleType("transformers.utils.import_utils")
    transformers.utils = utils
    utils.import_utils = imports

    for module in (transformers, utils, imports):
        module.is_torchvision_available = lambda: available
    imports._torchvision_available = available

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
