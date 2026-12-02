"""Detached re-launch: survive terminal/tab disconnects."""

import subprocess
import sys

from src.slm_health import detach


def test_detached_child_does_not_relaunch(monkeypatch, tmp_path):
    monkeypatch.setenv(detach.DETACHED_ENV, "1")
    called = []
    monkeypatch.setattr(subprocess, "Popen",
                        lambda *a, **k: called.append((a, k)))

    spawned = detach.relaunch_detached(
        "src.pipeline", ["--config", "x.yaml"], tmp_path / "x.log")

    assert spawned is False
    assert called == []


def test_relaunch_spawns_new_session_with_log(monkeypatch, tmp_path):
    monkeypatch.delenv(detach.DETACHED_ENV, raising=False)
    log = tmp_path / "runs" / "pipeline.log"
    captured = {}

    class FakePopen:
        def __init__(self, cmd, **kwargs):
            captured["cmd"] = cmd
            captured["kwargs"] = kwargs
            self.pid = 4242

    monkeypatch.setattr(subprocess, "Popen", FakePopen)

    spawned = detach.relaunch_detached(
        "src.pipeline", ["--config", "x.yaml", "--no-hf"], log)

    assert spawned is True
    assert captured["cmd"][0] == sys.executable
    assert captured["cmd"][1:] == [
        "-u", "-m", "src.pipeline", "--config", "x.yaml", "--no-hf"]
    kw = captured["kwargs"]
    assert kw["start_new_session"] is True
    assert kw["stdin"] == subprocess.DEVNULL
    assert kw["stderr"] == subprocess.STDOUT
    assert kw["stdout"].name == str(log)
    assert kw["env"][detach.DETACHED_ENV] == "1"
    assert kw["env"]["PYTHONUNBUFFERED"] == "1"
    assert log.exists()  # created for append


def test_is_detached(monkeypatch):
    monkeypatch.delenv(detach.DETACHED_ENV, raising=False)
    assert detach.is_detached() is False
    monkeypatch.setenv(detach.DETACHED_ENV, "1")
    assert detach.is_detached() is True
