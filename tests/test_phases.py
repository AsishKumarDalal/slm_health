import json

import pytest

from src.slm_health.phases import (
    Phase, PhaseBlocked, check_phase, hash_config, run_phases,
)


def _phase(tmp_path, name="data_x", stage="data", out_name="out.txt",
           inputs=(), external=(), calls=None):
    out = tmp_path / out_name

    def run():
        if calls is not None:
            calls.append(name)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("done", encoding="utf-8")

    return Phase(name=name, stage=stage, run=run, outputs=[out],
                 inputs=list(inputs), external_inputs=list(external))


def test_runs_then_skips(tmp_path):
    calls: list[str] = []
    p = _phase(tmp_path, calls=calls)
    manifests = tmp_path / "phases"

    res = run_phases([p], manifest_dir=manifests)
    assert res["ran"] == ["data_x"] and calls == ["data_x"]
    manifest = json.loads((manifests / "data_x.json").read_text())
    assert manifest["status"] == "done"
    assert manifest["outputs"] == [str(p.outputs[0])]

    res = run_phases([p], manifest_dir=manifests)
    assert res["skipped"] == ["data_x"] and calls == ["data_x"]


def test_missing_output_reruns(tmp_path):
    calls: list[str] = []
    p = _phase(tmp_path, calls=calls)
    manifests = tmp_path / "phases"
    run_phases([p], manifest_dir=manifests)
    p.outputs[0].unlink()
    run_phases([p], manifest_dir=manifests)
    assert calls == ["data_x", "data_x"]
    assert p.outputs[0].exists()


def test_changed_input_is_stale(tmp_path):
    calls: list[str] = []
    inp = tmp_path / "in.txt"
    inp.write_text("v1")
    p = _phase(tmp_path, inputs=[inp], calls=calls)
    manifests = tmp_path / "phases"
    run_phases([p], manifest_dir=manifests)
    assert check_phase(p, manifests)[0] == "DONE"

    inp.write_text("v2-longer")
    assert check_phase(p, manifests)[0] == "STALE"
    run_phases([p], manifest_dir=manifests)
    assert calls == ["data_x", "data_x"]


def test_config_change_is_stale(tmp_path):
    p = _phase(tmp_path)
    manifests = tmp_path / "phases"
    run_phases([p], manifest_dir=manifests, config_sha=hash_config({"a": 1}))
    assert check_phase(p, manifests, hash_config({"a": 1}))[0] == "DONE"
    assert check_phase(p, manifests, hash_config({"a": 2}))[0] == "STALE"


def test_missing_external_input_blocks(tmp_path):
    missing = tmp_path / "handwritten.jsonl"
    p = _phase(tmp_path, external=[missing])
    with pytest.raises(PhaseBlocked, match="missing hand-written input"):
        run_phases([p], manifest_dir=tmp_path / "phases")
    assert not p.outputs[0].exists()


def test_force_stage_reruns(tmp_path):
    calls: list[str] = []
    p = _phase(tmp_path, calls=calls)
    manifests = tmp_path / "phases"
    run_phases([p], manifest_dir=manifests)
    run_phases([p], manifest_dir=manifests, force_stages={"data"})
    assert calls == ["data_x", "data_x"]


def test_only_and_dry_run(tmp_path):
    calls: list[str] = []
    data = _phase(tmp_path, name="d", stage="data", out_name="d.txt", calls=calls)
    model = _phase(tmp_path, name="m", stage="model", out_name="m.txt", calls=calls)
    manifests = tmp_path / "phases"

    res = run_phases([data, model], only="model", manifest_dir=manifests)
    assert res["ran"] == ["m"] and calls == ["m"]

    planned = _phase(tmp_path, name="p", stage="eval", out_name="p.txt", calls=calls)
    res = run_phases([planned], manifest_dir=manifests, dry_run=True)
    assert res["planned"] == ["p"] and not planned.outputs[0].exists()


def test_failure_writes_failed_manifest(tmp_path):
    out = tmp_path / "never.txt"

    def boom():
        raise RuntimeError("kaboom")

    p = Phase(name="bad", stage="data", run=boom, outputs=[out])
    manifests = tmp_path / "phases"
    with pytest.raises(RuntimeError, match="kaboom"):
        run_phases([p], manifest_dir=manifests)
    manifest = json.loads((manifests / "bad.json").read_text())
    assert manifest["status"] == "failed"
    assert "kaboom" in manifest["error"]
