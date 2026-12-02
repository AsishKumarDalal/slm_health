"""Resumable phase runner shared by ``src.pipeline`` and ``src.cpt_pipeline``.

A phase is "done" only when its manifest says so, every declared output exists
and is non-empty, every declared input still has the recorded size+mtime, and
the config hash still matches. Anything else reruns.

Pure stdlib — no torch — so the RUN/SKIP logic is unit-tested on the dev box.
"""

from __future__ import annotations

import hashlib
import json
import platform
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

from .data_utils import exists_nonempty, file_sig, write_json

STAGES = ("data", "model", "eval")


class PhaseBlocked(RuntimeError):
    """A phase cannot run because a hand-written input or prerequisite is missing."""


@dataclass
class Phase:
    name: str
    stage: str
    run: Callable[[], None]
    outputs: list[Path]
    inputs: list[Path] = field(default_factory=list)
    external_inputs: list[Path] = field(default_factory=list)
    requires: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.stage not in STAGES:
            raise ValueError(f"{self.name}: stage must be one of {STAGES}, got {self.stage!r}")
        self.outputs = [Path(p) for p in self.outputs]
        self.inputs = [Path(p) for p in self.inputs]
        self.external_inputs = [Path(p) for p in self.external_inputs]
        self.requires = list(self.requires)


def manifest_path(manifest_dir: str | Path, name: str) -> Path:
    return Path(manifest_dir) / f"{name}.json"


def hash_config(config: dict | str | Path | None) -> str | None:
    """Stable hash of a config dict or YAML/JSON file (None when no config)."""
    if config is None:
        return None
    if isinstance(config, (str, Path)):
        raw = Path(config).read_bytes()
    else:
        raw = json.dumps(config, sort_keys=True, default=str).encode()
    return hashlib.sha256(raw).hexdigest()


def _sig(path: Path) -> list[int]:
    """Size+mtime for a file; count+size+mtime for a directory."""
    if path.is_dir():
        files = [p for p in path.rglob("*") if p.is_file()]
        total = sum(p.stat().st_size for p in files)
        newest = max((p.stat().st_mtime_ns for p in files), default=0)
        return [len(files), int(total), int(newest)]
    return file_sig(path)


def check_phase(phase: Phase, manifest_dir: str | Path,
                config_sha: str | None = None,
                done_phases: Iterable[str] = ()) -> tuple[str, str]:
    """Return ``(status, reason)`` with status in DONE/MISSING/INCOMPLETE/STALE/BLOCKED."""
    done = set(done_phases)
    for req in phase.requires:
        if req not in done:
            return "BLOCKED", f"requires phase {req!r} to be done first"

    for ext in phase.external_inputs:
        if not exists_nonempty(ext):
            return "BLOCKED", (
                f"missing hand-written input: {ext} — create it first "
                f"(see plan/code.md)"
            )

    path = manifest_path(manifest_dir, phase.name)
    if not path.exists():
        return "MISSING", "no manifest"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        return "INCOMPLETE", f"unreadable manifest ({exc})"
    if data.get("status") != "done":
        return "INCOMPLETE", f"manifest status={data.get('status')!r}"
    if config_sha is not None and data.get("config_sha") != config_sha:
        return "STALE", "config changed"

    for out in phase.outputs:
        if not exists_nonempty(out):
            return "INCOMPLETE", f"missing/empty output: {out}"

    recorded = data.get("inputs", {})
    for inp in phase.inputs:
        if not inp.exists():
            return "STALE", f"declared input disappeared: {inp}"
        if recorded.get(str(inp)) != _sig(inp):
            return "STALE", f"input changed: {inp}"
    return "DONE", ""


def _write_manifest(manifest_dir: str | Path, phase: Phase, status: str,
                    started: float, config_sha: str | None,
                    error: str | None = None) -> None:
    finished = time.time()
    payload = {
        "phase": phase.name,
        "stage": phase.stage,
        "status": status,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(started)),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(finished)),
        "duration_s": round(finished - started, 3),
        "outputs": [str(p) for p in phase.outputs],
        "inputs": {str(p): _sig(p) for p in phase.inputs if p.exists()},
        "config_sha": config_sha,
        "host": platform.node(),
    }
    if error:
        payload["error"] = error
    write_json(manifest_path(manifest_dir, phase.name), payload)


def run_phases(phases: Sequence[Phase], force_stages: Iterable[str] = (),
               only: str | None = None, dry_run: bool = False,
               manifest_dir: str | Path = "results/phases",
               config_sha: str | None = None) -> dict:
    """Run/skip phases in order. Returns ``{"ran": [...], "skipped": [...], "planned": [...]}``.

    ``only`` runs a single stage; ``force_stages`` reruns matching stages even if
    done. A failure writes a ``failed`` manifest and re-raises.
    """
    if only is not None and only not in STAGES:
        raise ValueError(f"--only must be one of {STAGES}")
    forced = set(force_stages)
    Path(manifest_dir).mkdir(parents=True, exist_ok=True)

    selected = [p for p in phases if only is None or p.stage == only]
    done: set[str] = set()
    result: dict[str, list[str]] = {"ran": [], "skipped": [], "planned": []}

    for phase in selected:
        status, reason = check_phase(phase, manifest_dir, config_sha, done)
        if status == "BLOCKED":
            print(f"[phase] {phase.name:<14} BLOCKED → {reason}")
            raise PhaseBlocked(reason)
        if status == "DONE" and phase.stage not in forced:
            print(f"[phase] {phase.name:<14} done    → SKIP")
            done.add(phase.name)
            result["skipped"].append(phase.name)
            continue

        label = f"{phase.name:<14} {status.lower():<7} → RUN"
        if reason:
            label += f"  ({reason})"
        print(f"[phase] {label}")
        if dry_run:
            result["planned"].append(phase.name)
            continue

        started = time.time()
        try:
            phase.run()
            missing = [p for p in phase.outputs if not exists_nonempty(p)]
            if missing:
                raise RuntimeError(
                    f"phase {phase.name!r} finished but outputs are missing/empty: "
                    f"{[str(p) for p in missing]}"
                )
        except Exception as exc:
            _write_manifest(manifest_dir, phase, "failed", started, config_sha,
                            error=f"{type(exc).__name__}: {exc}")
            print(f"[phase] {phase.name:<14} FAILED  → {exc}")
            raise
        _write_manifest(manifest_dir, phase, "done", started, config_sha)
        print(f"[phase] {phase.name:<14} done    → (written)")
        done.add(phase.name)
        result["ran"].append(phase.name)

    return result
