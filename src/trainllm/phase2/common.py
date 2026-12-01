"""Experiment artifact provenance."""

from dataclasses import asdict, is_dataclass
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

import torch

PHASE1 = "27a1ac4f70cf3628249ef192ba383b6a21883982"
WORK = Path("runs/phase2")


def fingerprint(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=_serialize).encode()).hexdigest()


def _serialize(value: object) -> dict:
    if is_dataclass(value):
        return asdict(value)
    raise TypeError(type(value))


def save(name: str, results: dict) -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    git = lambda *args: subprocess.check_output(["git", *args], text=True).strip()
    artifact = {
        "baseline_revision": PHASE1, "source_revision": git("rev-parse", "HEAD"),
        "source_dirty": bool(git("status", "--porcelain")),
        "command": subprocess.list2cmdline(["python", "-m", sys.modules["__main__"].__spec__.name,
                                           *sys.argv[1:]]),
        "system": platform.system(), "python": platform.python_version(),
        "torch": str(torch.__version__), "cuda_runtime": torch.version.cuda,
        **results,
    }
    (WORK / f"{name}.json").write_text(json.dumps(artifact, indent=2, allow_nan=False) + "\n",
                                        encoding="utf-8")
