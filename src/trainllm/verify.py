"""Validate the minimum evidence emitted by an offline smoke or research run."""

import argparse
import json
import math
from pathlib import Path
import re


def verify(path: Path) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not data["models"] or len(data["source_revision"]) != 40:
        raise ValueError("Missing models or source revision")
    for model in data["models"].values():
        final = model["history"][-1]
        validation = final["validation"]
        if not (final["step"] == data["steps"] and model["parameters"] > 0
                and validation["tokens"] == data["splits"]["validation"]["targets"]
                and model["tokens_per_second"] > 0
                and math.isfinite(final["train_loss"])
                and math.isclose(validation["perplexity"], math.exp(validation["loss"]))):
            raise ValueError("Invalid experiment metrics")


def verify_manifest(path: Path) -> None:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    directory = path.parent
    if not manifest["runs"]:
        raise ValueError("Manifest has no experiments")
    for run in manifest["runs"].values():
        result = directory / run["result"]
        data = json.loads(result.read_text(encoding="utf-8"))
        if not re.fullmatch(r"[0-9a-f]{40}", data["source_revision"]) or not data["command"]:
            raise ValueError(f"Invalid provenance in {result}")
        if "models" in data and "steps" in data:
            verify(result)
        for filename in run["figures"]:
            figure = directory / manifest["figure_directory"] / filename
            with figure.open("rb") as stream:
                if stream.read(8) != bytes.fromhex("89504e470d0a1a0a"):
                    raise ValueError(f"Invalid PNG {figure}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--manifest", action="store_true")
    args = parser.parse_args()
    (verify_manifest if args.manifest else verify)(args.path)
