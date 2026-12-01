"""Validate the minimum evidence emitted by an offline smoke or research run."""

import json
import math
from pathlib import Path
import sys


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


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
