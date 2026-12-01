"""Token-weighted objectives and resumable deterministic CPU training."""

from collections.abc import Callable
import math
from pathlib import Path
from time import perf_counter

import psutil
import torch
from torch import nn
from torch.nn import functional as F

Rows = list[tuple[torch.Tensor, torch.Tensor]]
Batch = Callable[[Rows], tuple[torch.Tensor, torch.Tensor]]


def loss_sum(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="sum")


@torch.inference_mode()
def evaluate(model: nn.Module, rows: Rows, collate: Batch) -> dict:
    model.eval()
    total, count = 0.0, 0
    for start in range(0, len(rows), 32):
        x, y = collate(rows[start:start + 32])
        total += loss_sum(model(x), y).item()
        count += int((y != -100).sum())
    if not count:
        raise ValueError("Evaluation requires at least one target")
    return {"loss": total / count, "perplexity": math.exp(total / count), "tokens": count}


def fit(model: nn.Module, train: Rows, validation: Rows, collate: Batch, *,
        steps: int, lr: float, seed: int, batch_size: int, checkpoint: Path,
        interval: int = 20, resume: bool = False) -> dict:
    if min(steps, batch_size, interval) < 1 or not math.isfinite(lr) or lr <= 0 or not train:
        raise ValueError("Invalid training configuration")
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    rng = torch.Generator().manual_seed(seed)
    signature = {"lr": lr, "seed": seed, "batch_size": batch_size, "interval": interval}
    history = []
    previous, seen, elapsed, running, running_tokens = 0, 0, 0.0, 0.0, 0
    if resume:
        state = torch.load(checkpoint, weights_only=True)
        if state["signature"] != signature or steps < state["step"]:
            raise ValueError("Resume settings do not match checkpoint")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        rng.set_state(state["sampler"])
        torch.set_rng_state(state["rng"])
        previous, seen, elapsed, history = (state[k] for k in ("step", "tokens", "seconds", "history"))
        if previous % interval and previous != steps:
            last = history.pop()
            running, running_tokens = last["training_loss_sum"], last["interval_tokens"]
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    for step in range(previous + 1, steps + 1):
        model.train()
        start = perf_counter()
        indices = torch.randint(len(train), (batch_size,), generator=rng).tolist()
        x, y = collate([train[index] for index in indices])
        count = int((y != -100).sum())
        optimizer.zero_grad(set_to_none=True)
        total = loss_sum(model(x), y)
        (total / count).backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        elapsed += perf_counter() - start
        seen += count
        running += total.item()
        running_tokens += count
        if step % interval == 0 or step == steps:
            history.append({"step": step, "train_loss": running / running_tokens,
                            "training_loss_sum": running, "interval_tokens": running_tokens,
                            "gradient_norm": norm.item(), "tokens": seen,
                            "validation": evaluate(model, validation, collate)})
            running, running_tokens = 0.0, 0
            temp = checkpoint.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "sampler": rng.get_state(), "rng": torch.get_rng_state(),
                        "step": step, "history": history, "tokens": seen, "seconds": elapsed,
                        "signature": signature}, temp)
            temp.replace(checkpoint)
    return {"history": history, "train_step_seconds": elapsed,
            "tokens_per_second": seen / elapsed, "checkpoint_bytes": checkpoint.stat().st_size,
            "process_peak_rss_bytes": peak_rss_bytes()}


def peak_rss_bytes() -> int:
    memory = psutil.Process().memory_info()
    if hasattr(memory, "peak_wset"):
        return memory.peak_wset
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
