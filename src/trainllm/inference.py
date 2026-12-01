"""Seeded decoding and cache timing with a bounded context."""

from time import perf_counter

import torch
from torch import nn


def select(logits: torch.Tensor, temperature: float, top_k: int | None,
           top_p: float, rng: torch.Generator) -> torch.Tensor:
    if temperature == 0:
        return logits.argmax(-1, keepdim=True)
    scores, order = (logits / temperature).sort(dim=-1, descending=True)
    if top_k is not None:
        scores[:, top_k:] = -torch.inf
    probs = scores.softmax(-1)
    probs = probs.masked_fill(probs.cumsum(-1) - probs >= top_p, 0)
    return order.gather(-1, torch.multinomial(probs, 1, generator=rng))


@torch.inference_mode()
def generate(model: nn.Module, prompt: torch.Tensor, steps: int, *, context: int,
             temperature: float = 0, top_k: int | None = None, top_p: float = 1,
             seed: int = 1729, cached: bool = False) -> tuple[torch.Tensor, dict]:
    if (not 0 < prompt.size(1) <= context or steps < 1 or temperature < 0
            or not 0 < top_p <= 1 or (top_k is not None and top_k < 1)):
        raise ValueError("Invalid decoding configuration")
    rng = torch.Generator(device=prompt.device).manual_seed(seed)
    output = prompt
    state = None
    durations = []
    prefill_ms = 0.0
    for _ in range(steps):
        start = perf_counter()
        if cached:
            reuse = state is not None and state[0][0].size(-2) < context
            inputs = output[:, -1:] if reuse else output[:, -context:]
            scores, state = model.forward_cached(inputs, state if reuse else None)
        else:
            scores = model(output[:, -context:])
        if not durations:
            prefill_ms = 1000 * (perf_counter() - start)
        token = select(scores[:, -1, :], temperature, top_k, top_p, rng)
        output = torch.cat((output, token), dim=1)
        durations.append(1000 * (perf_counter() - start))
    return output, {
        "prefill_ms": prefill_ms, "ttft_ms": durations[0], "decode_ms": sum(durations[1:]),
        "inter_token_ms": sum(durations[1:]) / max(1, steps - 1),
        "tokens_per_second": 1000 * steps * prompt.size(0) / sum(durations),
        "cache_bytes": sum(t.numel() * t.element_size() for pair in state for t in pair)
        if state is not None else 0,
    }
