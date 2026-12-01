"""Synchronized, matched CPU and CUDA training with precision smoke tests."""

import argparse
from contextlib import nullcontext
from time import perf_counter

import torch

from trainllm.data import Alphabet, batch, documents, windows
from trainllm.model import Config, Decoder
from trainllm.phase2.common import fingerprint, save
from trainllm.training import loss_sum, peak_rss_bytes


def run(device: torch.device, precision: str, steps: int) -> dict:
    cuda = device.type == "cuda"
    dtype = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[precision]
    if not cuda and dtype is not None:
        raise ValueError("CPU reference uses FP32")
    def sync():
        if cuda:
            torch.cuda.synchronize(device)

    hw = {}
    if cuda:
        free, total = torch.cuda.mem_get_info(device)
        if free < 1024**3:
            raise RuntimeError("Free GPU memory below 1 GiB")
        hw = {"name": torch.cuda.get_device_name(device), "free_bytes": free,
              "total_bytes": total, "capability": torch.cuda.get_device_capability(device),
              "bf16_reported": torch.cuda.is_bf16_supported()}
        if precision == "bf16" and not hw["bf16_reported"]:
            raise RuntimeError("Native BF16 unavailable")
        torch.cuda.reset_peak_memory_stats(device)
    source = documents()
    alphabet = Alphabet.fit(source["train"])
    training = windows(source["train"], alphabet, 64)
    validation = windows(source["validation"], alphabet, 64)
    rng = torch.Generator().manual_seed(1729)
    start = perf_counter()
    warm = [batch([training[i] for i in torch.randint(len(training), (16,), generator=rng).tolist()])
            for _ in range(5)]
    # Restart the sampler for the measured run so the pilot consumes no measured examples.
    rng.manual_seed(1729)
    batches = [batch([training[i] for i in torch.randint(len(training), (16,), generator=rng).tolist()])
               for _ in range(steps)]
    val = [batch(validation[i:i + 32]) for i in range(0, len(validation), 32)]
    prep = perf_counter() - start
    start = perf_counter()
    def transfer(items):
        return [(x.to(device), y.to(device), int((y != -100).sum())) for x, y in items]
    warm, batches, val = map(transfer, (warm, batches, val))
    sync()
    transfer_seconds = perf_counter() - start

    def setup():
        sync()
        start = perf_counter()
        torch.manual_seed(1729)
        model = Decoder(Config(len(alphabet))).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.002, foreach=False)
        scaler = torch.amp.GradScaler(device.type, enabled=precision == "fp16", init_scale=1024)
        sync()
        return model, optimizer, scaler, perf_counter() - start

    def step(model, optimizer, scaler, x, y, count):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=dtype) if dtype else nullcontext():
            loss = loss_sum(model(x), y) / count
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        scaler.step(optimizer)
        scaler.update()
        return torch.stack((loss.detach(), norm.detach().float()))

    pilot_model, opt, scale, _ = setup()
    start = perf_counter()
    matrix = torch.ones(32, 32, device=device, dtype=dtype or torch.float32)
    product = matrix @ matrix
    pilot = [step(pilot_model, opt, scale, *item) for item in warm]
    sync()
    pilot_seconds = perf_counter() - start
    if not (product == 32).all() or not torch.stack(pilot).isfinite().all():
        raise RuntimeError("Non-finite smoke training or incorrect matrix product")
    del pilot_model, opt, scale
    model, opt, scale, init_seconds = setup()
    start = perf_counter()
    trace = [step(model, opt, scale, *item) for item in batches]
    sync()
    seconds = perf_counter() - start
    trace = torch.stack(trace).cpu()
    if not trace.isfinite().all():
        raise RuntimeError("Non-finite training trace")

    start = perf_counter()
    model.eval()
    with torch.inference_mode():
        val_loss = sum(loss_sum(model(x), y) for x, y, _ in val)
    sync()
    eval_seconds = perf_counter() - start
    count = sum(count for _, _, count in batches)
    return {"device": str(device), "precision": precision, "gpu": hw, "steps": steps,
            "batch_size": 16, "lr": .002, "seed": 1729, "parameters": sum(p.numel() for p in model.parameters()),
            "train_sha256": fingerprint(source["train"]), "validation_sha256": fingerprint(source["validation"]),
            "pilot_seconds": pilot_seconds, "initialization_seconds": init_seconds,
            "preprocessing_seconds": prep, "transfer_seconds": transfer_seconds,
            "train_seconds": seconds, "eval_seconds": eval_seconds, "tokens": count,
            "tokens_per_second": count / seconds, "validation_loss": val_loss.item() / sum(c for _, _, c in val),
            "loss_and_gradient_norm": trace.tolist(), "process_peak_rss_bytes": peak_rss_bytes(),
            "gpu_allocated_bytes": torch.cuda.memory_allocated() if cuda else None,
            "gpu_reserved_bytes": torch.cuda.memory_reserved() if cuda else None,
            "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated() if cuda else None,
            "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved() if cuda else None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="fp32")
    parser.add_argument("--steps", type=int, default=120)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    torch.set_num_threads(2)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this torch environment")
    save(f"train-{args.device}-{args.precision}",
         run(torch.device(args.device), args.precision, args.steps))


if __name__ == "__main__":
    main()

