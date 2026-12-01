"""Pinned SmolLM2 instruction and LoRA study with matched answer-only targets."""

import argparse
import json
from time import perf_counter

import torch
from torch.nn.utils.rnn import pad_sequence

from trainllm.phase2.common import WORK, fingerprint, save
from trainllm.phase2.shifts import classification, counterfactuals, dataset
from trainllm.training import loss_sum, peak_rss_bytes

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
RULE = "An alert is y if the reading is at least the limit, otherwise n."
SEED = 1729


def load(device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    settings = dict(revision=REVISION, cache_dir=WORK / "models", token=False)
    tok = AutoTokenizer.from_pretrained(MODEL, **settings)
    model = AutoModelForCausalLM.from_pretrained(MODEL, use_safetensors=True, **settings)
    return tok, model.to(device).eval()


def format_prompt(tokenizer, question: str, mode: str) -> str:
    if mode == "raw":
        return question
    if mode not in {"chat", "json"}:
        raise ValueError("Unknown prompt mode")
    requirement = 'Return only JSON {"alert":"y"} or {"alert":"n"}.' if mode == "json" else (
        "Reply with only y or n."
    )
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": f"{RULE} {requirement}\n{question}"}],
        tokenize=False, add_generation_prompt=True,
    )


def parse(text: str, mode: str) -> str:
    if mode == "json":
        try:
            obj = json.loads(text)
        except ValueError:
            return ""
        return obj["alert"] if isinstance(obj, dict) and set(obj) == {"alert"} and (
            obj["alert"] in ("n", "y")
        ) else ""
    return text.strip().lower() if text.strip().lower() in ("n", "y") else ""


def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def generation(model, tokenizer, rows: list, mode: str, device: str) -> dict:
    outputs, elapsed = [], []
    original_padding = tokenizer.padding_side
    tokenizer.padding_side = "left"
    for start in range(0, len(rows), 8):
        batch = rows[start:start + 8]
        prompts = [format_prompt(tokenizer, row.prompt, mode) for row in batch]
        ids = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        sync(device)
        began = perf_counter()
        tokens = model.generate(**ids, do_sample=False, max_new_tokens=14 if mode == "json" else 5,
                                pad_token_id=tokenizer.pad_token_id)
        sync(device)
        elapsed.append(perf_counter() - began)
        outputs.extend(tokenizer.batch_decode(tokens[:, ids.input_ids.size(1):], skip_special_tokens=True))
    tokenizer.padding_side = original_padding
    pred = [parse(out, mode) for out in outputs]
    stats = classification(pred, [row.label for row in rows], [0.] * len(rows))
    del stats["nll"], stats["per_example_nll"]
    return {**stats, "raw_outputs": outputs, "elapsed_seconds": sum(elapsed)}


def features(tokenizer, rows: list, label_ids: dict, device: str) -> tuple:
    ids = [torch.tensor(tokenizer.encode(format_prompt(tokenizer, r.prompt, "chat"),
                                        add_special_tokens=False)) for r in rows]
    return pad_sequence(ids, batch_first=True, padding_value=-1).to(device), torch.tensor(
        [label_ids[r.label] for r in rows], device=device)


def last_logits(model, ids: torch.Tensor) -> torch.Tensor:
    mask = ids >= 0
    hidden = model.model(input_ids=ids.clamp_min(0), attention_mask=mask, use_cache=False).last_hidden_state
    return model.lm_head(hidden[torch.arange(len(ids), device=ids.device), mask.sum(-1) - 1])


@torch.inference_mode()
def score(model, tok, rows: list, label_ids: dict, device: str) -> dict:
    model.eval()
    preds, values = [], []
    for start in range(0, len(rows), 8):
        ids, y = features(tok, rows[start:start + 8], label_ids, device)
        logp = last_logits(model, ids).log_softmax(-1)
        preds.extend(tok.batch_decode(logp.argmax(-1)[:, None].tolist()))
        values.extend((-logp.gather(1, y[:, None]).flatten()).tolist())
    return classification([parse(a, "chat") for a in preds], [r.label for r in rows], values)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    device = args.device
    if device == "cuda" and torch.cuda.mem_get_info()[0] < 2 * 1024**3:
        parser.error("Require at least 2 GiB free GPU memory")
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    tok, model = load(device)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    splits = dataset(True)
    labels = {k: tok.encode(k, add_special_tokens=False) for k in ("n", "y")}
    if any(len(ids) != 1 for ids in labels.values()):
        raise ValueError("Expected single-token canonical answers")
    labels = {k: ids[0] for k, ids in labels.items()}
    # Verify the answer-only projection against the public model forward.
    ids, _ = features(tok, splits["validation"][:2], labels, device)
    with torch.inference_mode():
        mask = ids >= 0
        ref = model(ids.clamp_min(0), attention_mask=mask, use_cache=False).logits
        torch.testing.assert_close(last_logits(model, ids),
                                   ref[torch.arange(len(ids), device=ids.device), mask.sum(-1) - 1],
                                   atol=2e-5, rtol=2e-5)
    groups = {k: v for k, v in splits.items() if k != "train"}
    groups["numeric_pairs"] = [counterfactuals(row)["numeric"] for row in groups["in_distribution"]]
    before = {"canonical": {k: score(model, tok, v, labels, device) for k, v in groups.items()},
              "generation": {mode: {k: generation(model, tok, v, mode, device)
                                    for k, v in groups.items()} for mode in ("raw", "chat", "json")}}
    from peft import LoraConfig, get_peft_model
    wrapper = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]))
    updated = wrapper.get_base_model()
    opt = torch.optim.AdamW((p for p in wrapper.parameters() if p.requires_grad), lr=.001)
    rng = torch.Generator().manual_seed(SEED)
    train = splits["train"]
    history = []
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    sync(device)
    start = perf_counter()
    for _ in range(80):
        updated.train()
        indices = torch.randint(len(train), (4,), generator=rng).tolist()
        x, y = features(tok, [train[i] for i in indices], labels, device)
        opt.zero_grad(set_to_none=True)
        loss = loss_sum(last_logits(updated, x)[:, None], y[:, None]) / len(x)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(wrapper.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        history.append(torch.stack((loss.detach(), norm.detach())))
    sync(device)
    seconds = perf_counter() - start
    peak = torch.cuda.max_memory_allocated() if device == "cuda" else None
    directory = WORK / "instruction-adapter"
    wrapper.save_pretrained(directory)
    wrapper.eval()
    after = {"canonical": {k: score(updated, tok, v, labels, device) for k, v in groups.items()},
             "generation": {mode: {k: generation(updated, tok, v, mode, device)
                                   for k, v in groups.items()} for mode in ("raw", "chat", "json")}}
    total = sum(p.numel() for p in wrapper.parameters())
    trainable = sum(p.numel() for p in wrapper.parameters() if p.requires_grad)
    save("instruction", {"model": MODEL, "license": "Apache-2.0", "model_revision": REVISION,
                         "tokenizer_revision": REVISION, "chat_template_sha256": fingerprint(tok.chat_template),
                         "label_ids": labels, "seed": SEED, "device": device, "precision": "fp32",
                         "splits": {k: {"count": len(v), "sha256": fingerprint(v)} for k, v in groups.items()},
                         "train_sha256": fingerprint(train), "train_count": len(train),
                         "parameters": total, "trainable": trainable, "trainable_ratio": trainable / total,
                         "rank": 4, "alpha": 8, "targets": ["q_proj", "v_proj"], "lr": .001,
                         "steps": 80, "batch_size": 4,
                         "adapter_bytes": sum(p.stat().st_size for p in directory.glob("*.safetensors")),
                         "peak_gpu_train_allocated_bytes": peak, "peak_rss_bytes": peak_rss_bytes(),
                         "train_seconds_including_tokenization": seconds, "answer_targets_per_second": 320 / seconds,
                         "loss_and_gradient_norm": torch.stack(history).tolist(), "base": before, "adapted": after})


if __name__ == "__main__":
    main()
