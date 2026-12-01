"""Evaluate local Pythia answers with no, retrieved and oracle evidence."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys
from time import perf_counter

import torch
from torch.nn.functional import normalize

from trainllm.pretrained import MODEL, REVISION, load_model
from trainllm.retrieval import BM25, ranking_metrics, token_f1
from trainllm.study import SEED

RECORDS = {
    "d01": ("Atlas", "motor", "temperature", "65 C"),
    "d02": ("Birch", "pump", "pressure", "80 kPa"),
    "d03": ("Cedar", "valve", "travel", "22 mm"),
    "d04": ("Delta", "relay", "delay", "18 ms"),
    "d05": ("Elm", "motor", "current", "14 A"),
    "d06": ("Flint", "pump", "flow", "42 L/min"),
    "d07": ("Grove", "valve", "pressure", "92 kPa"),
    "d08": ("Harbor", "relay", "voltage", "24 V"),
    "d09": ("Iris", "sensor", "temperature", "58 C"),
    "d10": ("Juniper", "sensor", "voltage", "12 V"),
}
DOCS = {key: f"{name} {device}. The {field} limit is {value}."
        for key, (name, device, field, value) in RECORDS.items()}


def queries() -> dict[str, list[tuple[str, str, str | None, str]]]:
    development = [(f"dev-{key}", f"What is the {name} {field} limit?", key, value)
                   for key, (name, _, field, value) in list(RECORDS.items())[:2]]
    test = [(f"test-{key}", f"For the {name} {device}, how high can {field} go?", key, value)
            for key, (name, device, field, value) in list(RECORDS.items())[2:]]
    test.extend([("test-u1", "What is the Larch bearing size?", None, "unknown"),
                 ("test-u2", "What is the Quartz filter weight?", None, "unknown")])
    return {"development": development, "test": test}


@torch.inference_mode()
def embed(text: str, tokenizer, model) -> torch.Tensor:
    ids = tokenizer(text, return_tensors="pt")
    hidden = model.gpt_neox(**ids, use_cache=False).last_hidden_state
    return normalize(hidden.mean(1), dim=-1)[0]


@torch.inference_mode()
def answer(question: str, ids: list[str], tokenizer, model) -> tuple[str, str, float]:
    evidence = "\n".join(f"{key}: {DOCS[key]}" for key in ids)
    prompt = (f"Answer using the records. Format: value | record ID. If missing, say unknown.\n"
              f"{evidence}\nQuestion: {question}\nAnswer:")
    start = perf_counter()
    inputs = tokenizer(prompt, return_tensors="pt")
    output = model.generate(**inputs, max_new_tokens=12, do_sample=False,
                            pad_token_id=tokenizer.eos_token_id)
    continuation = tokenizer.decode(output[0, inputs.input_ids.size(1):], skip_special_tokens=True)
    lines = continuation.strip().splitlines()
    value, _, citation = (lines[0] if lines else "").partition("|")
    return value.strip(), citation.strip(), 1000 * (perf_counter() - start)


def evaluate(cache: Path) -> dict:
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    tokenizer, model = load_model(cache)
    model.eval()
    index = BM25(DOCS)
    keys = list(DOCS)
    matrix = torch.stack([embed(DOCS[key], tokenizer, model) for key in keys])
    answer_rows = {mode: [] for mode in ("none", "bm25", "oracle")}
    retrieval_rows = {mode: [] for mode in ("bm25", "dense")}
    answer("", [], tokenizer, model)  # warm-up excluded from timings
    for qid, question, relevant, expected in queries()["test"]:
        start = perf_counter()
        lexical = index.rank(question)
        timing = 1000 * (perf_counter() - start)
        start = perf_counter()
        values = (matrix @ embed(question, tokenizer, model)).tolist()
        dense = sorted(keys, key=lambda key: (-values[keys.index(key)], key))
        for mode, ranking, interval in [("bm25", lexical, timing),
                                        ("dense", dense, 1000 * (perf_counter() - start))]:
            metrics = {str(k): ranking_metrics(ranking, {relevant}, k) for k in (1, 3, 5)} if relevant else {}
            retrieval_rows[mode].append(
                {"id": qid, "ranking": ranking, "metrics": metrics, "latency_ms": interval}
            )
        for mode, supplied in [("none", []), ("bm25", lexical[:3]),
                               ("oracle", [relevant] if relevant else [])]:
            value, citation, latency = answer(question, supplied, tokenizer, model)
            exact = value.casefold() == expected.casefold()
            cited = bool(relevant and citation == relevant and relevant in supplied)
            abstained = value.casefold() == "unknown"
            answer_rows[mode].append({
                "id": qid, "value": value, "citation": citation, "latency_ms": latency,
                "exact": exact, "f1": token_f1(value, expected), "correct_citation": cited,
                "unsupported": bool(value) and not abstained and not (exact and cited),
                "abstained": abstained, "answerable": relevant is not None, "supplied": supplied,
            })
    return {
        "model": MODEL, "model_revision": REVISION, "tokenizer_revision": REVISION,
        "torch": str(torch.__version__), "threads": 2, "seed": SEED,
        "dataset": "Instrument Manual v1", "documents": DOCS, "queries": queries(),
        "data_sha256": hashlib.sha256(json.dumps([DOCS, queries()]).encode()).hexdigest(),
        "retrieval": {mode: {"rows": rows, "mean_latency_ms": mean(r["latency_ms"] for r in rows),
                             "mean_metrics": {k: {metric: mean(r["metrics"][k][metric]
                                             for r in rows if r["metrics"])
                                            for metric in ("recall", "precision", "mrr", "ndcg")}
                                              for k in ("1", "3", "5")}}
                      for mode, rows in retrieval_rows.items()},
        "generation": {mode: {"rows": rows,
                              **{f"mean_{key}": mean(r[key] for r in rows)
                                 for key in ("exact", "f1", "unsupported", "latency_ms")},
                              "answerable_citation_rate": mean(r["correct_citation"] for r in rows
                                                               if r["answerable"]),
                              "unanswerable_abstention_rate": mean(r["abstained"] for r in rows
                                                                   if not r["answerable"])}
                       for mode, rows in answer_rows.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("runs/pretrained/cache"))
    parser.add_argument("--output", type=Path, default=Path("runs/rag.json"))
    args = parser.parse_args()
    result = evaluate(args.cache)
    result["source_revision"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    result["source_dirty"] = bool(subprocess.check_output(["git", "status", "--porcelain"]))
    result["command"] = subprocess.list2cmdline(["python", "-m", "trainllm.rag", *sys.argv[1:]])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
