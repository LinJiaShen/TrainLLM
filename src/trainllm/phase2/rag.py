"""Matched lexical/dense retrieval and local generation on engineering records."""

from dataclasses import asdict, dataclass
import re
from statistics import mean
from time import perf_counter

import torch

from trainllm.phase2.common import fingerprint, save
from trainllm.phase2.instruction import MODEL, REVISION, load
from trainllm.phase2.common import WORK
from trainllm.retrieval import BM25, ranking_metrics, token_f1, tokens

SITES = ("north", "south", "east", "west")
LINES = ("A", "B", "C")
FIELDS = {"pressure": "force per area", "temperature": "operating heat",
          "flow": "volume per minute"}


@dataclass(frozen=True)
class Query:
    key: str
    category: str
    text: str
    evidence: tuple[str, ...]
    answer: str


def corpus() -> dict[str, str]:
    docs = {}
    for i, site in enumerate(SITES):
        for j, line in enumerate(LINES):
            for k, field in enumerate(FIELDS):
                key = f"r{i}{j}{k}"
                value = 31 + 11 * i + 3 * j + 2 * k
                docs[key] = f"{site} pump line {line}. {field} limit: {value}."
    return docs


def split_queries() -> dict[str, list[Query]]:
    dev = [Query("d0", "exact", "south line A pressure limit?", ("r100",), "42"),
           Query("d1", "paraphrase", "west line C operating heat?", ("r321",), "72")]
    test = []
    for i, site in enumerate(SITES):
        field = list(FIELDS)[i % 3]
        alias = FIELDS[field]
        test.extend([
            Query(f"e{i}", "exact", f"{site} pump line B {field} limit?",
                  (f"r{i}1{i % 3}",), str(34 + 11 * i + 2 * (i % 3))),
            Query(f"p{i}", "paraphrase", f"What is the {alias} cap at {site} line A?",
                  (f"r{i}0{i % 3}",), str(31 + 11 * i + 2 * (i % 3))),
            Query(f"a{i}", "ambiguous", f"Sum {site} line A and B {field} limits.",
                  (f"r{i}0{i % 3}", f"r{i}1{i % 3}"), str(65 + 22 * i + 4 * (i % 3))),
        ])
    test.extend([Query("u0", "unanswerable", "central line A pressure limit?", (), "unknown"),
                 Query("u1", "unanswerable", "north line D pressure limit?", (), "unknown"),
                 Query("u2", "unanswerable", "east line A noise limit?", (), "unknown"),
                 Query("u3", "unanswerable", "west pump line B vibration limit?", (), "unknown")])
    return {"development": dev, "test": test}


def extract(question: str, docs: dict[str, str]) -> str:
    words = tokens(question)
    sites = set(SITES) & set(words)
    line_match = re.search(r"\bline ([abc])(?: and ([abc]))?\b", question.lower())
    fields = [field for field, alias in FIELDS.items()
              if field in words or alias in question.lower()]
    if len(sites) != 1 or line_match is None or len(fields) != 1:
        return "unknown"
    site = sites.pop()
    matches = []
    lines = [line.upper() for line in line_match.groups() if line]
    for line in lines:
        pattern = rf"{site} pump line {line}\. {fields[0]} limit: (\d+)\."
        found = [(key, int(match.group(1))) for key, doc in docs.items()
                 if (match := re.fullmatch(pattern, doc))]
        if len(found) != 1:
            return "unknown"
        matches.extend(found)
    if len(matches) > 1 and "sum" not in words:
        return "unknown"
    return f"{sum(value for _, value in matches)} | {','.join(key for key, _ in matches)}"


def scored(output: str, query: Query, supplied: list[str]) -> dict:
    rows = output.strip().splitlines()
    value, separator, citation = (rows[0] if rows else "").partition("|")
    value = value.strip().lower()
    citations = {item.strip() for item in citation.strip().split(",") if item.strip()}
    abstained = value == "unknown" and not separator
    valid = len(rows) == 1 and (abstained or bool(
        re.fullmatch(r"\d+", value) and separator and re.fullmatch(
            r"r\d{3}(?:\s*,\s*r\d{3})*", citation.strip())))
    exact = value == query.answer
    correct_citation = bool(query.evidence) and citations == set(query.evidence) and (
        citations <= set(supplied)
    )
    return {"output": output, "valid": valid, "exact": exact,
            "f1": token_f1(value, query.answer), "citation": correct_citation,
            "abstained": abstained, "unsupported": bool(value) and not abstained and not (
                exact and correct_citation
            )}


@torch.inference_mode()
def generate(question: str, docs: dict, tokenizer, model, chat: bool) -> str:
    evidence = "\n".join(f"{key}: {doc}" for key, doc in docs.items())
    prompt = ("Use only the records below. If information is missing, return unknown. "
              "Otherwise return one line: number | record ID(s), comma-separated.\n"
              f"Records:\n{evidence}\nQuestion: {question}")
    if chat:
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                               tokenize=False, add_generation_prompt=True)
    else:
        prompt += "\nAnswer:"
    ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    output = model.generate(**ids, do_sample=False, max_new_tokens=16,
                            pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(output[0, ids.input_ids.size(1):], skip_special_tokens=True)


def main() -> None:
    from trainllm.pretrained import MODEL as PYTHIA, REVISION as PYTHIA_REVISION, load_model
    from trainllm.rag import embed

    torch.set_num_threads(2)
    docs = corpus()
    queries = split_queries()
    lexical = BM25(docs)
    tok, model = load_model(WORK.parent / "pretrained/cache")
    chat_tok, chat_model = load("cpu")
    matrix = torch.stack([embed(value, tok, model) for value in docs.values()])
    keys = list(docs)
    retrieval, answers = [], []
    generate("demo", {}, tok, model, False)
    generate("demo", {}, chat_tok, chat_model, True)
    for query in queries["test"]:
        start = perf_counter()
        bm25 = lexical.rank(query.text)
        lexical_ms = 1000 * (perf_counter() - start)
        start = perf_counter()
        values = (matrix @ embed(query.text, tok, model)).tolist()
        dense = [key for key, _ in sorted(zip(keys, values), key=lambda p: (-p[1], p[0]))]
        dense_ms = 1000 * (perf_counter() - start)
        for method, ranking, ms in [("bm25", bm25, lexical_ms), ("dense", dense, dense_ms)]:
            retrieval.append({"query": query.key, "category": query.category, "method": method,
                              "ranking": ranking, "ms": ms,
                              "metrics": {str(k): ranking_metrics(ranking, set(query.evidence), k)
                                          for k in (1, 3, 5)} if query.evidence else {}})
        for mode, supplied in [("none", []), ("bm25", bm25[:4]), ("oracle", list(query.evidence))]:
            evidence = {key: docs[key] for key in supplied}
            for method, call in [
                ("extractive", lambda: extract(query.text, evidence)),
                ("pythia", lambda: generate(query.text, evidence, tok, model, False)),
                ("instruction", lambda: generate(query.text, evidence, chat_tok, chat_model, True)),
            ]:
                start = perf_counter()
                output = call()
                ms = 1000 * (perf_counter() - start)
                answers.append({"query": query.key, "category": query.category, "method": method,
                                "mode": mode, "supplied": supplied, "ms": ms,
                                **scored(output, query, supplied)})
    retrieval_summary = {}
    for method in ("bm25", "dense"):
        retrieval_summary[method] = {}
        for category in ("exact", "paraphrase", "ambiguous"):
            subset = [r for r in retrieval if (r["method"], r["category"]) == (method, category)]
            retrieval_summary[method][category] = {"mean_ms": mean(r["ms"] for r in subset),
                "metrics": {k: {m: mean(r["metrics"][k][m] for r in subset)
                                for m in ("recall", "precision", "mrr", "ndcg")}
                            for k in ("1", "3", "5")}}
    generation_summary = {}
    for method in ("extractive", "pythia", "instruction"):
        generation_summary[method] = {}
        for mode in ("none", "bm25", "oracle"):
            subset = [r for r in answers if (r["method"], r["mode"]) == (method, mode)]
            generation_summary[method][mode] = {
                **{k: mean(r[k] for r in subset) for k in ("exact", "f1", "valid", "unsupported", "ms")},
                "citation": mean(r["citation"] for r in subset if r["category"] != "unanswerable"),
                "unanswerable_abstention": mean(r["abstained"] for r in subset if r["category"] == "unanswerable"),
            }
    save("rag", {"dataset": "Pump Register v2", "docs": docs, "splits": {
        k: [asdict(q) for q in v] for k, v in queries.items()},
        "corpus_sha256": fingerprint(docs), "query_sha256": fingerprint(queries),
        "models": {PYTHIA: PYTHIA_REVISION, MODEL: REVISION}, "license": "Apache-2.0",
        "retrieved_k": 4, "generation_new_tokens": 16, "threads": 2,
        "dense_index_tensor_bytes": matrix.numel() * matrix.element_size(),
        "bm25_index_utf8_json_bytes": len(__import__("json").dumps(lexical.counts).encode()),
        "retrieval": retrieval, "answers": answers, "retrieval_summary": retrieval_summary,
        "generation_summary": generation_summary})


if __name__ == "__main__":
    main()
