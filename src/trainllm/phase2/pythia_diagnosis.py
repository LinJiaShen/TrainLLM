"""Cross the original Pythia semantic examples with each original prompt layout."""

from collections import Counter
import json
import re
from statistics import mean

from peft import PeftModel
import torch

from trainllm.adaptation import examples
from trainllm.phase2.common import WORK, fingerprint, save
from trainllm.phase2.shifts import classification
from trainllm.pretrained import MODEL, REVISION, LastToken, collate, load_model

LAYOUTS = (
    "unit {id}: {event}; report alert=",
    "report for unit {id}: {event}. alert=",
    "{event} noted for unit {id}. alert=",
)


@torch.inference_mode()
def cross_layout(model, tok, rows, labels):
    result = {}
    for i, layout in enumerate(LAYOUTS):
        prompts = [(layout.format(id=re.search(r"\d{4}", prompt).group(),
                                  event="alarm" if label == "y" else "normal"), label)
                   for prompt, label in rows]
        enc = [(torch.tensor(tok.encode(text, add_special_tokens=False)),
                torch.tensor([labels[label]])) for text, label in prompts]
        pred, nll = [], []
        for start in range(0, len(enc), 16):
            x, y = collate(enc[start:start + 16])
            logp = model(x)[:, 0].log_softmax(-1)
            pred.extend(tok.batch_decode(logp.argmax(-1)[:, None].tolist()))
            nll.extend((-logp.gather(1, y.to(torch.long)).flatten()).tolist())
        result[str(i)] = classification([p.strip() for p in pred], [label for _, label in rows], nll)
    pairs = {f"0_to_{i}": mean(x == y and x in {"n", "y"}
                             for x, y in zip(result["0"]["predictions"], result[str(i)]["predictions"]))
             for i in (1, 2)}
    return {"layouts": result, "valid_prediction_agreement": pairs}


def main():
    torch.set_num_threads(2)
    source = examples()
    reports = {}
    location = WORK.parent / "pretrained"
    for rank in (0, 2, 8):
        tok, model = load_model(location / "cache")
        labels = {k: tok.encode(" " + k, add_special_tokens=False)[0] for k in ("n", "y")}
        if rank:
            model = PeftModel.from_pretrained(model, location / f"adapter{rank}")
        archived = json.loads((WORK.parent.parent / "experiments/results" /
                               f"pythia-{rank}.json").read_text())
        reports[str(rank)] = {
            "archived_outputs": dict(Counter(x[0] for x in archived["test"]["predictions"])),
            "paired": cross_layout(LastToken(model).eval(), tok, source["test"], labels),
        }
    save("pythia-diagnosis", {"model": MODEL, "model_revision": REVISION,
                             "dataset": "Instrument Alert v1", "test_sha256": fingerprint(source["test"]),
                             "labels": labels, "layouts": LAYOUTS, "reports": reports})


if __name__ == "__main__":
    main()
