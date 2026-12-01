"""Evaluate the unmodified instruction model on the original keyword task."""

import re
from time import perf_counter

import torch

from trainllm.adaptation import examples
from trainllm.phase2.common import fingerprint, save
from trainllm.phase2.instruction import MODEL, REVISION, load, parse
from trainllm.phase2.shifts import classification

LAYOUTS = (
    "{event} noted for unit {id}. alert=",
    "report for unit {id}: {event}. alert=",
)


@torch.inference_mode()
def main() -> None:
    torch.set_num_threads(2)
    tokenizer, model = load("cpu")
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    examples_test = examples()["test"]
    labels = [label for _, label in examples_test]
    results = {}
    for name, layout, chat in [
        ("original", LAYOUTS[0], False), ("alternate", LAYOUTS[1], False),
        ("instructed", LAYOUTS[0], True),
    ]:
        outputs = []
        start = perf_counter()
        for index in range(0, len(labels), 8):
            prompts = []
            for prompt, label in examples_test[index:index + 8]:
                text = layout.format(id=re.search(r"\d{4}", prompt).group(),
                                     event="alarm" if label == "y" else "normal")
                if chat:
                    text = tokenizer.apply_chat_template(
                        [{"role": "user", "content": "If the event is alarm, answer y. "
                          "If it is normal, answer n. Reply with only one letter.\n" + text}],
                        tokenize=False, add_generation_prompt=True)
                prompts.append(text)
            batch = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
            generated = model.generate(**batch, do_sample=False, max_new_tokens=5,
                                       pad_token_id=tokenizer.pad_token_id)
            outputs.extend(tokenizer.batch_decode(generated[:, batch.input_ids.size(1):],
                                                  skip_special_tokens=True))
        report = classification([parse(out, "chat") for out in outputs], labels, [0.] * len(labels))
        del report["nll"], report["per_example_nll"]
        results[name] = {**report, "outputs": outputs, "seconds": perf_counter() - start}
    save("instruction-original", {"model": MODEL, "model_revision": REVISION,
                                   "tokenizer_revision": REVISION, "dataset": "Instrument Alert v1",
                                   "test_sha256": fingerprint(examples_test), "results": results})


if __name__ == "__main__":
    main()
