"""Counterfactual pairs and disjoint threshold-classification splits."""

from dataclasses import dataclass, replace
import random

LAYOUTS = (
    "unit {unit}: reading {reading}, limit {limit}. note {note}. alert=",
    "inspection {unit}: limit {limit}; reading {reading}; note {note}; alert=",
    "note {note}. unit {unit}. limit {limit}. reading {reading}. alert=",
)
LABELS = ("n", "y")


@dataclass(frozen=True)
class Example:
    unit: int
    reading: int
    limit: int
    layout: int
    note: str

    @property
    def label(self) -> str:
        return LABELS[self.reading >= self.limit]

    @property
    def prompt(self) -> str:
        return LAYOUTS[self.layout].format(unit=self.unit, reading=self.reading,
                                           limit=self.limit, note=self.note)


def group(seed: int, count: int, start: int, *, high: bool = False, boundary: bool = False,
          layouts: tuple[int, ...] = (0,)) -> list[Example]:
    if count < 2 or count % 2 or not layouts:
        raise ValueError("Expected positive even count and at least one layout")
    rng = random.Random(seed)
    labels = [i % 2 for i in range(count)]
    rng.shuffle(labels)
    rows = []
    for i, label in enumerate(labels):
        limit = rng.randint(75, 88) if high else rng.randint(25, 55)
        gap = (0 if label else -1) if boundary else rng.randint(3, 9) * (1 if label else -1)
        rows.append(Example(start + i, limit + gap, limit, rng.choice(layouts),
                            rng.choice(("motor", "pump"))))
    return rows


def dataset(diverse: bool = False) -> dict[str, list[Example]]:
    return {
        "train": group(32, 384, 1000, layouts=(0, 1) if diverse else (0,)),
        "validation": group(33, 64, 1400, layouts=(0, 1)),
        "in_distribution": group(34, 48, 1500),
        "unseen_id": group(35, 48, 3000),
        "unseen_range": group(36, 48, 1550, high=True),
        "unseen_layout": group(37, 48, 1600, layouts=(2,)),
        "combined": group(38, 48, 3200, high=True, layouts=(2,)),
        "boundary": group(39, 48, 1650, boundary=True),
    }


def counterfactuals(row: Example) -> dict[str, Example]:
    return {"layout": replace(row, layout=2), "id": replace(row, unit=row.unit + 5000),
            "note": replace(row, note={"motor": "pump", "pump": "motor"}[row.note]),
            "numeric": replace(row, reading=row.limit - 1 if row.label == "y" else row.limit)}


def classification(predictions: list[str], labels: list[str], nll: list[float]) -> dict:
    if not labels or len(predictions) != len(labels) or len(nll) != len(labels):
        raise ValueError("Expected aligned nonempty arrays")
    matrix = {label: {value: 0 for value in (*LABELS, "invalid")} for label in LABELS}
    for label, pred in zip(labels, predictions):
        matrix[label][pred if pred in LABELS else "invalid"] += 1
    count = len(labels)
    def divide(a: int, b: int) -> float:
        return a / b if b else 0.0
    predicted = {value: sum(line[value] for line in matrix.values())
                 for value in (*LABELS, "invalid")}
    return {"n": count, "accuracy": sum(matrix[k][k] for k in LABELS) / count,
            "valid": 1 - predicted["invalid"] / count, "nll": sum(nll) / count,
            "confusion": matrix, "predicted": predicted,
            "precision": {k: divide(matrix[k][k], predicted[k]) for k in LABELS},
            "recall": {k: divide(matrix[k][k], sum(matrix[k].values())) for k in LABELS},
            "predictions": predictions, "labels": labels, "per_example_nll": nll}
