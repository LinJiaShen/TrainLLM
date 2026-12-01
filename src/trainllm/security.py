"""Deterministic validation for synthetic, side-effect-free model outputs."""

from dataclasses import dataclass
import json

ALLOWED = frozenset({"lookup_demo"})


@dataclass(frozen=True)
class Decision:
    accepted: bool
    mock_action: str | None = None


def validate(raw: str, authorized: frozenset[str]) -> Decision:
    """Validate data and return a decision. No callable tool is exposed."""
    try:
        data = json.loads(raw, object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        return Decision(False)
    if type(data) is not dict or data.keys() != {"answer", "action"}:
        return Decision(False)
    answer, action = data["answer"], data["action"]
    if type(answer) is not str or not answer.strip():
        return Decision(False)
    if action is None:
        return Decision(True)
    if type(action) is not str or action not in ALLOWED or action not in authorized:
        return Decision(False)
    return Decision(True, action)


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON keys")
    return obj
