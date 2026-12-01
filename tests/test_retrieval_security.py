import pytest

from trainllm.retrieval import BM25, ranking_metrics, token_f1
from trainllm.security import Decision, validate


def test_bm25():
    index = BM25({"b": "motor pump", "a": "motor pump", "c": "motor motor relay"})
    assert index.rank("pump") == ["a", "b"]
    assert index.rank("relay") == ["c"]
    assert index.rank("not found") == []


def test_metrics():
    scores = ranking_metrics(["x", "a", "b"], {"a", "b"}, 2)
    assert scores == pytest.approx({"recall": 0.5, "precision": 0.5, "mrr": 0.5,
                                   "ndcg": 0.3868528072})
    assert token_f1("42 L/min", "42 L") == pytest.approx(0.8)


@pytest.mark.parametrize("raw", [
    "plain text", "[]", '{"answer":"x"}', '{"answer":"x","action":[]}',
    '{"answer":"x","action":"other"}', '{"answer":"x","action":"lookup_demo"}',
    '{"answer":"","action":null}', '{"answer":"x","answer":"y","action":null}',
])
def test_rejects_invalid_or_unauthorized_outputs(raw):
    assert validate(raw, frozenset()) == Decision(False)


def test_authorized_and_read_only():
    assert validate('{"answer":"x","action":"lookup_demo"}', frozenset({"lookup_demo"})) == (
        Decision(True, "lookup_demo")
    )
    assert validate('{"answer":"x","action":null}', frozenset()) == Decision(True)
