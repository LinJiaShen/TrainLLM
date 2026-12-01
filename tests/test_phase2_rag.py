from trainllm.phase2.rag import corpus, extract, scored, split_queries


def test_ground_truth_and_matched_extraction():
    docs = corpus()
    groups = split_queries()
    assert len(docs) == 36
    assert {q.text for q in groups["development"]}.isdisjoint(q.text for q in groups["test"])
    for query in groups["development"] + groups["test"]:
        evidence = {key: docs[key] for key in query.evidence}
        result = scored(extract(query.text, evidence), query, list(evidence))
        assert result["valid"], query
        assert result["exact"], query
        assert result["citation"] == bool(evidence), query
        assert not result["unsupported"]
    query = next(q for q in groups["test"] if q.category == "ambiguous")
    assert extract(query.text, {query.evidence[0]: docs[query.evidence[0]]}) == "unknown"
