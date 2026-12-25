import math

from agent_eval_kit import EvalCase, check_gates, evaluate
from agent_eval_kit.metrics import citation_groundedness, ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank


def test_recall_and_precision():
    assert recall_at_k(["a", "b", "c"], ["a", "c"], k=2) == 0.5
    assert precision_at_k(["a", "b", "c"], ["a", "c"], k=2) == 0.5


def test_reciprocal_rank():
    assert reciprocal_rank(["x", "a"], ["a"]) == 0.5
    assert reciprocal_rank(["x"], ["a"]) == 0.0


def test_ndcg_perfect_and_partial():
    assert ndcg_at_k(["a", "b"], ["a", "b"], k=2) == 1.0
    assert 0.0 < ndcg_at_k(["x", "a"], ["a"], k=2) < 1.0


def test_citation_groundedness():
    assert citation_groundedness(["a", "z"], ["a", "b"]) == 0.5
    assert citation_groundedness([], ["a"]) == 0.0


def test_evaluate_and_gates():
    cases = [EvalCase(id="1", retrieved_ids=["a", "b"], relevant_ids=["a"], cited_ids=["a"])]
    report = evaluate(cases, k=5)
    assert report["count"] == 1
    assert report["recall_at_k"] == 1.0
    assert report["mrr"] == 1.0
    assert check_gates(report, {"recall_at_k": 0.8}) == []
    assert check_gates(report, {"recall_at_k": 1.1})
