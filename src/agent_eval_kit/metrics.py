"""Dependency-free evaluation metrics for RAG and agent systems."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Sequence


@dataclass
class EvalCase:
    """One evaluated query and the system output for it."""

    id: str = ""
    query: str = ""
    retrieved_ids: List[str] = field(default_factory=list)
    relevant_ids: List[str] = field(default_factory=list)
    answer: str = ""
    cited_ids: List[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Mapping) -> "EvalCase":
        return cls(
            id=str(data.get("id", "")),
            query=str(data.get("query", "")),
            retrieved_ids=list(data.get("retrieved_ids", [])),
            relevant_ids=list(data.get("relevant_ids", [])),
            answer=str(data.get("answer", "")),
            cited_ids=list(data.get("cited_ids", [])),
        )


def _check_k(k: int) -> None:
    if k <= 0:
        raise ValueError("k must be positive")


def recall_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int = 5) -> float:
    _check_k(k)
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0
    return len(set(retrieved[:k]) & relevant_set) / len(relevant_set)


def precision_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int = 5) -> float:
    _check_k(k)
    top = retrieved[:k]
    if not top:
        return 0.0
    return len(set(top) & set(relevant)) / len(top)


def reciprocal_rank(retrieved: Sequence[str], relevant: Sequence[str]) -> float:
    relevant_set = set(relevant)
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int = 5) -> float:
    _check_k(k)
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, doc_id in enumerate(retrieved[:k], start=1)
        if doc_id in relevant_set
    )
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(relevant_set), k) + 1))
    return dcg / ideal if ideal else 0.0


def citation_groundedness(cited: Sequence[str], retrieved: Sequence[str]) -> float:
    """Fraction of citations that point at a retrieved document."""
    if not cited:
        return 0.0
    retrieved_set = set(retrieved)
    return sum(1 for doc_id in cited if doc_id in retrieved_set) / len(cited)


def evaluate(cases: Iterable[EvalCase], k: int = 5) -> Dict[str, float]:
    _check_k(k)
    case_list = list(cases)
    if not case_list:
        return {"count": 0, "recall_at_k": 0.0, "precision_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0, "citation_groundedness": 0.0}
    n = len(case_list)
    return {
        "count": n,
        "recall_at_k": sum(recall_at_k(c.retrieved_ids, c.relevant_ids, k) for c in case_list) / n,
        "precision_at_k": sum(precision_at_k(c.retrieved_ids, c.relevant_ids, k) for c in case_list) / n,
        "mrr": sum(reciprocal_rank(c.retrieved_ids, c.relevant_ids) for c in case_list) / n,
        "ndcg_at_k": sum(ndcg_at_k(c.retrieved_ids, c.relevant_ids, k) for c in case_list) / n,
        "citation_groundedness": sum(citation_groundedness(c.cited_ids, c.retrieved_ids) for c in case_list) / n,
    }


def check_gates(report: Mapping[str, float], thresholds: Mapping[str, float]) -> List[str]:
    """Return human-readable gate failures; empty means all gates pass."""
    failures = []
    for metric, minimum in thresholds.items():
        value = float(report.get(metric, 0.0))
        if value < minimum:
            failures.append(f"{metric}={value:.4f} is below required {minimum:.4f}")
    return failures
