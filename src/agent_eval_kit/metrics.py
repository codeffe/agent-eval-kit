"""Dependency-free evaluation metrics for RAG and agent systems."""
from __future__ import annotations

import math
import re
import statistics
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Sequence

_STOPWORDS = {"a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was", "with"}
_CITATION_RE = re.compile(r"\[([^\]]+)\]")
_WORD_RE = re.compile(r"[a-z0-9]+")


@dataclass
class EvalCase:
    """One evaluated question and the system output for it."""

    question: str = ""
    retrieved: List[str] = field(default_factory=list)
    relevant: List[str] = field(default_factory=list)
    answer: str = ""
    contexts: List[str] = field(default_factory=list)
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    id: str = ""
    query: str = ""
    retrieved_ids: List[str] = field(default_factory=list)
    relevant_ids: List[str] = field(default_factory=list)
    cited_ids: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.question and self.query:
            self.question = self.query
        if not self.query:
            self.query = self.question
        if not self.retrieved and self.retrieved_ids:
            self.retrieved = list(self.retrieved_ids)
        if not self.retrieved_ids:
            self.retrieved_ids = list(self.retrieved)
        if not self.relevant and self.relevant_ids:
            self.relevant = list(self.relevant_ids)
        if not self.relevant_ids:
            self.relevant_ids = list(self.relevant)
        if not self.cited_ids:
            self.cited_ids = _CITATION_RE.findall(self.answer or "")

    @classmethod
    def from_dict(cls, data: Mapping) -> "EvalCase":
        return cls(
            question=str(data.get("question", data.get("query", ""))),
            retrieved=list(data.get("retrieved", data.get("retrieved_ids", []))),
            relevant=list(data.get("relevant", data.get("relevant_ids", []))),
            answer=str(data.get("answer", "")),
            contexts=list(data.get("contexts", [])),
            latency_ms=float(data.get("latency_ms", 0.0)),
            cost_usd=float(data.get("cost_usd", 0.0)),
            id=str(data.get("id", "")),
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
    dcg = sum(1.0 / math.log2(rank + 1) for rank, doc_id in enumerate(retrieved[:k], start=1) if doc_id in relevant_set)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(relevant_set), k) + 1))
    return dcg / ideal if ideal else 0.0


def citation_coverage(case: EvalCase) -> float:
    """Fraction of [doc-id] citations that were actually retrieved."""
    cited = case.cited_ids or _CITATION_RE.findall(case.answer or "")
    if not cited:
        return 0.0
    retrieved_set = set(case.retrieved)
    return sum(1 for doc_id in cited if doc_id in retrieved_set) / len(cited)


def citation_groundedness(cited: Sequence[str], retrieved: Sequence[str]) -> float:
    if not cited:
        return 0.0
    retrieved_set = set(retrieved)
    return sum(1 for doc_id in cited if doc_id in retrieved_set) / len(cited)


def groundedness(case: EvalCase) -> float:
    """Lexical proxy: fraction of answer content words present in contexts."""
    answer_text = _CITATION_RE.sub(" ", case.answer or "")
    words = [w for w in _WORD_RE.findall(answer_text.lower()) if w not in _STOPWORDS]
    if not words:
        return 0.0
    context_words = set(_WORD_RE.findall(" ".join(case.contexts).lower()))
    if not context_words:
        return 0.0
    return sum(1 for w in words if w in context_words) / len(words)


def evaluate(cases: Iterable[EvalCase], k: int = 5) -> Dict[str, float]:
    _check_k(k)
    case_list = list(cases)
    if not case_list:
        return {"cases": 0, "count": 0}
    n = len(case_list)
    recall = sum(recall_at_k(c.retrieved, c.relevant, k) for c in case_list) / n
    precision = sum(precision_at_k(c.retrieved, c.relevant, k) for c in case_list) / n
    ndcg = sum(ndcg_at_k(c.retrieved, c.relevant, k) for c in case_list) / n
    latencies = [float(c.latency_ms) for c in case_list]
    return {
        f"recall@{k}": recall,
        f"precision@{k}": precision,
        "mrr": sum(reciprocal_rank(c.retrieved, c.relevant) for c in case_list) / n,
        f"ndcg@{k}": ndcg,
        "citation_coverage": sum(citation_coverage(c) for c in case_list) / n,
        "groundedness": sum(groundedness(c) for c in case_list) / n,
        "latency_ms_p50": float(statistics.median(latencies)),
        "latency_ms_mean": sum(latencies) / n,
        "cost_usd_per_case": sum(float(c.cost_usd) for c in case_list) / n,
        "cases": n,
        "count": n,
        "recall_at_k": recall,
        "precision_at_k": precision,
        "ndcg_at_k": ndcg,
        "citation_groundedness": sum(citation_coverage(c) for c in case_list) / n,
    }


def check_gates(report: Mapping[str, float], thresholds: Mapping[str, float]) -> List[str]:
    failures = []
    for metric, minimum in thresholds.items():
        value = float(report.get(metric, 0.0))
        if value < minimum:
            failures.append(f"{metric}={value:.4f} is below required {minimum:.4f}")
    return failures
