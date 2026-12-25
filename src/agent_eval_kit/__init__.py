"""agent-eval-kit: dependency-free RAG/agent evaluation."""
from .metrics import (
    EvalCase,
    check_gates,
    citation_groundedness,
    evaluate,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

__all__ = [
    "EvalCase",
    "check_gates",
    "citation_groundedness",
    "evaluate",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
]
__version__ = "0.1.0"
