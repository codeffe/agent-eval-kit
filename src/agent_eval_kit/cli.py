"""Command-line interface: evaluate JSONL cases and enforce CI gates."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .metrics import EvalCase, check_gates, evaluate


def load_cases(path: str) -> List[EvalCase]:
    cases = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            cases.append(EvalCase.from_dict(json.loads(line)))
    return cases


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="agent-eval", description="Evaluate RAG/agent cases from a JSONL file.")
    parser.add_argument("path", help="Path to a JSONL file of evaluation cases")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--min-recall", type=float, default=None)
    parser.add_argument("--min-mrr", type=float, default=None)
    parser.add_argument("--min-ndcg", type=float, default=None)
    parser.add_argument("--min-groundedness", type=float, default=None)
    args = parser.parse_args(argv)
    report = evaluate(load_cases(args.path), k=args.k)
    print(json.dumps(report, indent=2, sort_keys=True))
    thresholds = {}
    if args.min_recall is not None:
        thresholds["recall_at_k"] = args.min_recall
    if args.min_mrr is not None:
        thresholds["mrr"] = args.min_mrr
    if args.min_ndcg is not None:
        thresholds["ndcg_at_k"] = args.min_ndcg
    if args.min_groundedness is not None:
        thresholds["citation_groundedness"] = args.min_groundedness
    failures = check_gates(report, thresholds)
    for failure in failures:
        print(f"GATE FAILED: {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
