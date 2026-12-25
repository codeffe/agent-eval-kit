# agent-eval-kit

[![CI](https://github.com/codeffe/agent-eval-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/codeffe/agent-eval-kit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)

**Dependency-free evaluation for RAG and agent systems.** Most teams shipping
retrieval-augmented generation have no regression signal until users complain:
retrieval silently degrades, citations get hallucinated, answers drift from
their sources. Heavyweight eval frameworks are overkill for a CI gate.
`agent-eval-kit` is a small, deterministic, stdlib-only toolkit that runs in
milliseconds and fails your build when quality drops.

## What it measures

| Metric | Catches |
|---|---|
| `recall@k`, `precision@k`, `mrr`, `ndcg@k` | Retrieval regressions after chunking/embedding/index changes |
| `citation_coverage` | Hallucinated `[doc-id]` citations never retrieved |
| `groundedness` | Answers drifting away from their source context (lexical smoke signal) |
| latency p50/mean, cost per case | Slow or expensive agent changes |

## Install

```bash
pip install agent-eval-kit   # or: pip install -e .  from a clone
```

## Usage

```python
from agent_eval_kit import EvalCase, evaluate

cases = [EvalCase(
    question="What is the capital of France?",
    retrieved=["doc1", "doc2"], relevant=["doc1"],
    answer="The capital of France is Paris [doc1].",
    contexts=["Paris is the capital of France."],
    latency_ms=420, cost_usd=0.002,
)]
print(evaluate(cases, k=5))
# {'recall@5': 1.0, 'precision@5': 0.5, 'mrr': 1.0, 'citation_coverage': 1.0,
#  'groundedness': 1.0, 'latency_ms_p50': 420.0, ..., 'cases': 1}
```

### CLI + CI gate

```bash
agent-eval examples/cases.jsonl --k 5 --min-recall 0.8
# prints JSON summary; exit code 1 if recall@5 < 0.8
```

Dataset format: one JSON object per line — `question`, `retrieved`,
`relevant`, optional `answer`, `contexts`, `latency_ms`, `cost_usd`.
See [`examples/cases.jsonl`](examples/cases.jsonl).

## Honest limitations

Lexical groundedness is a smoke signal, not a judge. It will miss paraphrase
and subtle factual errors. Use it for cheap regression detection alongside —
not instead of — human review or LLM-judge evaluation on sampled traffic.

## Roadmap

- [ ] Trajectory/tool-call evaluation for multi-step agents
- [ ] Per-category breakdowns and diffing between runs
- [ ] Optional LLM-judge adapter (bring your own model/key)

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Issues and PRs welcome — especially
real failure cases from production RAG systems.

## License

MIT © Prafull Dhiman
