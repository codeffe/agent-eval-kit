# Metric definitions

All metrics are deterministic and computed locally.

- **recall@k** — fraction of relevant documents in the top-k retrieved results.
- **precision@k** — fraction of top-k retrieved results that are relevant.
- **MRR** — mean reciprocal rank of the first relevant result.
- **nDCG@k** — rank-discounted gain of relevant results in the top-k, normalised by the ideal ranking.
- **citation_coverage** — fraction of `[doc-id]` citations in the answer that were actually retrieved; catches hallucinated citations.
- **groundedness** — lexical proxy: fraction of answer content words present in the supplied contexts. It is a transparent heuristic, not an entailment model.
- **latency_ms_p50 / latency_ms_mean** and **cost_usd_per_case** — operational reporting from per-case fields.

Use the CLI gates (`--min-recall`, `--min-mrr`, `--min-ndcg`, `--min-groundedness`) to fail CI when quality regresses.
