# Contributing

Thanks for helping improve agent-eval-kit.

## Development

```bash
pip install -e .
pip install pytest
pytest -q
agent-eval examples/cases.jsonl --k 5 --min-recall 0.8
```

The library is intentionally dependency-free: please do not add runtime dependencies without discussion in an issue first.

## Pull requests

- Add or update tests for any metric or CLI change.
- Keep metric definitions documented and deterministic.
- Describe the evaluation scenario your change supports.

## Issues

Bug reports should include a minimal `EvalCase` or JSONL example, the expected metric value, and the value you observed.
