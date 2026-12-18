# ADR 0001: Evaluator Plugin Interface

- **Status:** Accepted
- **Date:** 2026-11-24

## Context
TrustEval needs to support four distinct evaluator families (deterministic, LLM-judge, RAG, and agent) while keeping custom evaluators under 30 lines of user code.

## Decision
Standardize on a single async-compatible interface:

```python
class Evaluator(Protocol):
    name: str
    version: str

    def evaluate(
        self,
        case: Case,
        output: str,
        trace: Trace | None = None,
    ) -> Score: ...
```

- `case` carries `input`, `reference`, `metadata`, and `tags`.
- `output` is the final target response string.
- `trace` is optional and carries retrieved chunks (RAG) or tool-call steps (agent).
- `Score` is a Pydantic v2 model containing `value` (`float | None`), `label` (`str | None`), `status` (`ok | failed | skipped`), `rationale`, `judge_model`, `cost_usd`, `latency_ms`, and `raw_json`.

## Consequences
- Every built-in and third-party evaluator shares one contract, simplifying runner orchestration, caching, and SQLite persistence.
- Evaluators that do not need traces (deterministic, basic rubric judge) simply ignore `trace`.
