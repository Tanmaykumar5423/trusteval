# ADR 0003: Judge Prompt Versioning, Raw Output Storage, and Pairwise Defaults

- **Status:** Accepted
- **Date:** 2026-11-24

## Context
LLM judges are sensitive to prompt wording, output formatting failures, and presentation order (position bias). If only parsed numeric scores are stored, debugging judge drift or auditing failures becomes impossible.

## Decision
1. **Pin judge prompt versions in `RunConfig`:** Every judge prompt has an explicit semantic version and content hash recorded in the run config and `scores.evaluator_version`.
2. **Store raw judge output (`raw_json`):** Persist the full unparsed judge response alongside the parsed `value`/`label` and `rationale`. Failed schema parses after bounded retries are recorded with `status="failed"` rather than silently coerced to `0.0`.
3. **Position-swapped pairwise comparison by default:** Pairwise judges evaluate both `(A, B)` and `(B, A)` orders and surface position-flip rate as a first-class reliability metric.

## Consequences
- Slightly higher storage footprint and 2x calls for pairwise judging, mitigated by content-addressed response caching.
- Full auditability for judge calibration and failure analysis.
