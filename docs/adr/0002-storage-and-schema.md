# ADR 0002: Storage Architecture and Schema

- **Status:** Accepted
- **Date:** 2026-11-24

## Context
Runs must be portable, zero-setup, resumable after mid-run failures, and capable of reusing a 300-item human calibration set across multiple judge prompts and models without re-labeling.

## Decision
Use **SQLite** (via SQLAlchemy) for structured relational metadata and **content-addressed JSONL** files for large traces/artifacts and LLM response caching.

Key schema choices:
1. **Decouple `human_labels` from `run_id`:** Key `human_labels` on `(case_id, output_hash)` rather than `output_id` alone so static calibration datasets can be re-scored by new judge versions.
2. **Track cost and status per score:** Store `status`, `cost_usd`, and `latency_ms` on `scores` as well as `outputs` so judge spend is tracked separately from target-model spend.
3. **Reproducibility metadata on `runs`:** Record `config_hash`, `git_sha`, `dataset_hash`, `seed`, `target`, and `model` on every run.

## Consequences
- Zero external database dependencies for local dev or CI.
- Idempotent writes and content-addressed caching allow killed runs to resume without re-paying for completed items.
