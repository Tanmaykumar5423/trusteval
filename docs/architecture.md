# Architecture

TrustEval is a local-first Python package with a thin CLI and optional FastAPI/Streamlit front
ends. It depends on SQLite for run persistence and on a content-addressed cache for repeat-free
LLM calls.

## Evaluation pipeline

1. `dataset.load_dataset` validates JSONL rows with Pydantic v2 and computes a canonical
   SHA-256 `content_hash`.
2. `runner.run_evaluation` builds a `RunRecord` (plus `config_hash` and `dataset_hash`),
   dispatches cases through a `TargetAdapter` (`LiteLLMAdapter`, `CallableAdapter`, or a custom
   adapter wrapping `ReferenceRAGApp` / `AgentApp`) with bounded concurrency, and persists each
   output and score as it completes so interrupted runs can resume by ID.
3. Evaluators are looked up in `evaluators/registry.py` (built-ins plus `trusteval.evaluators`
   entry points) and run in worker threads via `asyncio.to_thread`.
4. `store.SQLiteStore` writes datasets, cases, runs, outputs, scores, human labels, and judge
   reports (`trusteval.db`). `cache.ResponseCache` is the separate SQLite LLM response cache
   (`trusteval_cache.db`).

## Statistics and gate

`stats.py` implements the paired bootstrap CI, paired permutation test, and t-based MDE using
vectorised numpy loops. `gate.py` maps comparisons to `PASS` / `FAIL` / `INCONCLUSIVE`,
applies Holm correction across evaluator families, renders the GitHub PR Markdown, and can read
exported run snapshots (`trusteval export`) so CI jobs do not need the database. `cli.py`
exposes `run`, `export`, and `gate` with stable exit codes (0 PASS, 1 FAIL, 2 error,
3 INCONCLUSIVE).

## Judge reliability and probes

`calibration.py` computes agreement metrics, bootstrap CIs, and fail-class precision/recall.
`probes.py` implements position-swap, verbosity, and cross-model self-preference experiments
(optional thread-parallel workers). `reports.py` assembles `JudgeReport` records and the
comparison table. `scripts/` contains the reproducible live runners (`build_calibration_set.py`,
`label_calibration_set.py`, `run_judge_calibration.py`, `run_case_studies.py`) that use
thread-safe JSONL caches under `data/`; generated Markdown/JSON reports live in `docs/reports/`.

## Apps and UI

- `apps/rag_app.py`: `TfidfRetriever`, `EmbeddingRetriever`, `ReferenceRAGApp` with traces.
- `apps/agent_env.py`: deterministic `MockToolEnv`, JSON tool protocol, `ToolCallingLLMPolicy`,
  and `AgentApp`.
- `api.py`: read-only FastAPI endpoints for health, runs, run summaries, judge reports, and
  failure inspection.
- `ui/dashboard_app.py` and `ui/labeling_app.py`: Streamlit dashboard and human labeling UI.

See `docs/adr/` for ADRs 0001–0003 and `docs/concepts.md` for definitions.
