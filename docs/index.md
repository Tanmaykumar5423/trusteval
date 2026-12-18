# TrustEval

> *Don't trust an LLM judge until you've measured it.*

TrustEval is a lightweight, local-first evaluation framework for LLM applications.
It does three things and tries to do them honestly:

1. **Evaluates LLM apps** — RAG pipelines, tool-using agents, or plain prompts — from one
   CLI or Python SDK, with deterministic evaluators first and LLM judges second.
2. **Measures LLM-judge reliability** — human (or explicitly labeled proxy) calibration with
   Cohen's κ, quadratic weighted κ, Spearman ρ, and bootstrap confidence intervals, plus
   automated position, verbosity, and cross-model self-preference probes.
3. **Blocks regressions in CI** — paired bootstrap CIs, sign-flip permutation tests, Holm
   correction across evaluators, and a t-based Minimum Detectable Effect so an underpowered
   test returns **INCONCLUSIVE** instead of a false PASS.

## Start here

- [Concepts](concepts.md) — the data model, judge reliability metrics, and gate statuses.
- [CLI Reference](cli.md) — `run`, `export`, and `gate`.
- [CI Regression Gate](ci-gate.md) — end-to-end GitHub Actions workflow and thresholds.
- [Write Your Own Evaluator](custom-evaluator.md) — implementing the evaluator protocol.
- [Architecture](architecture.md) — pipeline, stores, caches, and UI.
- [Limitations](limitations.md) — what the current study does **not** claim. Read this first.

## Measured results

All calibration agreement is against **AI proxy labels (`llm-proxy-v1`), NOT human labels**;
human-vs-judge is pending real labels.

- [Judge reliability comparison](reports/judge_comparison.md) — two pinned Gemini judges on the
  300-item calibration set: agreement with CIs, dropped-call rates, fail-class metrics,
  104-pair known-winner position probe, verbosity, and 18-pair cross-model self-preference.
- [Calibration labeling](reports/calibration_labeling.md) — how the 300 items were generated
  and annotated (proxy annotator), including the 10% same-session relabel consistency check.
- [Human labeling sheet](reports/human_labeling_sample.md) — blind 100-item sample
  (60 proxy-fail / 40 proxy-pass); [judge-vs-human](reports/human_vs_judge_100.md) is pending.
- [Non-Gemini exploratory check](reports/non_gemini_check.md) — 30 stratified items,
  23 valid / 7 dropped, exploratory only.
- [RAG case study](reports/rag_case_study.md) — 30 held-out FastAPI questions over an
  8-document corpus; Token-F1 extractive comparison is not a finding.
- [RAG depth gate](reports/rag_depth_gate.md) — like-for-like `llm_top2` vs `llm_top4` paired
  gate: PASS.
- [Agent hard suite](reports/agent_hard_case_study.md) — 43 non-ceiling tasks, two pinned
  models (task success 0.814 and 0.860), deterministic `MockToolEnv`.
- [Agent smoke suite](reports/agent_case_study.md) — 30 tasks, ceiling effect; smoke test only.
- [Gate demo](reports/gate_demo.md) — A/A PASS, degraded-prompt FAIL, outputs preserved.
- [A/A null simulation](reports/aa_simulation.md) — 100 null trials, 0 false FAILs (Wilson
  CI [0.000, 0.037]).
- [Model versions](reports/model_versions.json) — resolved API versions for pinned models.
- [Blog: Don't Trust an LLM Judge Until You've Measured It](blog/dont-trust-an-llm-judge.md).

## Demo

- [Demo README](demo/README.md) — narrated demo video and the read-only dashboard
  snapshot generated deterministically from `docs/reports/*.json`.

## Repository

The top-level [`README.md`](../README.md) on GitHub has the quickstart, headline results, and
links. The full report sources live under `docs/reports/` and `datasets/`.
