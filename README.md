# TrustEval

> *Don't trust an LLM judge until you've measured it.*

TrustEval is a lightweight, local-first evaluation framework for LLM applications. It does
three things and tries to do them honestly:

1. **Evaluates LLM apps** — RAG pipelines, tool-using agents, or plain prompts — from one CLI
   or Python SDK, using deterministic evaluators first and LLM judges second.
2. **Measures LLM-judge reliability** — calibration against human (or explicitly labeled
   proxy) labels with Cohen's κ, quadratic weighted κ, Spearman ρ, and bootstrap confidence
   intervals, plus position, verbosity, and cross-model self-preference probes.
3. **Blocks regressions in CI** — paired bootstrap CIs, sign-flip permutation tests, Holm
   correction across evaluators, and a t-based Minimum Detectable Effect, so an underpowered
   test returns **INCONCLUSIVE** instead of a false PASS.

## Headline result

On a 300-item calibration set (100 source cases × 3 candidate models, 60 dev/held-out source
cases + 40 synthetic augmented cases = 120 synthetic items; 80% pass prevalence), two pinned
Gemini judges were scored against rubric labels from an independent proxy annotator
(`llm-proxy-v1`, `gemini/gemini-3.1-flash-lite-preview`).

| Judge | Reference labels | Valid N / dropped | Cohen's κ (95% CI) | QWK (95% CI) | Spearman ρ (95% CI) | Fail P / R |
| :--- | :--- | ---: | :--- | :--- | :--- | :---: |
| `gemini-3.5-flash-lite` | **PROXY labels (`llm-proxy-v1`) — NOT human** | 300 / 0 | 0.835 [0.753, 0.908] | 0.880 [0.808, 0.931] | 0.863 [0.785, 0.920] | 0.85 / 0.88 |
| `gemini-3.1-flash-lite` | **PROXY labels (`llm-proxy-v1`) — NOT human** | 300 / 0 | 0.940 [0.888, 0.981] | 0.928 [0.877, 0.965] | 0.933 [0.887, 0.972] | 0.91 / 1.00 |

**The reference labels are AI proxy labels, not human labels.** Both judges and the proxy
annotator are Gemini-family (the annotator `gemini-3.1-flash-lite-preview` is a sibling
snapshot of Judge B), so shared-family bias may inflate agreement. A blind 100-item human
labeling sheet (`datasets/human_labeling_sample_100.jsonl`: 60 proxy-fail / 40 proxy-pass) is
prepared, but **judge-vs-human agreement is pending real labels** and is never fabricated. No
human labels have been imported yet (0/100). The same-session 10% relabel pass produced
κ = 1.000, which measures deterministic consistency only and is **not** a headline reliability
number. An earlier draft's `gemini-flash-lite-latest` judge was an unpinned alias that
resolved to an existing model and agreed with Judge A on 98.3% of items; its two-judge claims
(κ = 0.888, position 43.8%, self-preference mean −0.013) are retracted.

Both pinned judges returned schema-valid labels on all 300 items (parse failure rate 0.0%,
0 dropped). On bias probes:

- **Position (known-winner pairs):** on 104 constructed pairs — one proxy-pass and one
  proxy-fail output per pair, 15 with a hidden gold reference — strict both-orders accuracy is
  **0.875 [0.798, 0.925]** for both judges, with 3/104 flips (2.9%). Pairs are constructed
  from proxy labels, not human preferences; the earlier 16-pair probe (7/16) was
  underpowered and is superseded.
- **Cross-model self-preference:** 18 quality-matched both-pass pairs. Judge A delta
  −0.083 [−0.194, +0.028] (self-win 0.417 [0.306, 0.528]), Judge B delta +0.194
  [+0.028, +0.361] (self-win 0.694 [0.528, 0.861]), mean delta +0.056 [−0.014, +0.125] —
  **not flagged: no evidence at this sample size, not proof of absence**. Judge B's
  directional CI excludes 0 while Judge A's includes 0, but with 18 pairs, shared Gemini
  family, and no non-family judge in the probe, that directional result is weak and not
  generalizable.
- **Non-Gemini exploratory check:** `nvidia/nemotron-3.5-lightning:free` on 30 stratified
  items returned 23 valid labels and dropped 7 (6 OpenRouter 429 rate limits + 1 parse error,
  23.3%); accuracy 0.913, κ 0.777 [0.425, 1.000], fail precision/recall 0.714 / 1.000.
  Exploratory only, still scored against proxy labels.

The rest of the study, with its own limits spelled out:

- **RAG:** `extractive_top4`, `llm_top2`, and `llm_top4` on 30 held-out FastAPI questions
  over an 8-document corpus (per-type n = 2–10, descriptive only). Token-F1 penalizes long
  extractive spans, so the extractive-vs-LLM Token-F1 jump (0.259 → 0.720) is **not** a
  finding. The like-for-like paired gate of `llm_top2` vs `llm_top4` is **PASS** under Holm
  correction with `max_mde = 0.10`: token_f1 delta +0.017 [−0.005, +0.042], Holm p = 0.562,
  MDE 0.035; nDCG delta +0.025 [+0.000, +0.068], Holm p = 1.000; exact_match delta 0.
- **Agent:** the primary evidence is the **43-task hard suite** (`agent_tasks_hard.jsonl`)
  with two pinned models: on `gemini-3.5-flash-lite` task success was 0.814 (35/43; tool accuracy
  0.767, efficiency 0.972) and on `gemini-3.1-flash-lite` 0.860 (37/43; tool accuracy 0.849,
  efficiency 0.972). Failure rates are 18.6% and 14.0%: non-zero and non-ceiling with real
  variance, but below the intended 20–40% failure band (at its edge for 3.5-flash-lite and
  clearly below for 3.1-flash-lite) and only 43 tasks, so these are small-sample estimates.
  The earlier 30-task suite was solved 30/30 by both models and is kept only as a
  **ceiling-effect smoke test** (zero variance gives MDE = 0).
- **CI gate:** **PASS** on an A/A control and **FAIL** on a deliberately degraded prompt
  (`token_f1` delta −0.478 [−0.595, −0.364], Holm p < 0.001, MDE 0.173), while correctly
  marking `exact_match` **INCONCLUSIVE** (delta −0.167 [−0.300, −0.033], MDE 0.201 >
  `max_mde` 0.10). p-values below 0.001 are displayed as `p < 0.001` (10,000 permutation
  resamples). Because the live A/A control uses cached temperature-0 outputs, a 100-trial
  null simulation on observed per-case scores was added: **0/100 false FAILs** (all 100
  INCONCLUSIVE), false-positive rate 0.0% (Wilson 95% CI [0.000, 0.037]). The simulation
  complements, and does not replace, 50–100 live A/A repeats at temperature > 0 with the
  cache bypassed.

## What is in the box

- **Evaluation runner** (`trusteval run`): Pydantic-validated datasets, LiteLLM or mock
  targets, RAG (`ReferenceRAGApp`) and agent (`AgentApp`) targets, deterministic + judge +
  RAG + agent evaluators, SQLite persistence, content-addressed response cache, resume by run
  ID, budget caps.
- **Judge reliability** (`trusteval.calibration`, `trusteval.probes`): agreement metrics with
  bootstrap CIs, fail-class prevalence/precision/recall, dropped-call and parse-failure
  accounting (judge failures are never scored as `fail`), and three bias probes.
- **Regression gate** (`trusteval gate`, `trusteval export`): PASS / FAIL / INCONCLUSIVE with
  stable exit codes, Holm correction, t-based MDE, Markdown PR comments, and file-based mode
  for CI jobs with no database.
- **Apps**: read-only FastAPI service, Streamlit dashboard, and a Streamlit human-labeling UI.
- **Recorded reports**: 300-item two-judge calibration, 104-pair known-winner position probe,
  18-pair self-preference probe, non-Gemini exploratory check, RAG and hard-agent case
  studies, RAG depth gate, gate demo, A/A simulation, and human-labeling sheet — all
  reproducible from committed JSONL caches under `data/` with zero extra model calls.

## Quickstart

```bash
uv sync --extra dev --extra ui

# 1. Verify the installation
uv run trusteval check

# 2. Run an evaluation locally (mock target, no API key)
uv run trusteval run -d datasets/rag_fastapi_heldout_test_30.jsonl \
  -m mock -e exact_match -e token_f1

# 3. Export a run snapshot, then gate a candidate against it (file-based CI mode)
uv run trusteval export <baseline_run_id> --out baseline.json --db trusteval.db
uv run trusteval export <candidate_run_id> --out candidate.json --db trusteval.db
uv run trusteval gate --baseline-file baseline.json --candidate-file candidate.json \
  -e exact_match -e token_f1 --max-mde 0.10 --correction holm

# 4. Launch the read-only dashboard (or open docs/demo/dashboard.html for the snapshot)
uv run streamlit run src/trusteval/ui/dashboard_app.py
```

For real models, set `GEMINI_API_KEY` (or the LiteLLM provider key) in `.env` and pass a
pinned LiteLLM model name such as `-m gemini/gemini-3.5-flash-lite` (avoid unpinned `-latest`
aliases for judge comparisons). Exit codes for `gate`: `0` PASS, `1` FAIL, `2` error,
`3` INCONCLUSIVE.

## Reproducible study

All reported numbers come from `docs/reports/*.json` and are rebuilt from committed JSONL
caches with zero extra model calls (see `scripts/`). `.env`, `*.db`, and `.coverage` are never
committed.

| Artifact | What it shows |
| :--- | :--- |
| [`docs/reports/judge_comparison.md`](docs/reports/judge_comparison.md) | Two pinned Gemini judges on the 300-item calibration set: κ / QWK / ρ with 95% CIs, valid N, dropped calls, fail-class precision/recall, 104-pair known-winner position probe, verbosity, 18-pair cross-model self-preference |
| [`docs/reports/calibration_labeling.md`](docs/reports/calibration_labeling.md) | How the 300 items were generated and annotated (proxy annotator `llm-proxy-v1`), 10% same-session relabel consistency (not a headline number) |
| [`docs/reports/human_labeling_sample.md`](docs/reports/human_labeling_sample.md) · [`human_vs_judge_100.md`](docs/reports/human_vs_judge_100.md) | Blind 100-item human labeling sheet (60 proxy-fail / 40 proxy-pass); judge-vs-human **pending** until real labels are supplied |
| [`docs/reports/non_gemini_check.md`](docs/reports/non_gemini_check.md) | Exploratory non-Gemini judge check: 23/30 valid, 7 dropped |
| [`docs/reports/rag_case_study.md`](docs/reports/rag_case_study.md) · [`rag_depth_gate.md`](docs/reports/rag_depth_gate.md) | `extractive_top4` vs `llm_top2` vs `llm_top4` on 30 held-out FastAPI questions; like-for-like paired depth gate |
| [`docs/reports/agent_hard_case_study.md`](docs/reports/agent_hard_case_study.md) · [`agent_case_study.md`](docs/reports/agent_case_study.md) | Hard 43-task agent suite (non-ceiling evidence) and 30-task smoke suite (ceiling effect) |
| [`docs/reports/gate_demo.md`](docs/reports/gate_demo.md) · [`aa_simulation.md`](docs/reports/aa_simulation.md) | A/A control PASS, degraded prompt FAIL, underpowered evaluator INCONCLUSIVE; 100-trial null A/A simulation |
| [`docs/reports/model_versions.json`](docs/reports/model_versions.json) | Resolved API model versions for the pinned models |
| [`docs/demo/dashboard.html`](docs/demo/dashboard.html) | Self-contained read-only dashboard snapshot built from the reports |
| [`docs/demo/trusteval_demo.mp4`](docs/demo/trusteval_demo.mp4) | 2-minute narrated walkthrough |
| [`docs/blog/dont-trust-an-llm-judge.md`](docs/blog/dont-trust-an-llm-judge.md) | Write-up: measured judge agreement, bias probes, and what the study does not claim |

## Documentation

- [Docs index](docs/index.md)
- [Concepts](docs/concepts.md) — records, evaluators, reliability metrics, gate statuses
- [CLI Reference](docs/cli.md) — `run`, `export`, `gate`
- [Write Your Own Evaluator](docs/custom-evaluator.md)
- [CI Regression Gate](docs/ci-gate.md) — end-to-end GitHub Actions workflow
- [Architecture & Schema](docs/architecture.md)
- [Limitations](docs/limitations.md) — read this before quoting any number
- [Reports & blog](docs/index.md#measured-results)

## Development checks

```bash
uv run ruff format --check src tests scripts
uv run ruff check src tests scripts
uv run mypy src tests
uv run pytest --cov=trusteval --cov-fail-under=80
```

The CI workflow runs lint, format, strict typing, tests with the 80% coverage gate, secret
scanning, and dependency audit.

## License

MIT — see [`LICENSE`](LICENSE).
