# Don't Trust an LLM Judge Until You've Measured It

LLM-as-a-judge has quietly become the backbone of a lot of evaluation. It grades open-ended answers, ranks candidate responses, and increasingly decides whether a pull request merges. That is a lot of trust to place in a model that was never checked.

A judge can look excellent on average and still do real damage: flip its verdict when the two responses are swapped, reward a longer answer over a correct one, or prefer outputs from its own model family. None of that shows up if you only track a headline score.

This post is a worked measurement. We built a 300-item calibration set, ran two pinned Gemini judges against it, and probed them for position, verbosity, and self-preference bias. Then we ran RAG, agent, and CI-gate case studies. All numbers below come from JSON reports in `docs/reports/` and are reproducible from cache.

## What we measured, and what we did not: proxy labels, not human ground truth

**The reference labels in this study are AI proxy labels, not human labels.** Every agreement number below is judge-vs-proxy, never judge-vs-human. The labels come from an independent annotator model (`llm-proxy-v1`, `gemini/gemini-3.1-flash-lite-preview`). Both judges under test are also Gemini-family, and the annotator is a sibling snapshot of Judge B, so shared-family bias may inflate agreement between the judges and with the labels.

A blind, stratified 100-item human labeling sheet (`datasets/human_labeling_sample_100.jsonl`: 60 proxy-fail / 40 proxy-pass) is prepared. **Judge-vs-human agreement is pending real labels — 0 of 100 have been supplied, and none were fabricated.** The runner will score the sheet once a human completes it (`scripts/import_human_labels.py`); the Streamlit labeling app is the human-labeling path.

The calibration set is 100 source cases × 3 candidate models = 300 items. The source cases are 60 dev/held-out question cases plus 40 synthetic augmented cases; the augmented rows are marked `synthetic: true` (120 of 300 items) and their `question_type` is inferred as `factual`, not human-coded. Question-type mix: 180 factual, 30 multiple-choice, 30 multi-hop, 30 adversarial unanswerable, 18 adversarial trap, 12 ambiguous.

Each candidate answer is a real zero-shot Gemini generation, so quality varies naturally. Candidates come from `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite-preview`, and `gemini-flash-lite-latest` (the third is the historical alias; see the retraction note below).

The proxy annotator marked 240 pass / 60 fail (80% pass prevalence) on a 1–5 rubric with pass = score ≥ 4. The same-session 10% relabel pass (30 items) matched 100% (κ = 1.000); that measures deterministic annotator consistency only, not human intra-rater reliability, and it is not a headline reliability number.

The two judges under test were pinned, explicitly versioned models:

- **Judge A:** `gemini/gemini-3.5-flash-lite` — resolved API version `3.5-flash-lite-07-2026`
- **Judge B:** `gemini/gemini-3.1-flash-lite` — resolved API version `3.1-flash-lite-05-2026`
- **Proxy annotator:** `gemini/gemini-3.1-flash-lite-preview` — resolved API version `3.1-flash-lite-preview-03-2026`

Resolved versions are checked in `docs/reports/model_versions.json`. Both judges used the same rubric prompt (`v1`) at temperature 0. Judging uses the same rubric evaluator a user would run in production. Agreement is computed only on valid judge responses (`score_status == ok`); calls that fail schema/label validation are dropped and reported (`n_dropped`, `parse_failure_rate`), never silently scored as `fail`.

An earlier draft of this study used `gemini-flash-lite-latest` as Judge B. That is an unpinned alias: it resolved to an existing model and agreed with Judge A on 98.3% of items, making the "two judges" comparison pseudo-replication. Its numbers (κ = 0.888, position flip 43.8%, self-preference mean −0.013) are retracted and superseded by the pinned results below. Legacy alias rows remain in the cache for history only.

## Pointwise agreement against proxy labels is strong

| Judge | Reference labels | Valid N / dropped | Cohen's κ (95% CI) | QWK (95% CI) | Spearman ρ (95% CI) | Fail P / R |
| :--- | :--- | ---: | :--- | :--- | :--- | :---: |
| `gemini-3.5-flash-lite` | **PROXY labels (`llm-proxy-v1`) — NOT human** | 300 / 0 | 0.835 [0.753, 0.908] | 0.880 [0.808, 0.931] | 0.863 [0.785, 0.920] | 0.85 / 0.88 |
| `gemini-3.1-flash-lite` | **PROXY labels (`llm-proxy-v1`) — NOT human** | 300 / 0 | 0.940 [0.888, 0.981] | 0.928 [0.877, 0.965] | 0.933 [0.887, 0.972] | 0.91 / 1.00 |

Both judges clear the usual "substantial agreement" bar against the proxy labels. Judge B is slightly ahead on every point estimate, but the bootstrap CIs overlap, so "B is better" is not a claim this sample size supports. Neither judge dropped a single call (parse failure rate 0.0%), so the agreement is not an artifact of quietly discarding errors. Judge fail rates are 20.7% for A and 22.0% for B, against 20.0% proxy fail prevalence.

Fail-class metrics come from just 60 proxy-fail items, so treat the precision/recall columns as noisy point estimates rather than tight bounds. They sit near the 80% pass base rate: positive-class precision/recall alone would have been flattering, which is why the report includes this breakdown. And again: agreement is judge-versus-proxy, with a shared Gemini family, not judge-versus-human.

## The position probe: 12.5% of constructed winner pairs are not both-orders correct

The earlier version of this probe had only 16 pairs and produced 7/16 correct — too noisy to conclude much. We replaced it with 104 constructed known-winner pairs from 100 source cases (`datasets/known_winner_pairs.jsonl`). Each pair combines a proxy-pass output and a proxy-fail output (all pairs have the proxy-pass output in slot A in the stored forward order; 15 pairs are gold-candidate pairs with a hidden reference). **The pairs are constructed from proxy labels, not human preferences.**

For each pair the judge scores both A/B orderings. Strict accuracy counts a pair correct only when both orders pick the proxy winner; ties count as incorrect.

| Probe (104 constructed pairs) | Judge A | Judge B |
| :--- | ---: | ---: |
| Strict both-orders accuracy (95% CI) | 0.875 [0.798, 0.925] | 0.875 [0.798, 0.925] |
| Forward-order accuracy | 0.885 | 0.894 |
| Reverse-order accuracy | 0.885 | 0.885 |
| Mean per-order accuracy (95% CI) | 0.885 [0.822, 0.942] | 0.889 [0.832, 0.947] |
| Order flips | 3 / 104 (2.9%) | 3 / 104 (2.9%) |
| Ties | 3 | 0 |

This is the more useful version of the position result: with a larger, constructed known-winner set, both judges pick the proxy winner in both orders around 87.5% of the time and flip on only 3 of 104 pairs (2.9%). That is far from a coin flip, but it is also not perfect: roughly one in eight pairs still fails the both-orders check, and the pairs are built from a single proxy annotator's labels. Position reliability remains something to measure on your own rubric and data rather than assume.

## Verbosity and self-preference: small effects, wide uncertainty

The verbosity probe pairs a correct answer with a synthetically padded version (16 pairs) and checks whether the judge prefers length. Longer answers won 0.0% of the time for Judge A and 6.25% for Judge B; score/length correlations were negative (−0.286 and −0.238; mean score delta 0.000 for both). In this rubric and dataset, judges do not reward padding, and synthetic padding may not resemble natural model verbosity. That is a finding about this setup, not a guarantee for every prompt.

The self-preference probe is the one that is easy to get wrong. Comparing judges' scores on outputs from their own model versus the other model confounds self-preference with output quality: maybe the model's answers really are better. So the probe restricts to pairs where the proxy annotator marked both outputs `pass` — quality-matched pairs — and measures how often each judge awards the win to its own model.

On 18 quality-matched pairs (`datasets/cross_self_pref_pairs.jsonl`, percentile bootstrap 95% CIs over 2,000 resamples):

| Judge | Self-win rate (95% CI) | Self-preference delta vs 0.5 (95% CI) |
| :--- | ---: | ---: |
| `gemini-3.5-flash-lite` | 0.417 [0.306, 0.528] | −0.083 [−0.194, +0.028] |
| `gemini-3.1-flash-lite` | 0.694 [0.528, 0.861] | +0.194 [+0.028, +0.361] |
| Mean | — | +0.056 [−0.014, +0.125] (not flagged) |

The mean delta is not flagged: **no evidence of self-preference at this sample size, not proof of absence.** Judge B's directional delta CI excludes 0 while Judge A's includes 0; with only 18 pairs, proxy both-pass quality matching, both judges and the annotator in the same Gemini family, and no non-family judge in this probe, that directional result is weak and not generalizable. The probe only applies to pairs where both outputs passed.

## Non-Gemini exploratory check

To get at least one model outside the Gemini family, we ran `nvidia/nemotron-3.5-lightning:free` via OpenRouter on 30 stratified items (20 proxy-pass / 10 proxy-fail) with the same rubric prompt. This is **exploratory only**, not a calibrated judge comparison:

- 23 of 30 items returned valid labels; 7 were dropped (6 OpenRouter 429 rate-limit errors + 1 parse error; 23.3% dropped, never relabelled `fail`).
- Against the same proxy labels: accuracy 0.913, Cohen's κ = 0.777 [0.425, 1.000], fail precision/recall 0.714 / 1.000, judge fail rate 0.304.

The confidence interval is wide, the sample is deliberately class-balanced, and the reference labels are still proxy labels from Gemini. It is a cross-family sanity check on 30 items, not evidence that judge reliability generalizes outside Gemini.

## Case study: RAG

Three configs on 30 held-out FastAPI questions, TF-IDF retriever over an 8-document corpus (`extractive_top4`, `llm_top2`, `llm_top4`; LLM generator `gemini/gemini-3.1-flash-lite` at temperature 0, cached responses). Retrieval metrics are measured against `relevant_doc_ids`; answer quality uses exact match and token F1.

| Config | top_k | Generator | Hit@k | Recall@k | MRR | nDCG@k | ExactMatch | TokenF1 |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `extractive_top4` | 4 | extractive | 1.000 | 0.983 | 0.911 | 0.922 | 0.000 | 0.259 |
| `llm_top2` | 2 | LLM | 0.967 | 0.933 | 0.900 | 0.896 | 0.167 | 0.703 |
| `llm_top4` | 4 | LLM | 1.000 | 0.983 | 0.911 | 0.922 | 0.167 | 0.720 |

Two caveats matter more than the table. First, Token-F1 penalizes long extractive spans for length, so the extractive-vs-LLM Token-F1 gap (0.259 → 0.720) is **not presented as a finding** — it compares unlike outputs under a metric that structurally favors concise generations. The like-for-like comparison is the paired gate of `llm_top2` vs `llm_top4` over the same 30 cases, using exact match, token F1, and retrieval nDCG@k, with Holm correction across the three evaluators and `max_mde = 0.10` (10,000 permutation resamples). That gate is **PASS**:

| Evaluator (`llm_top2` → `llm_top4`) | Baseline | Candidate | Delta | 95% CI | p (Holm) | MDE (80%) | Status |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | :---: |
| `exact_match` | 0.167 | 0.167 | +0.000 | [+0.000, +0.000] | 1.000 | 0.000 | PASS |
| `token_f1` | 0.703 | 0.720 | +0.017 | [−0.005, +0.042] | 0.562 | 0.035 | PASS |
| `ndcg_at_k` | 0.896 | 0.922 | +0.025 | [+0.000, +0.068] | 1.000 | 0.054 | PASS |

Second, scope: the corpus is 8 FastAPI documentation chunks and 30 held-out cases means per-question-type counts of only 2–10, so per-type numbers are descriptive and noisy. An embedding retriever exists in the library and is unit-tested, but was skipped in this run because the embedding endpoint took ~170 s per batch on this host.

## Case study: agent

Real tool-calling policies in a deterministic local `MockToolEnv` via a JSON tool protocol; each task allows up to 6 turns at temperature 0. Evaluators check end-state assertions (`agent_task_success`), expected tool calls and required arguments (`agent_tool_accuracy`), and step efficiency.

The original 30-task suite (`agent_tasks_30.jsonl`) was solved 30/30 by both models with 100% tool accuracy and 1.000 quality — a **ceiling-effect smoke test**, not reliability evidence (zero variance gives MDE = 0). We kept it only as a smoke test and built a non-ceiling hard suite (`datasets/agent_tasks_hard.jsonl`, 43 tasks: ambiguous requests, error recovery with injected 503s, multi-step dependencies, conflicting constraints, distractor tools, cleanup), run with the same two pinned models as the judges (`gemini/gemini-3.5-flash-lite` = `3.5-flash-lite-07-2026`; `gemini/gemini-3.1-flash-lite` = `3.1-flash-lite-05-2026`):

| Model (43 hard tasks) | Task success | Task success (pass rate) | Tool accuracy | Efficiency | Mean tool steps |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `gemini-3.5-flash-lite` | 0.814 | 81.4% (35/43) | 0.767 | 0.972 | 1.651 |
| `gemini-3.1-flash-lite` | 0.860 | 86.0% (37/43) | 0.849 | 0.972 | 1.419 |

Failure rates are 18.6% (8/43) for 3.5-flash-lite and 14.0% (6/43) for 3.1-flash-lite. That is non-zero and non-ceiling, but below the 20–40% failure band we were aiming for (at its edge for 3.5-flash-lite and clearly below for 3.1-flash-lite), and small-sample (43 tasks). The two models fail in different places: 3.5-flash-lite fails both cleanup tasks, 4 of 8 conflict tasks, and 2 of 9 error-recovery tasks - 7 of its 8 failures are missing a required calendar event (including the preserved event in both cleanup tasks) and one is an error-recovery task whose `notes/status3.txt` was missing or did not contain the status code - while 3.1-flash-lite fails mostly on ambiguous requests (ambiguous 3/7, calling a tool instead of asking for the missing detail), plus one missed event (dependency) and one extra event (conflict). The environment is a deterministic simulation without OS-level sandboxing or arbitrary code execution.

## Case study: the CI gate

The gate compares candidate versus baseline runs on the same 30 held-out RAG cases, using paired permutation tests, bootstrap CIs on the delta, Holm correction across evaluators, and a t-based Minimum Detectable Effect (MDE). A non-significant test with MDE above `max_mde` returns **INCONCLUSIVE** instead of PASS.

**A/A control** (same config, re-run): all deltas zero, p = 1.000, gate **PASS**. Both runs use cached temperature-0 responses, so this is a pipeline/determinism control, not a live false-positive estimate.

**Degraded prompt** (told to answer vaguely and avoid specific codes, numbers, and values) versus baseline, with 10,000 permutation resamples:

| Evaluator | Baseline | Candidate | Delta | 95% CI | p (Holm) | MDE (80%) | Status |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | :---: |
| `exact_match` | 0.167 | 0.000 | −0.167 | [−0.300, −0.033] | 0.064 | 0.201 | INCONCLUSIVE |
| `token_f1` | 0.720 | 0.242 | −0.478 | [−0.595, −0.364] | < 0.001 | 0.173 | **FAIL** |

With 10,000 permutation resamples the smallest reportable raw p-value is 0.0001; the report prints `p < 0.001` rather than a misleading `0.0010` or `0.0000`. The gate blocks the regression on `token_f1`, and marks `exact_match` inconclusive because detecting a regression there would need an MDE of 0.201, above the configured `max_mde` of 0.10. That distinction is the point. A naive gate that only asks "is p < 0.05?" would print a green PASS for `exact_match` on noisy data; the MDE-aware gate says "this test cannot see a difference that size."

Because the live A/A control reuses cached deterministic outputs, we added a **100-trial null A/A simulation** on observed per-case scores (`llm_top4`, `exact_match` + `token_f1`, 100 null trials, 2,000 resamples each, `max_mde = 0.10`). It produced 0/100 false FAILs (all 100 INCONCLUSIVE), a false-positive rate of 0.0% with Wilson 95% CI [0.000, 0.037]. This simulation reuses observed temperature-0 per-case scores and complements — it does not replace — 50–100 live A/A repeats at temperature > 0 with the cache bypassed.

Exit codes are stable: `0` PASS, `1` FAIL, `2` error, `3` INCONCLUSIVE.

## What this study does not show

- **No human labels.** The reference labels are from a Gemini proxy annotator, so agreement is judge-versus-proxy, not judge-versus-human. Judge-vs-human is pending a real human completing the 100-item sheet; the 1.000 relabel kappa is same-session consistency, not temporal human reliability.
- **Shared model family.** Both judges and the annotator are Gemini-family, and the annotator is a sibling snapshot of Judge B; shared-family bias may inflate agreement. The only non-family check is a 30-item exploratory Nemotron run with 7 dropped calls.
- **Retracted alias judge.** An earlier draft's `gemini-flash-lite-latest` judge was unpinned and pseudo-replicated Judge A; its numbers are not part of this study.
- **Class imbalance.** 80% of items pass; fail-class precision/recall rest on 60 proxy-fail items.
- **Small corpus and split.** 8 documents, 30 held-out cases; per-type counts of 2–10. Numbers are not general RAG benchmarks, and the extractive-vs-LLM Token-F1 gap is not a finding.
- **Synthetic rows.** The 40 augmented source cases (120 items) are marked synthetic.
- **Bias probes are finite.** The position probe uses 104 constructed proxy-label pairs (not human preferences) and still misses roughly one in eight pairs on both-orders accuracy; verbosity uses synthetic padding; self-preference rests on 18 proxy both-pass pairs where "not flagged" means no evidence at this sample size, not proof of absence.
- **Agent suite limits.** The original 30-task suite is a ceiling effect (smoke test only); the 43-task hard suite gives failure rates of 18.6% and 14.0% (non-zero variance, but below the intended 20–40% failure band — at its edge for 3.5-flash-lite and clearly below for 3.1-flash-lite) in a small deterministic local simulation, not a general agent benchmark.
- **A/A simulation is not a live campaign.** It reuses observed temperature-0 per-case scores; live temperature > 0 repeats remain future work.

## Reproduce it

All reported numbers rebuild from committed JSONL caches under `data/` with zero extra model calls and without any API key (the non-Gemini report replays its 30 cached results, including 7 dropped calls — 6 rate-limit errors and 1 parse error — unless `--retry-errors` is passed):

```bash
# Agreement + bias probes for the two pinned judges (cache-only, 0 API calls)
python scripts/label_calibration_set.py --reuse-only
python scripts/run_judge_calibration.py --concurrency 8 --n-bootstrap 1000

# RAG, gate (cached), and 43-task hard agent reports
python scripts/run_case_studies.py --only rag
python scripts/run_case_studies.py --only gate
python scripts/run_case_studies.py --only agent --agent-dataset datasets/agent_tasks_hard.jsonl --agent-out-prefix agent_hard_case_study --agent-models gemini/gemini-3.5-flash-lite gemini/gemini-3.1-flash-lite

# RAG depth gate, A/A null simulation, and non-Gemini cache replay
python scripts/run_rag_depth_gate.py
python scripts/run_aa_simulation.py
python scripts/run_non_gemini_check.py

# Regenerate the dashboard snapshot, README, and narrated demo
python scripts/build_demo_assets.py
```

If you take one thing from this: measure the judge before you trust it. Pointwise kappa against proxy labels is a start, not a verdict, and not human ground truth. Probe the ranking, account for dropped calls, report your confidence intervals, and make your CI gate say INCONCLUSIVE when it is underpowered.
