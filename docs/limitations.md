# Limitations

Read this before quoting any number in the reports or README.

## Labels and judges

- **Reference labels are AI proxy labels, not human labels.** The 300-item calibration run
  uses an independent annotator model (`llm-proxy-v1`, `gemini/gemini-3.1-flash-lite-preview`),
  so every agreement number is judge-vs-proxy, not judge-vs-human. A blind, stratified
  100-item human labeling sheet (`datasets/human_labeling_sample_100.jsonl`, 60 proxy-fail /
  40 proxy-pass) is prepared and `scripts/import_human_labels.py` will score it once real labels
  are supplied. **Judge-vs-human agreement is pending; no human labels have been fabricated or
  imported.** The Streamlit labeling app is the human-labeling path.
- **Both judges and the annotator are Gemini-family.** Judge A is
  `gemini/gemini-3.5-flash-lite` (resolved `3.5-flash-lite-07-2026`), Judge B is
  `gemini/gemini-3.1-flash-lite` (resolved `3.1-flash-lite-05-2026`), and the proxy annotator is
  `gemini/gemini-3.1-flash-lite-preview` (`3.1-flash-lite-preview-03-2026`), a sibling snapshot
  of Judge B. Shared-family bias may inflate agreement between the judges and with the labels.
  No human or non-family judge is part of the two-judge calibration.
- **The earlier `gemini-flash-lite-latest` judge is retracted.** An earlier draft used an
  unpinned alias as Judge B; it resolved to an existing model and agreed with Judge A on 98.3%
  of items, making the "two judges" comparison pseudo-replication. Its numbers
  (κ = 0.888, position 43.8%, self-preference mean −0.013) are superseded and must not be
  quoted. Legacy alias rows remain in `data/judge_cache.jsonl` for history only.
- **Same-session relabel consistency is not a headline reliability number.** The 10% relabel
  pass (30 items) ran in the same session with the same model at temperature 0 and produced
  κ = 1.000. That measures deterministic annotator consistency, not human intra-rater drift or
  test-retest reliability, and must not be presented as evidence of label quality.
- **Class imbalance.** The calibration set is 80% pass (240 pass / 60 fail), so fail-class
  precision and recall rest on 60 items and have wide uncertainty. The human labeling sheet
  over-samples proxy-fail items (60 fail / 40 pass) to make judge-vs-human fail metrics less
  noisy, so it is not prevalence-matched to the calibration set.
- **Non-Gemini check is exploratory.** A single non-Gemini judge
  (`nvidia/nemotron-3.5-lightning:free` via OpenRouter) was run on 30 stratified items as an
  exploratory check only: 23/30 returned valid labels (6 OpenRouter 429 rate-limit errors +
  1 parse error, 23.3% dropped), accuracy 0.913, κ 0.777 [0.425, 1.000], fail precision/recall
  0.714 / 1.000. It is small, free-tier, and still scored against proxy labels.
- **Judge outputs can fail.** Agreement uses only valid responses (`score_status == ok`). Judge
  calls that fail schema/label validation are reported as `n_dropped` and `parse_failure_rate`
  and are never coerced into `fail`. The pinned Gemini judges returned valid labels on all 300
  items; the non-Gemini check did not.

## Bias probes

- **Position pairs are constructed, not human-labelled.** The 104 known-winner pairs in
  `datasets/known_winner_pairs.jsonl` come from 100 source cases and pair outputs that the proxy
  annotator labelled one `pass` and one `fail` (with 15 gold-candidate pairs whose reference is
  hidden from the judge). All pairs have the proxy-pass output in slot A in the stored
  `known_winner_forward='A'` order; accuracy is measured in both A/B orders. These are proxy
  labels on constructed pairs, not human preferences. Strict both-orders accuracy counts a pair
  correct only when both orders pick the winner; ties count as incorrect. The earlier 16-pair
  probe (7/16 correct) was underpowered and is superseded by this 104-pair probe.
- **Self-preference has 18 quality-matched pairs.** The cross-model probe uses only pairs where
  the proxy annotator marked both outputs `pass`, and measures each judge's win rate against
  the other model's output with percentile bootstrap 95% CIs (2,000 resamples). The mean delta
  is +0.056 [−0.014, +0.125] and is **not flagged: no evidence of self-preference at this
  sample size, not proof of absence**. Judge B's directional delta (+0.194 [+0.028, +0.361])
  excludes 0 while Judge A's (−0.083 [−0.194, +0.028]) includes 0; with 18 pairs, a shared
  Gemini family, and no non-family judge, that directional result is weak and not
  generalizable. Quality matching rests on proxy both-pass labels.
- **Verbosity pairs use synthetic padding.** Sixteen pairs compare a correct answer with a
  padded version; synthetic padding may differ from natural model verbosity. Correlations and
  win rates are descriptive at this sample size.
- **Probes cannot rule out rubric drift.** Position, verbosity, and self-preference probes
  cover specific failure modes; subtler drift remains possible when prompts or models change.

## Case studies

- **RAG corpus is tiny.** `datasets/fastapi_corpus.jsonl` has 8 FastAPI documentation chunks.
  The 30 held-out questions are stratified by `question_type` with only n = 2–10 per type, so
  per-type numbers are descriptive and noisy. These are pipeline demonstrations, not general
  RAG benchmarks.
- **Token-F1 does not support the extractive-vs-LLM comparison.** Token-F1 penalizes long
  extractive spans for length, so the jump from 0.259 (extractive top-4) to 0.720 (LLM top-4)
  is **not presented as a finding**. The like-for-like comparison is the paired gate of
  `llm_top2` vs `llm_top4` over the same 30 cases (`docs/reports/rag_depth_gate.md`), which is
  PASS under Holm correction with `max_mde = 0.10` (token_f1 delta +0.017 [−0.005, +0.042],
  Holm p = 0.562; nDCG delta +0.025 [+0.000, +0.068], Holm p = 1.000; exact_match delta 0;
  MDE 0.035 for token_f1).
- **Embedding retriever skipped.** On the evaluation host the embedding endpoint took roughly
  170 s per batch, so the RAG study uses TF-IDF retrieval. `EmbeddingRetriever` is unit-tested
  with a fake embedder.
- **Agent sandbox is deterministic local simulation.** `MockToolEnv` tests real LLM tool calls
  against a JSON protocol without OS-level sandboxing or arbitrary code execution.
- **The 30-task agent suite is a ceiling-effect smoke test.** Both original models solved
  30/30, so it demonstrates the tool loop but has zero variance and MDE = 0; it is not
  reliability evidence. The primary agent evidence is the 43-task hard suite
  (`docs/reports/agent_hard_case_study.md`), which targets error recovery, dependencies,
  ambiguous requests, conflicts, distractors, and cleanup. Observed task success is 0.814
  (35/43, 18.6% failure) for `gemini-3.5-flash-lite` and 0.860 (37/43, 14.0% failure) for
  `gemini-3.1-flash-lite` — non-ceiling with real variance, but below the intended 20–40%
  failure band (at its edge for 3.5-flash-lite at 18.6% and clearly below for 3.1-flash-lite
  at 14.0%), and only 43 tasks, so per-category numbers are small and noisy.
- **A/A false-positive check is a simulation, not a live campaign.** The live A/A gate check
  reuses cached deterministic temperature-0 responses. The 100-trial null simulation
  (`docs/reports/aa_simulation.md`) reuses observed per-case scores under null label
  permutations: 0/100 false FAILs (Wilson 95% CI [0.000, 0.037]), all 100 INCONCLUSIVE. It
  complements but does not replace 50–100 live A/A repeats at temperature > 0 with the cache
  bypassed.
- **Gate p-values are Monte Carlo.** With 10,000 permutation resamples the smallest
  reportable p-value is < 0.001 (`format_p_value` shows `<0.001` rather than a raw 0.0010 or
  0.0000). Do not read `p < 0.001` as an exact p-value.

## Data and infrastructure

- **Augmented questions are synthetic.** 40 augmented source cases (120 of 300 calibration
  items) are marked `metadata.synthetic: true`; their `question_type` is inferred as `factual`,
  not human-coded.
- **No multi-user auth.** The FastAPI and Streamlit apps are intended for read-only local or
  single-team demo use; the dashboard opens SQLite read-only.
- **Agent data files and caches.** `data/*.jsonl` response caches are committed so the study
  rebuilds with zero extra API calls; `data/*.db`, `.coverage`, `.env`, and virtualenvs are
  ignored. Keys are never committed.
