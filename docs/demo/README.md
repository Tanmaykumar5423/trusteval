# TrustEval Demo Assets

Generated from the actual recorded reports in `docs/reports/` (no hand-entered numbers).

| Asset | Path | Notes |
| :--- | :--- | :--- |
| Read-only dashboard snapshot | [`dashboard.html`](dashboard.html) | Self-contained HTML built from `docs/reports/*.json` |
| 2-minute narrated walkthrough | [`trusteval_demo.mp4`](trusteval_demo.mp4) | 133.4s, 13 slides, narrated=True, 3.2 MB |

## Headline numbers

| Judge | Reference labels | Valid N | Dropped | Cohen's kappa (95% CI) | QWK (95% CI) | Spearman rho (95% CI) | Fail P / R |
| :--- | :--- | ---: | ---: | :--- | :--- | :--- | :---: |
| `gemini-3.5-flash-lite` | **PROXY labels** (`llm-proxy-v1`) — NOT human | 300 | 0 | 0.835 [0.753, 0.908] | 0.880 [0.808, 0.931] | 0.863 [0.785, 0.920] | 0.85 / 0.88 |
| `gemini-3.1-flash-lite` | **PROXY labels** (`llm-proxy-v1`) — NOT human | 300 | 0 | 0.940 [0.888, 0.981] | 0.928 [0.877, 0.965] | 0.933 [0.887, 0.972] | 0.91 / 1.00 |

**Reference labels are AI proxy labels from `gemini-3.1-flash-lite-preview` (`llm-proxy-v1`), NOT human labels.** Human-vs-judge is pending: 0/100 human labels imported. Both judges are pinned Gemini models; shared-family bias with each other and the Gemini annotator may inflate agreement. An earlier draft's `gemini-flash-lite-latest` judge was an unpinned alias whose claims were retracted. The same-session relabel pass (κ = 1.000) measures consistency only and is not a headline reliability number. See `docs/limitations.md`.

## Additional evidence

- **Position probe**: strict both-orders accuracy on 104 constructed known-winner pairs (one proxy-pass + one proxy-fail; proxy labels, not human); both judges 0.875 [0.798, 0.925], 3/104 flips (2.9%). Earlier 7/16 probe superseded.
- **Self-preference probe** (18 quality-matched both-pass pairs): Judge A delta -0.083 [-0.194, +0.028], Judge B delta +0.194 [+0.028, +0.361], mean delta +0.056 [-0.014, +0.125] — not flagged: no evidence at this sample size, not proof of absence.
- **Non-Gemini exploratory check** (`nvidia/nemotron-3.5-lightning:free`): 23/30 valid, 7 dropped (23.3%); kappa 0.777 [0.425, 1.000], accuracy 91.3%. Exploratory only.
- **RAG depth gate** (`llm_top2` vs `llm_top4`, 30 held-out cases, 8-doc corpus): overall PASS; per-type n = 2-10. Token-F1 penalizes long extractive spans, so the extractive-vs-LLM Token-F1 jump is not presented as a finding.
- **A/A null simulation**: 100 trials, false-FAIL rate 0.0% (Wilson 95% CI [0.000, 0.037]); reuses observed temperature-0 scores and complements, not replaces, a live temperature>0 A/A campaign.
- **Agent case study**: primary evidence is the hard suite (`agent_tasks_hard.jsonl`, 43 tasks); the earlier 30-task suite is a ceiling-effect smoke test only. See `docs/reports/agent_hard_case_study.md` and `docs/reports/agent_case_study.md`.

## Rebuild

```bash
# Regenerate reports from the JSONL caches (0 extra model calls):
python scripts/label_calibration_set.py --reuse-only
python scripts/run_judge_calibration.py --concurrency 8 --n-bootstrap 1000
python scripts/run_case_studies.py --only rag
python scripts/run_case_studies.py --only gate
python scripts/run_case_studies.py --only agent --agent-dataset datasets/agent_tasks_hard.jsonl --agent-out-prefix agent_hard_case_study --agent-models gemini/gemini-3.5-flash-lite gemini/gemini-3.1-flash-lite
python scripts/run_rag_depth_gate.py
python scripts/run_aa_simulation.py
python scripts/run_non_gemini_check.py
python scripts/build_demo_assets.py
```

By default `run_non_gemini_check.py` replays all 30 cached results, including 6 rate-limit errors and 1 parse error; pass `--retry-errors` only when you want fresh API calls. The label, judge, RAG, gate, agent, and depth-gate reports replay from JSONL caches; no API key is needed for those cache-only runs.

The video needs Pillow, ffmpeg, and Windows SAPI narration (`scripts/make_narration.ps1`).
On other platforms, use `--no-audio` for a silent video or `--no-video` for HTML only.
