# Calibration Labeling Report (AI proxy annotator)

- Annotator ID: `llm-proxy-v1` using `gemini/gemini-3.1-flash-lite-preview`
- Relabel annotator ID: `llm-proxy-v1-relabel`
- Items labeled: **300 / 300**
- Pass prevalence: **80.0%** (240 pass / 60 fail)
- Score distribution (1-5): `{'1': 34, '2': 14, '3': 12, '4': 6, '5': 234}`

> **Honesty note:** These are rubric-based labels from an independent LLM annotator, not
> labels produced by a human. The 10% relabel pass was run in the same session, not a week
> later. Use the Streamlit labeling app (`src/trusteval/ui/labeling_app.py`) and re-run
> `scripts/run_judge_calibration.py --annotator <human-id>` for genuine human labels.

## Pass/fail by question type

| Question type | Pass | Fail | Pass rate |
| :--- | ---: | ---: | ---: |
| adversarial_trap | 12 | 6 | 66.7% |
| adversarial_unanswerable | 9 | 21 | 30.0% |
| ambiguous | 10 | 2 | 83.3% |
| factual | 155 | 25 | 86.1% |
| multi_hop | 27 | 3 | 90.0% |
| multiple_choice | 27 | 3 | 90.0% |

## Pass/fail by candidate model

| Candidate model | Pass | Fail | Pass rate |
| :--- | ---: | ---: | ---: |
| `gemini/gemini-3.1-flash-lite-preview` | 78 | 22 | 78.0% |
| `gemini/gemini-3.5-flash-lite` | 79 | 21 | 79.0% |
| `gemini/gemini-flash-lite-latest` | 83 | 17 | 83.0% |

## Same-session relabel consistency (10% subsample)

- Pairs relabeled: 30
- Label agreement rate: 100.0%
- Cohen's kappa: **1.000** (95% CI 1.000 to 1.000)
- Quadratic weighted kappa (1-5 scores): 1.0
- Spearman rho (1-5 scores): 1.0
- Exact score match rate: 100.0%

_Same-session deterministic re-labeling tests annotator consistency, not human intra-rater drift across time._
