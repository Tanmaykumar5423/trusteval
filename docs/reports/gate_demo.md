# Regression Gate Demo

- Dataset: `datasets/rag_fastapi_heldout_test_30.jsonl` (30 held-out FastAPI QA cases)
- Target: `ReferenceRAGApp` (TF-IDF retriever, top_k=4, `gemini/gemini-3.1-flash-lite` generator)
- Baseline prompt: precise, answer only from context.
- Degraded prompt: vague answers that avoid naming specific codes, numbers, or values.
- Gate: paired permutation test on per-case scores, 95% bootstrap CI on delta, Holm correction across evaluators, `max_mde=0.10` (INCONCLUSIVE when underpowered).
- Permutation resamples: 10000 per comparison (Monte Carlo p-value resolution 0.0001 raw, before Holm correction). p-values below 0.001 are shown as `p < 0.001`.

## A/A control (identical baseline re-run)

Runs: baseline `6a9015bf12fe`, A/A `6dafc1539943` — expected **PASS**. Both runs use cached temperature-0 responses, so this is a pipeline/determinism control, not a live false-positive estimate. A 100-trial null simulation at temperature>0-equivalent variance is in `docs/reports/aa_simulation.md` (0/100 FAIL, Wilson 95% CI [0.000, 0.037]).

## TrustEval Regression Gate: **PASS**

| Evaluator | Baseline | Candidate | Delta | 95% CI | p-value | p (Holm) | MDE (80%) | Status |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: |
| `exact_match` | 0.167 | 0.167 | +0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | 0.000 | PASS |
| `token_f1` | 0.720 | 0.720 | +0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | 0.000 | PASS |

_p-values are Holm-adjusted across 2 evaluator test(s) to control the family-wise false-positive rate._

## Degraded prompt vs baseline

Runs: baseline `6a9015bf12fe`, degraded `a26ae013c6f3` — expected **FAIL**.

## TrustEval Regression Gate: **FAIL**

| Evaluator | Baseline | Candidate | Delta | 95% CI | p-value | p (Holm) | MDE (80%) | Status |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: |
| `exact_match` | 0.167 | 0.000 | -0.167 | [-0.300, -0.033] | 0.0638 | 0.0638 | 0.201 | INCONCLUSIVE |
| `token_f1` | 0.720 | 0.242 | -0.478 | [-0.595, -0.364] | <0.001 | <0.001 | 0.173 | **FAIL** |

_p-values are Holm-adjusted across 2 evaluator test(s) to control the family-wise false-positive rate._
_Permutation p-values below 0.001 are shown as `<0.001`; the Monte Carlo resolution floor is 1/(n_resamples + 1) per raw test (e.g., 0.0001 at 10,000 resamples). Increase n_resamples for finer resolution._
- `exact_match` is INCONCLUSIVE (underpowered): MDE at 80% power is 0.201, above the configured threshold 0.100. The gate cannot rule out a meaningful regression at this sample size.

## CI usage

```bash
trusteval export <baseline_run_id> --out baseline.json
trusteval export <candidate_run_id> --out candidate.json
trusteval gate --baseline-file baseline.json --candidate-file candidate.json \
  -e exact_match -e token_f1 --max-mde 0.10 --markdown-out gate.md
```

Exit codes: `0` PASS, `1` FAIL, `2` error, `3` INCONCLUSIVE.
