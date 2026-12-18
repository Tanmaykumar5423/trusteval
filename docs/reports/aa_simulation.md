# A/A Null Simulation for the Regression Gate

- Source per-case scores: `docs/reports/rag_case_study.json` (`llm_top4`, 30 cases)
- Trials: 100; evaluators: exact_match, token_f1; gate `max_mde=0.1`
- Permutation resamples per gate test: 2000; Holm correction; elapsed 0.4s
- Method: each trial permutes observed baseline scores across cases within each evaluator, making candidate exchangeable with baseline under the null; any FAIL is a false positive.

## Results

| Over | Count | Rate |
| :--- | ---: | ---: |
| FAIL (false positive) | 0 | 0.0% |
| PASS | 0 | 0.0% |
| INCONCLUSIVE | 100 | 100.0% |

- False-positive rate: **0.0%** (Wilson 95% CI [0.000, 0.037]) 
- Per-evaluator FAIL counts: `{}`
- Target: false-positive rate <= 5% (G4). Within target.

## Limitations

- This is a **null simulation**, not 50-100 live temperature>0 A/A reruns. It uses the observed per-case score distribution from a single cached baseline run and permutes scores across cases, so it does not capture fresh stochastic generation.
- A live A/A campaign remains the stronger check; the simulation is cheap, reproducible, and tests the gate's false-positive calibration on realistic scores.
