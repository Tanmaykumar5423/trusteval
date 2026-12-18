# RAG Retrieval-Depth Gate: `llm_top2` vs `llm_top4`

- Source per-case scores: `docs/reports/rag_case_study.json` (no new LLM calls)
- Baseline: `llm_top2`; candidate: `llm_top4` (positive delta = more retrieved context is better)
- Held-out cases: 30; gate `max_mde=0.1`, Holm correction, 10000 permutation resamples

## TrustEval Regression Gate: **PASS**

| Evaluator | Baseline | Candidate | Delta | 95% CI | p-value | p (Holm) | MDE (80%) | Status |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: |
| `exact_match` | 0.167 | 0.167 | +0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | 0.000 | PASS |
| `token_f1` | 0.703 | 0.720 | +0.017 | [-0.005, +0.042] | 0.1874 | 0.5621 | 0.035 | PASS |
| `ndcg_at_k` | 0.896 | 0.922 | +0.025 | [+0.000, +0.068] | 0.5075 | 1.0000 | 0.054 | PASS |

_p-values are Holm-adjusted across 3 evaluator test(s) to control the family-wise false-positive rate._

## Reading

- The `token_f1` difference between top-2 and top-4 retrieval is small and the gate is intentionally strict (`max_mde=0.10`). A non-significant or underpowered result is expected: this is a real gate invocation on a real paired comparison, not a claim that deeper retrieval helps.
- Do **not** compare the extractive baseline's low TokenF1 to the LLM generators as evidence that generation helps: TokenF1 penalizes long extracted spans, so the extractive-vs-LLM gap mixes format with quality. Compare like with like (`llm_top2` vs `llm_top4`) and read nDCG/recall separately for retrieval.
