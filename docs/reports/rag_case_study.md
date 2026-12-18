# RAG Case Study: Retriever Depth and Generator Configs

- Dataset: `datasets/rag_fastapi_heldout_test_30.jsonl` (30 held-out FastAPI QA cases, stratified by question type)
- Corpus: `datasets/fastapi_corpus.jsonl` (8 FastAPI documentation chunks)
- Retriever: `tfidf_retriever` (TF-IDF cosine similarity)
- LLM generator: `gemini/gemini-3.1-flash-lite` (temperature 0.0, cached JSONL responses)
- Evaluators: `rag_retrieval` (hit/recall/MRR/nDCG against `relevant_doc_ids`), `exact_match`, `token_f1`

## Overall results

| Config | top_k | Generator | Hit@k | Recall@k | MRR | nDCG@k | ExactMatch | TokenF1 | n |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `extractive_top4` | 4 | extractive | 1.000 | 0.983 | 0.911 | 0.922 | 0.000 | 0.259 | 30 |
| `llm_top2` | 2 | llm | 0.967 | 0.933 | 0.900 | 0.896 | 0.167 | 0.703 | 30 |
| `llm_top4` | 4 | llm | 1.000 | 0.983 | 0.911 | 0.922 | 0.167 | 0.720 | 30 |

## By question type

| Config | Question type | n | Recall@k | nDCG@k | ExactMatch | TokenF1 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `extractive_top4` | adversarial_trap | 3 | 1.000 | 1.000 | 0.000 | 0.262 |
| `extractive_top4` | adversarial_unanswerable | 5 | 0.900 | 0.675 | 0.000 | 0.209 |
| `extractive_top4` | ambiguous | 2 | 1.000 | 0.641 | 0.000 | 0.138 |
| `extractive_top4` | factual | 10 | 1.000 | 1.000 | 0.000 | 0.262 |
| `extractive_top4` | multi_hop | 5 | 1.000 | 1.000 | 0.000 | 0.504 |
| `extractive_top4` | multiple_choice | 5 | 1.000 | 1.000 | 0.000 | 0.107 |
| `llm_top2` | adversarial_trap | 3 | 1.000 | 1.000 | 0.000 | 0.638 |
| `llm_top2` | adversarial_unanswerable | 5 | 0.700 | 0.575 | 0.000 | 0.507 |
| `llm_top2` | ambiguous | 2 | 0.750 | 0.509 | 0.000 | 0.204 |
| `llm_top2` | factual | 10 | 1.000 | 1.000 | 0.400 | 0.781 |
| `llm_top2` | multi_hop | 5 | 1.000 | 1.000 | 0.200 | 0.756 |
| `llm_top2` | multiple_choice | 5 | 1.000 | 1.000 | 0.000 | 0.927 |
| `llm_top4` | adversarial_trap | 3 | 1.000 | 1.000 | 0.000 | 0.702 |
| `llm_top4` | adversarial_unanswerable | 5 | 0.900 | 0.675 | 0.000 | 0.576 |
| `llm_top4` | ambiguous | 2 | 1.000 | 0.641 | 0.000 | 0.291 |
| `llm_top4` | factual | 10 | 1.000 | 1.000 | 0.400 | 0.761 |
| `llm_top4` | multi_hop | 5 | 1.000 | 1.000 | 0.200 | 0.756 |
| `llm_top4` | multiple_choice | 5 | 1.000 | 1.000 | 0.000 | 0.927 |

## Notes

- Retrieval recall is computed against the dataset's `relevant_doc_ids`; there is one relevant doc per case.
- `exact_match` is strict normalized string equality, so free-form LLM answers rarely match the short reference verbatim.
- **Token-F1 caveat:** Token-F1 penalizes long answers, so the extractive baseline is artificially low and the extractive -> LLM Token-F1 jump is **not** a finding about generation quality; it mostly reflects answer length/formatting. `exact_match` and `token_f1` are only comparable across generators with similar output style. The like-for-like `llm_top2` vs `llm_top4` comparison goes through the paired gate in `docs/reports/rag_depth_gate.md` (overall PASS; no evaluator shows a significant difference after Holm correction).
- **Per-type sample sizes are tiny:** the held-out split has 30 cases: factual n=10, multiple_choice n=5, multi_hop n=5, ambiguous n=2, adversarial_unanswerable n=5, adversarial_trap n=3 (n=2-10 per type). Per-type rows are descriptive only.
- **Corpus size:** the corpus has only 8 FastAPI documentation chunks. This is a narrow debug corpus demonstrating the pipeline, not a general RAG benchmark. The embedding retriever was skipped because the embedding endpoint took ~170 s per batch on this host.
- Per-case outputs, retrieved ids, and scores are in `docs/reports/rag_case_study.json` (schema: configs -> cases).
