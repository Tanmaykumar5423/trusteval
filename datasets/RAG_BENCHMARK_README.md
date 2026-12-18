# FastAPI RAG benchmark split

This benchmark uses only facts present in `fastapi_corpus.jsonl` (8 FastAPI documentation
chunks — a narrow debug corpus, not a broad FastAPI benchmark).

- `rag_fastapi_dev_30.jsonl`: 30 development questions. Use these for prompt/retrieval tuning.
- `rag_fastapi_heldout_test_30.jsonl`: 30 held-out questions. Keep these untouched until final
  model/prompt comparison.
- `rag_fastapi_augmented_64.jsonl`: 64 **synthetic** template-generated questions (5–8 per
  corpus document). Rows are marked `metadata.synthetic: true` and
  `metadata.question_type_inferred: true`; their `question_type` is inferred as `factual`, not
  human-coded. They are used to enlarge the calibration set and are never reported as
  held-out results.
- Each record contains `input`, `reference`, `metadata.relevant_doc_ids`,
  `metadata.split`, `metadata.question_type`, and `tags`.
- Types include `factual`, `multiple_choice`, `multi_hop`, `ambiguous`,
  `adversarial_unanswerable`, and `adversarial_trap`.
- The held-out file intentionally includes answerable and corpus-unanswerable questions. For
  unanswerable questions, the gold answer is an explicit statement that the corpus does not
  contain the requested fact.

## Suggested protocol

1. Tune retrieval/prompt only on the dev file.
2. Freeze model, prompt, retrieval settings, chunking, and top-k.
3. Run all candidates on the same held-out test file.
4. Report scores separately by `question_type`; do not rely on exact match alone for free-form
   answers. With 30 held-out cases, per-type counts are only 2–10 — report the counts and treat
   per-type differences as descriptive.
5. For RAG, log retrieved chunk IDs/text and score retrieval recall/precision against
   `relevant_doc_ids`.
6. Treat this as a small domain benchmark (8 corpus documents), not a broad FastAPI benchmark.
   Expand the source corpus to 30–50+ documents (or add a second domain) before claiming
   general coverage.
