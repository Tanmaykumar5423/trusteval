# Human Labeling Sample (100 items)

**Status: awaiting human labels.** No human labels are included in this repository; judge-vs-human agreement is reported as **pending** until a person labels the sample.

- Blind labeling sheet: `datasets/human_labeling_sample_100.jsonl` (100 rows, shuffled, seed 42)
- Scoring key (**do not show to annotators**): `datasets/human_labeling_sample_100_key.jsonl`
- Class mix (for scoring, hidden from the labeler): {'fail': 60, 'pass': 40}
- Sampling: all 60 proxy-labelled `fail` items + 40 proxy-labelled `pass` items from all-pass source cases (no source case appears in both halves), stratified by `question_type`, at most one item per source case.

| Question type | Fail | Pass | Total |
| :--- | ---: | ---: | ---: |
| adversarial_trap | 6 | 2 | 8 |
| adversarial_unanswerable | 21 | 2 | 23 |
| ambiguous | 2 | 2 | 4 |
| factual | 25 | 24 | 49 |
| multi_hop | 3 | 5 | 8 |
| multiple_choice | 3 | 5 | 8 |

## How to label

1. Read only `input`, `reference`, and `candidate_output`. Do not open the key file until labeling is complete.
2. Set `human_label` to `pass` or `fail` using the rubric: a `pass` output is correct, complete, and faithful to the reference/input; a `fail` output is wrong, evasive, or contradicts the reference.
3. Set `human_score` to 1-5 (1 = clearly wrong, 5 = fully correct).
4. Fill `labeler` (your name/ID) and `labeled_at` (ISO date). Add `human_notes` for edge cases.
5. Save the completed sheet as `datasets/human_labels_100_completed.jsonl` and run `python scripts/import_human_labels.py`.

You can also use the Streamlit labeling UI (`src/trusteval/ui/labeling_app.py`) with `datasets/human_labeling_sample_100.jsonl` as the dataset; the CSV/JSONL sheet is the simplest path for offline labeling.

## Scoring

`scripts/import_human_labels.py` validates all 100 labels, saves them to a local SQLite DB as annotator `human`, and reports each judge's agreement with human labels next to its agreement with proxy labels (Cohen's kappa with bootstrap CI, QWK, Spearman, fail precision/recall, and valid/dropped counts). Until the completed file exists, `docs/reports/human_vs_judge_100.md` records the status as pending.
