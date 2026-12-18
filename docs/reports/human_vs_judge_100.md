# Judge vs Human Agreement (100-item stratified sample)

**Status: PENDING — 0/100 valid human labels supplied.**

No human labels have been fabricated or synthesized. Judge-vs-human agreement will be computed once a human annotator completes `datasets/human_labels_100_completed.jsonl` using the blind sheet `datasets/human_labeling_sample_100.jsonl`.

- Expected items: 100 (60 proxy-fail + 40 proxy-pass, stratified by `question_type`)
- Valid completed items found: 0
- Missing or invalid items: 100

## What will be reported once labels exist

For each judge, alongside the existing judge-vs-proxy result:
- Cohen's kappa with 95% bootstrap CI (judge vs human)
- Quadratic weighted kappa and Spearman rho on the 1-5 scores
- Fail-class prevalence, precision, and recall
- Valid items, dropped judge calls, and parse-failure rate

Run `python scripts/import_human_labels.py` after completing the sheet; labels are stored locally in SQLite (not committed) and the report is regenerated.
