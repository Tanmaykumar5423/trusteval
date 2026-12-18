# CLI Reference

Install the package (`uv sync --extra dev` or `pip install -e .`) and run `trusteval --help`.

## `trusteval check`

Verifies the installation and prints `trusteval <version> is ready.`

## `trusteval run`

Run an evaluation over a JSONL dataset with retries, caching, a budget cap, and resume support.

```bash
trusteval run -d datasets/rag_fastapi_heldout_test_30.jsonl \
  -m gemini/gemini-3.5-flash-lite \
  -e exact_match -e token_f1 \
  --db trusteval.db --cache-db trusteval_cache.db --concurrency 8 --budget 5.0
```

Key options: `-d/--dataset` (required), `-m/--model` (LiteLLM model name or `mock`),
`-e/--evaluator` (repeatable; default `exact_match`, `token_f1`), `--db`, `--cache-db`,
`-c/--concurrency`, `--budget`, `--judge-prompt-version`, `--api-base`, `--dry-run`
(estimates tokens/cost without calling models), and `--resume <run_id>`. The command prints
the new run ID on the first output line.

## `trusteval export`

Export a run's per-case evaluator scores to a compact JSON snapshot for CI:

```bash
trusteval export <run_id> --out baseline.json --db trusteval.db
```

The snapshot is `trusteval.run.v1` JSON: `{run, dataset, cases}`, where each case maps
evaluator names to `{value, label, status}`.

## `trusteval gate`

Compare a candidate run against a baseline and decide whether to block. Two input modes:

```bash
# From run IDs in a local SQLite database
trusteval gate -b <baseline_run_id> -c <candidate_run_id> \
  -e exact_match -e token_f1 --db trusteval.db

# From exported run files (CI-friendly, no database needed)
trusteval gate --baseline-file baseline.json --candidate-file candidate.json \
  -e exact_match -e token_f1 --max-mde 0.10 --correction holm \
  --markdown-out gate.md
```

Options: `-e/--evaluator` (repeatable; multiple evaluators get Holm correction by default),
`--alpha` (default `0.05`), `--max-regression` (default `0.0`), `--max-mde` (default `0.10`,
threshold above which an underpowered non-significant result is `INCONCLUSIVE`),
`--correction holm|none`, and `--markdown-out`. The Markdown PR comment table is printed to
stdout.

Exit codes: `0` PASS, `1` FAIL, `2` error (bad arguments, missing run/case data), `3`
INCONCLUSIVE.
