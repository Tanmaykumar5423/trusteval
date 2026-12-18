# CI Regression Gate

The gate compares a candidate run against a baseline on paired per-case scores. It reports a
paired bootstrap 95% CI on the delta, a paired permutation p-value, an 80%-power MDE (t-based),
and one of three statuses: **PASS**, **FAIL**, or **INCONCLUSIVE**. A non-significant result
is INCONCLUSIVE when the MDE exceeds `--max-mde`, meaning the test is too underpowered to rule
out a regression of that size. With multiple `-e` evaluators, p-values are Holm-adjusted across
the family.

Exit codes: `0` PASS, `1` FAIL, `2` error, `3` INCONCLUSIVE.

## End-to-end GitHub Actions workflow (exported files)

Commit a baseline snapshot produced once from a known-good run:

```bash
trusteval export <baseline_run_id> --out ci/baseline.json --db trusteval.db
```

Then evaluate every pull request and gate using files only (no database state needed):

```yaml
name: trusteval-gate
on: [pull_request]

jobs:
  gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v3
        with:
          python-version: "3.11"
      - run: uv sync --extra dev

      - name: Evaluate candidate
        env:
          GEMINI_API_KEY: ${{ secrets.GEMINI_API_KEY }}
        run: |
          set -euo pipefail
          LOG=$(mktemp)
          trusteval run \
            -d datasets/rag_fastapi_heldout_test_30.jsonl \
            -m gemini/gemini-3.5-flash-lite \
            -e exact_match -e token_f1 \
            --db ci.db --cache-db ci_cache.db | tee "$LOG"
          RUN_ID=$(sed -n 's/^Run \([^ ]*\) .*/\1/p' "$LOG" | head -n1)
          trusteval export "$RUN_ID" --out candidate.json --db ci.db

      - name: Gate candidate against baseline
        id: gate
        run: |
          set +e
          trusteval gate \
            --baseline-file ci/baseline.json \
            --candidate-file candidate.json \
            -e exact_match -e token_f1 \
            --alpha 0.05 --max-mde 0.10 --correction holm \
            --markdown-out gate.md
          CODE=$?
          set -e
          cat gate.md >> "$GITHUB_STEP_SUMMARY"
          echo "exit_code=$CODE" >> "$GITHUB_OUTPUT"
          if [ "$CODE" -eq 1 ]; then
            echo "::error::TrustEval regression gate FAILED"
            exit 1
          elif [ "$CODE" -eq 3 ]; then
            echo "::warning::TrustEval gate INCONCLUSIVE (underpowered for this sample size)"
          elif [ "$CODE" -ne 0 ]; then
            echo "::error::TrustEval gate error (exit $CODE)"
            exit "$CODE"
          fi

      - name: Comment gate table on PR
        if: always() && github.event_name == 'pull_request'
        uses: actions/github-script@v7
        with:
          script: |
            const fs = require('fs');
            if (!fs.existsSync('gate.md')) return;
            const body = fs.readFileSync('gate.md', 'utf8');
            await github.rest.issues.createComment({
              owner: context.repo.owner,
              repo: context.repo.repo,
              issue_number: context.issue.number,
              body
            });
```

The workflow treats FAIL (exit 1) and errors (exit 2) as blocking, and surfaces INCONCLUSIVE
(exit 3) as a warning so the team can enlarge the dataset or reduce variance instead of
silently passing an underpowered gate. Change the `elif [ "$CODE" -eq 3 ]` branch to
`exit 3` if you want underpowered results to block merges.

## Composite action (database runs)

The bundled `action.yml` wraps `trusteval gate` with run IDs stored in a SQLite database:

```yaml
- uses: ./
  with:
    baseline-run-id: ${{ vars.BASELINE_RUN_ID }}
    candidate-run-id: ${{ steps.eval.outputs.run_id }}
    evaluator: exact_match,token_f1
    max-mde: "0.10"
    correction: holm
    db-path: trusteval.db
```

It writes `trusteval_gate_comment.md`, posts it on the PR, and exits with the gate's exit code.

## Choosing thresholds

- `--alpha` (default 0.05) sets the per-family false-positive target.
- `--max-mde` (default 0.10) is the smallest regression the gate must be able to detect. If the
  80%-power MDE is larger, PASS is not evidence of no regression; increase the held-out case
  count or reduce score variance.
- `--max-regression` (default 0.0) allows small negative deltas when non-significant.
- `--correction holm` (default) controls family-wise error across evaluators in one gate call.
