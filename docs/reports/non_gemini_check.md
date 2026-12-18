# Exploratory Non-Gemini Judge Check (Nemotron via OpenRouter)

**Status: exploratory, 30 items, not the primary calibration.** The primary 300-item calibration uses Gemini judges. This check adds one non-Gemini model family (`nvidia/nemotron-3.5-lightning:free`, free OpenRouter endpoint) to test whether agreement patterns replicate outside Gemini on a small stratified sample.

- Model: `nvidia/nemotron-3.5-lightning:free` via `openrouter.ai/api/v1/chat/completions` (direct HTTP)
- Items: 30 stratified ({'pass': 20, 'fail': 10})
- Type mix: {'factual': 5, 'multiple_choice': 4, 'multi_hop': 4, 'ambiguous': 5, 'adversarial_unanswerable': 6, 'adversarial_trap': 6}
- Reference labels: **proxy labels llm-proxy-v1 (gemini/gemini-3.1-flash-lite-preview); NOT human labels**
- Valid judgments: 23 / 30; dropped: 7 (23.3%: 6 request error(s), 1 parse error(s))
- Cache hits: 30; fresh API calls attempted: 0 (succeeded: 0)

## Agreement with proxy labels (NOT human labels)

| Metric | Value |
| :--- | :--- |
| Valid items | 23 |
| Accuracy | 0.913 |
| Cohen's kappa (95% CI) | 0.777 [0.425, 1.000] |
| Proxy fail prevalence | 0.217 |
| Fail precision / recall | 0.714 / 1.000 |
| Judge fail rate | 0.304 |
| Confusion matrix | `[[16, 2], [0, 5]]` (labels `['pass', 'fail']`) |

## Caveats

- This is a **cross-family sanity check on 30 items**, not a substitute for the 300-item calibration; CIs are wide and the sample is deliberately balanced (10 proxy-fail, 20 proxy-pass) rather than prevalence-weighted.
- The reference labels are AI proxy labels from `gemini/gemini-3.1-flash-lite-preview` (`llm-proxy-v1`), not human labels; agreement with them measures whether two AI annotators agree, not human-judge reliability.
- The OpenRouter free endpoint is rate-limited; request/parse failures are counted as dropped items, not relabelled `fail`.
- The prompt is the same rubric v1 template used by the Gemini judge; the free model is not fine-tuned for JSON output, so parse failures can occur.

Per-item replies and errors are in `docs/reports/non_gemini_check.json` and `data/openrouter_cache.jsonl`.
