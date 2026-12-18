# Agent Case Study (Hard Suite): `agent_tasks_hard`

- Dataset: `datasets/agent_tasks_hard.jsonl` — 43 tasks targeting failure modes: ambiguous requests that should prompt clarification without tool calls, distractor tools, injected transient tool errors requiring retry, multi-step dependencies, and conflicting constraints (`forbidden_tools`).
- Environment: deterministic `MockToolEnv` (calendar, mock docs, files, injected `tool_errors`) exposed via a JSON tool protocol; policy = `ToolCallingLLMPolicy` with a real LiteLLM/Gemini model
- Max turns per task: 6; temperature 0.0; shared JSONL response cache
- Models: explicit pinned IDs (no `-latest` alias) — resolved versions: `gemini/gemini-3.5-flash-lite` = `3.5-flash-lite-07-2026`, `gemini/gemini-3.1-flash-lite` = `3.1-flash-lite-05-2026`
- Evaluators: `agent_task_success` (end-state assertions), `agent_tool_accuracy` (expected tool calls + required args), `agent_efficiency` (min(1, optimal/actual steps))

## Overall results

| Model | n | Task success (value) | Task success (pass rate) | Tool accuracy | Efficiency | Mean tool steps |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemini/gemini-3.5-flash-lite` | 43 | 0.814 | 81.4% | 0.767 | 0.972 | 1.651 |
| `gemini/gemini-3.1-flash-lite` | 43 | 0.860 | 86.0% | 0.849 | 0.972 | 1.419 |

## By task category

| Model | Category | n | Task success | Tool accuracy | Efficiency | Mean steps |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `gemini/gemini-3.5-flash-lite` | ambiguous | 7 | 1.000 | 1.000 | n/a | 0.000 |
| `gemini/gemini-3.5-flash-lite` | cleanup | 2 | 0.000 | 0.000 | 1.000 | 1.000 |
| `gemini/gemini-3.5-flash-lite` | conflict | 8 | 0.500 | 0.500 | 1.000 | 1.000 |
| `gemini/gemini-3.5-flash-lite` | dependency | 13 | 1.000 | 0.846 | 0.949 | 2.077 |
| `gemini/gemini-3.5-flash-lite` | distractor | 4 | 1.000 | 0.875 | 0.917 | 2.000 |
| `gemini/gemini-3.5-flash-lite` | error_recovery | 9 | 0.778 | 0.833 | 1.000 | 2.889 |
| `gemini/gemini-3.1-flash-lite` | ambiguous | 7 | 0.429 | 0.429 | n/a | 0.000 |
| `gemini/gemini-3.1-flash-lite` | cleanup | 2 | 1.000 | 1.000 | 1.000 | 1.000 |
| `gemini/gemini-3.1-flash-lite` | conflict | 8 | 0.875 | 1.000 | 0.958 | 1.250 |
| `gemini/gemini-3.1-flash-lite` | dependency | 13 | 0.923 | 0.846 | 0.974 | 2.000 |
| `gemini/gemini-3.1-flash-lite` | distractor | 4 | 1.000 | 0.875 | 0.917 | 2.000 |
| `gemini/gemini-3.1-flash-lite` | error_recovery | 9 | 1.000 | 1.000 | 1.000 | 1.667 |

## Notes

- The model is a real LLM calling tools turn-by-turn; the tool sandbox is deterministic and local, so the end-state assertions and tool-call matching are reproducible.
- Ambiguous tasks expect clarification with zero tool calls (efficiency is SKIPPED for those tasks when `optimal_steps=0`).
- Injected 503 tool errors are recorded as tool steps with error output; the tool accuracy evaluator ignores errored steps and task success requires eventual recovery.
- Per-case scores, failure rationales, and step counts are in `docs/reports/agent_hard_case_study.json`.
