# Agent Case Study: Real Tool-Calling Policies on `agent_tasks_30`

- Dataset: `datasets\agent_tasks_30.jsonl` (30 tasks: calendar, search-and-file, multi-tool)
- Environment: deterministic `MockToolEnv` (calendar, mock docs, files) exposed via a JSON tool protocol; policy = `ToolCallingLLMPolicy` with a real LiteLLM/Gemini model
- Max turns per task: 6; temperature 0.0; shared JSONL response cache
- Evaluators: `agent_task_success` (end-state assertions), `agent_tool_accuracy` (expected tool calls + required args), `agent_efficiency` (min(1, optimal/actual steps))

## Overall results

| Model | n | Task success (value) | Task success (pass rate) | Tool accuracy | Efficiency | Mean tool steps |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemini/gemini-3.1-flash-lite` | 30 | 1.000 | 100.0% | 1.000 | 1.000 | 2.000 |
| `gemini/gemini-3.1-flash-lite-preview` | 30 | 1.000 | 100.0% | 1.000 | 1.000 | 2.000 |

## By task category

| Model | Category | n | Task success | Tool accuracy | Efficiency | Mean steps |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `gemini/gemini-3.1-flash-lite` | calendar | 10 | 1.000 | 1.000 | 1.000 | 1.000 |
| `gemini/gemini-3.1-flash-lite` | multi_tool | 10 | 1.000 | 1.000 | 1.000 | 3.000 |
| `gemini/gemini-3.1-flash-lite` | search_and_file | 10 | 1.000 | 1.000 | 1.000 | 2.000 |
| `gemini/gemini-3.1-flash-lite-preview` | calendar | 10 | 1.000 | 1.000 | 1.000 | 1.000 |
| `gemini/gemini-3.1-flash-lite-preview` | multi_tool | 10 | 1.000 | 1.000 | 1.000 | 3.000 |
| `gemini/gemini-3.1-flash-lite-preview` | search_and_file | 10 | 1.000 | 1.000 | 1.000 | 2.000 |

## Notes

- The model is a real LLM calling tools turn-by-turn; the tool sandbox is deterministic and local, so the end-state assertions and tool-call matching are reproducible.
- Per-case scores, failure rationales, and step counts are in `docs\reports\agent_case_study.json`.
