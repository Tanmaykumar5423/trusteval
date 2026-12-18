# TrustEval — 1-Page Specification (v1.0)

**Tagline:** *Don't trust an LLM judge until you've measured it.*

## 1. Problem Statement
Teams iterate on prompts, models, and retrievers and either eyeball a handful of outputs or rely on uncalibrated LLM-as-a-judge scores. Without measuring human agreement or probing for position, verbosity, and self-preference biases, nobody knows whether a 3-point score change is real signal or noise—and regressions slip into production.

**Core question TrustEval answers:** *"Did my change make my LLM app better or worse, and how much should I trust the measurement?"*

## 2. Target Users
- **Solo dev / small team shipping a RAG or agent app:** Needs fast, cheap A/B comparison with confidence intervals before changing a prompt, model, or retriever.
- **ML engineer choosing a judge model:** Needs evidence of human agreement (Cohen's κ / QWK, Spearman) and bias profiles before trusting automated grading.
- **Team with a PR workflow:** Needs a CI regression gate that fails on statistically significant regressions, not stochastic noise.
- **Researcher / student:** Needs reproducible runs with versioned datasets, configs, and pinned judge prompts.

## 3. Measurable Goals (v1.0)
| ID | Goal | Target |
| :--- | :--- | :--- |
| **G1** | End-to-end eval from one config | 200 cases × 3 evaluators in < 5 minutes |
| **G2** | Evaluator coverage | ≥ 4 families: deterministic, LLM-judge, RAG, agent |
| **G3** | Judge reliability analysis (differentiator) | Agreement report on ≥ 300 labeled items (human, or an explicitly documented proxy annotator) + 3 bias probes |
| **G4** | Trustworthy regression gate | ≤ 5% false-positive rate on A/A runs; catches deliberately degraded prompts |
| **G5** | Real findings | 2 public case studies (RAG + agent) with write-ups |
| **G6** | Engineering quality | ≥ 80% core coverage, green CI, strict typing (`mypy`), `pip install` works |
| **G7** | Portfolio-ready | Live read-only demo, 2-min video, blog post, polished README |

## 4. v1.0 Scope & Non-Goals
- **Build now:** Typer CLI, async runner (caching, retries, resume, budget cap), SQLite + JSONL store, deterministic/judge/RAG/basic-agent evaluators, calibration & bias probes, bootstrap/permutation stats + CI gate + GitHub Action, FastAPI + Streamlit dashboard + labeling UI.
- **Postpone (v1.x):** Fine-tuning a small judge model, code-execution sandboxes, multi-modal eval, React frontend, Postgres/auth/SaaS.
- **Non-goals:** General model leaderboards, model training, or replacing existing frameworks.
- **Cut rule:** If schedule slips, cut agent-eval depth and dashboard polish—*never* cut judge calibration or the CI gate.
