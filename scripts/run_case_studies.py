"""Real TrustEval case studies: RAG configs, tool-calling agent models, and the regression gate.

All LLM calls go through LiteLLM with a shared thread-safe JSONL cache so reruns are free.
Reports are written to `docs/reports/`:
- rag_case_study.{md,json}
- agent_case_study.{md,json}
- gate_demo.{md,json}
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _llm_utils import JsonlCache, litellm_chat, load_env_file, model_slug

from trusteval import (
    AgentApp,
    AgentTaskSuccessEvaluator,
    CallableAdapter,
    Case,
    ExactMatchEvaluator,
    RetrievalEvaluator,
    RunConfig,
    SQLiteStore,
    TfidfRetriever,
    TokenF1Evaluator,
    ToolCallAccuracyEvaluator,
    ToolCallingLLMPolicy,
    TrajectoryEfficiencyEvaluator,
    load_corpus_jsonl,
    load_dataset,
    run_evaluation,
)
from trusteval.adapters import TargetResponse
from trusteval.apps import DocumentChunk, ReferenceRAGApp
from trusteval.evaluators.rag import hit_at_k, mrr, ndcg_at_k, recall_at_k
from trusteval.gate import GateStatus, evaluate_gate_maps, format_gate_markdown

DEFAULT_RAG_MODEL = "gemini/gemini-3.1-flash-lite"
DEFAULT_AGENT_MODELS = [
    "gemini/gemini-3.5-flash-lite",
    "gemini/gemini-3.1-flash-lite",
]

RAG_SYSTEM_PROMPT = (
    "You are a precise FastAPI documentation assistant. Answer the question using ONLY the "
    "provided context. Be concise: one short sentence. For multiple-choice questions, state "
    "the letter and its text. If the context does not answer the question, say the docs do not "
    "specify it. Do not repeat the context verbatim if it is long."
)

DEGRADED_RAG_PROMPT = (
    "You are a vague assistant. Answer the question in one sentence using the context, but do "
    "NOT mention specific status codes, numbers, function names, or exact values."
)


# --------------------------------------------------------------------------- helpers


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 6) if values else None


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _f3(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _warmup(model: str, cache: JsonlCache) -> None:
    """Make one tiny call so LiteLLM/HTTPS connection setup does not stall the fan-out."""
    key = f"warmup::{model}"
    if cache.get(key):
        return
    text = litellm_chat(
        model,
        [{"role": "user", "content": 'Reply with JSON {"ok": true}.'}],
        temperature=0.0,
        max_tokens=20,
        response_format={"type": "json_object"},
        timeout=60.0,
        max_attempts=2,
        log_prefix="warmup",
    )
    cache.set(key, text)
    print(f"  warmup ok ({model}): {text[:60]!r}", flush=True)


def _case_meta(dataset_path: Path) -> dict[str, dict[str, Any]]:
    loaded = load_dataset(dataset_path)
    return {c.id: dict(c.metadata) for c in loaded.cases}


def _run_scores(
    store: SQLiteStore, run_id: str
) -> dict[str, dict[str, tuple[float | None, str | None, str]]]:
    """Return {case_id: {evaluator: (value, label, rationale)}}."""
    out: dict[str, dict[str, tuple[float | None, str | None, str]]] = {}
    for row in store.get_run_scores(run_id):
        out.setdefault(str(row["case_id"]), {})[str(row["evaluator"])] = (
            float(row["value"]) if row["value"] is not None else None,
            str(row["label"]) if row["label"] is not None else None,
            str(row["rationale"] or ""),
        )
    return out


# --------------------------------------------------------------------------- RAG


def _make_rag_generator(
    model: str,
    cache: JsonlCache,
    *,
    system_prompt: str,
) -> Any:
    def _generate(query: str, chunks: list[DocumentChunk]) -> str:
        context = "\n\n---\n\n".join(c.text for c in chunks) or "(no context retrieved)"
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {query}\nAnswer:",
            },
        ]
        key = f"rag::{model}::{_sha(system_prompt)}::{_sha(context)}::{_sha(query)}"
        cached = cache.get(key)
        if isinstance(cached, str):
            return cached
        text = litellm_chat(
            model,
            messages,
            temperature=0.0,
            max_tokens=160,
            timeout=60.0,
            max_attempts=10,
            log_prefix=f"rag {model_slug(model)}",
        ).strip()
        cache.set(key, text)
        return text

    return _generate


def _rag_sync_fn(app: ReferenceRAGApp) -> Any:
    def _fn(case: Case) -> TargetResponse:
        return asyncio.run(app.generate(case))

    return _fn


def _run_rag_config(
    *,
    name: str,
    store: SQLiteStore,
    dataset_path: Path,
    retriever: TfidfRetriever,
    cache: JsonlCache,
    model: str,
    top_k: int,
    generator: str,
    concurrency: int,
) -> dict[str, Any]:
    if generator == "extractive":
        app = ReferenceRAGApp(retriever, top_k=top_k)
        model_id = f"rag-extractive-top{top_k}"
    else:
        app = ReferenceRAGApp(
            retriever,
            generator=_make_rag_generator(model, cache, system_prompt=RAG_SYSTEM_PROMPT),
            top_k=top_k,
        )
        model_id = f"rag-{model_slug(model)}-top{top_k}"

    loaded = load_dataset(dataset_path)
    cfg = RunConfig(
        dataset_path=str(dataset_path),
        target="reference_rag",
        model=model_id,
        evaluators=["rag_retrieval", "exact_match", "token_f1"],
        concurrency=concurrency,
    )
    print(f"[rag] running config {name} ({model_id}, top_k={top_k})...", flush=True)
    run = asyncio.run(
        run_evaluation(
            dataset=loaded,
            target=CallableAdapter(_rag_sync_fn(app), config_hash=model_id),
            evaluators=[
                RetrievalEvaluator(k=top_k, metric="ndcg"),
                ExactMatchEvaluator(),
                TokenF1Evaluator(),
            ],
            config=cfg,
            store=store,
        )
    )
    scores = _run_scores(store, run.id)

    # Retrieval metrics are computed from the deterministic retriever for exact raw values.
    per_case: list[dict[str, Any]] = []
    for case in loaded.cases:
        meta = case.metadata
        relevant = {str(x) for x in (meta.get("relevant_doc_ids") or [])}
        hits = retriever.retrieve(case.input, top_k=top_k)
        retrieved_ids = [c.id for c, _score in hits]
        s = scores.get(case.id, {})
        exact = s.get("exact_match", (None, None, ""))[0]
        f1 = s.get("token_f1", (None, None, ""))[0]
        per_case.append(
            {
                "case_id": case.id,
                "question_type": str(meta.get("question_type", "unknown")),
                "relevant_doc_ids": sorted(relevant),
                "retrieved_ids": retrieved_ids,
                "hit_at_k": hit_at_k(retrieved_ids, relevant, top_k),
                "recall_at_k": recall_at_k(retrieved_ids, relevant, top_k),
                "mrr": mrr(retrieved_ids, relevant),
                "ndcg_at_k": ndcg_at_k(retrieved_ids, relevant, top_k),
                "exact_match": exact,
                "token_f1": f1,
            }
        )

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n": len(rows),
            "hit_at_k": _mean([r["hit_at_k"] for r in rows]),
            "recall_at_k": _mean([r["recall_at_k"] for r in rows]),
            "mrr": _mean([r["mrr"] for r in rows]),
            "ndcg_at_k": _mean([r["ndcg_at_k"] for r in rows]),
            "exact_match": _mean(
                [float(r["exact_match"]) for r in rows if r["exact_match"] is not None]
            ),
            "token_f1": _mean([float(r["token_f1"]) for r in rows if r["token_f1"] is not None]),
        }

    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in per_case:
        by_type[row["question_type"]].append(row)

    result = {
        "name": name,
        "model_id": model_id,
        "top_k": top_k,
        "generator": generator,
        "model": None if generator == "extractive" else model,
        "run_id": run.id,
        "overall": _agg(per_case),
        "by_question_type": {k: _agg(v) for k, v in sorted(by_type.items())},
        "cases": per_case,
    }
    print(
        f"[rag] {name}: ndcg={result['overall']['ndcg_at_k']} "
        f"recall={result['overall']['recall_at_k']} f1={result['overall']['token_f1']}",
        flush=True,
    )
    return result


def run_rag_case_study(
    *,
    store: SQLiteStore,
    cache: JsonlCache,
    corpus_path: Path,
    dataset_path: Path,
    model: str,
    concurrency: int,
    out_md: Path,
    out_json: Path,
) -> dict[str, Any]:
    corpus = load_corpus_jsonl(corpus_path)
    retriever = TfidfRetriever(corpus)
    _warmup(model, cache)
    configs = [
        ("extractive_top4", 4, "extractive"),
        ("llm_top2", 2, "llm"),
        ("llm_top4", 4, "llm"),
    ]
    results = [
        _run_rag_config(
            name=name,
            store=store,
            dataset_path=dataset_path,
            retriever=retriever,
            cache=cache,
            model=model,
            top_k=top_k,
            generator=gen,
            concurrency=concurrency,
        )
        for name, top_k, gen in configs
    ]

    payload: dict[str, Any] = {
        "dataset": dataset_path.as_posix(),
        "corpus": corpus_path.as_posix(),
        "corpus_docs": len(corpus),
        "model": model,
        "configs": results,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# RAG Case Study: Retriever Depth and Generator Configs",
        "",
        f"- Dataset: `{dataset_path.as_posix()}` (30 held-out FastAPI QA cases, stratified by "
        "question type)",
        f"- Corpus: `{corpus_path.as_posix()}` ({len(corpus)} FastAPI documentation chunks)",
        "- Retriever: `tfidf_retriever` (TF-IDF cosine similarity)",
        f"- LLM generator: `{model}` (temperature 0.0, cached JSONL responses)",
        "- Evaluators: `rag_retrieval` (hit/recall/MRR/nDCG against `relevant_doc_ids`), "
        "`exact_match`, `token_f1`",
        "",
        "## Overall results",
        "",
        "| Config | top_k | Generator | Hit@k | Recall@k | MRR | nDCG@k | "
        "ExactMatch | TokenF1 | n |",
        "| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        o = r["overall"]
        lines.append(
            f"| `{r['name']}` | {r['top_k']} | {r['generator']} | "
            f"{_f3(o['hit_at_k'])} | {_f3(o['recall_at_k'])} | {_f3(o['mrr'])} | "
            f"{_f3(o['ndcg_at_k'])} | {_f3(o['exact_match'])} | {_f3(o['token_f1'])} | {o['n']} |"
        )

    lines += [
        "",
        "## By question type",
        "",
        "| Config | Question type | n | Recall@k | nDCG@k | ExactMatch | TokenF1 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        for qt, o in r["by_question_type"].items():
            lines.append(
                f"| `{r['name']}` | {qt} | {o['n']} | {_f3(o['recall_at_k'])} | "
                f"{_f3(o['ndcg_at_k'])} | {_f3(o['exact_match'])} | {_f3(o['token_f1'])} |"
            )

    lines += [
        "",
        "## Notes",
        "",
        "- Retrieval recall is computed against the dataset's `relevant_doc_ids`; there is one "
        "relevant doc per case.",
        "- `exact_match` is strict normalized string equality, so free-form LLM answers rarely "
        "match the short reference verbatim.",
        "- **Token-F1 caveat:** Token-F1 penalizes long answers, so the extractive baseline is "
        "artificially low and the extractive -> LLM Token-F1 jump is **not** a finding about "
        "generation quality; it mostly reflects answer length/formatting. `exact_match` and "
        "`token_f1` are only comparable across generators with similar output style. The "
        "like-for-like `llm_top2` vs `llm_top4` comparison goes through the paired gate in "
        "`docs/reports/rag_depth_gate.md` (overall PASS; no evaluator shows a significant "
        "difference after Holm correction).",
        "- **Per-type sample sizes are tiny:** the held-out split has 30 cases: factual n=10, "
        "multiple_choice n=5, multi_hop n=5, ambiguous n=2, adversarial_unanswerable n=5, "
        "adversarial_trap n=3 (n=2-10 per type). Per-type rows are descriptive only.",
        "- **Corpus size:** the corpus has only 8 FastAPI documentation chunks. This is a narrow "
        "debug corpus demonstrating the pipeline, not a general RAG benchmark. The embedding "
        "retriever was skipped because the embedding endpoint took ~170 s per batch on this host.",
        "- Per-case outputs, retrieved ids, and scores are in "
        f"`{out_json.as_posix()}` (schema: configs -> cases).",
        "",
    ]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"[rag] wrote {out_md} and {out_json}", flush=True)
    return payload


# --------------------------------------------------------------------------- Agent


def _make_agent_complete(model: str, cache: JsonlCache) -> Any:
    def _complete(messages: list[dict[str, str]]) -> str:
        payload = json.dumps(messages, ensure_ascii=False, sort_keys=True)
        key = f"agent::{model}::{_sha(payload)}"
        cached = cache.get(key)
        if isinstance(cached, str):
            return cached
        text = litellm_chat(
            model,
            messages,
            temperature=0.0,
            max_tokens=300,
            response_format={"type": "json_object"},
            timeout=60.0,
            max_attempts=10,
            log_prefix=f"agent {model_slug(model)}",
        )
        cache.set(key, text)
        return text

    return _complete


def _agent_sync_fn(app: AgentApp) -> Any:
    def _fn(case: Case) -> TargetResponse:
        return asyncio.run(app.generate(case))

    return _fn


_AGENT_CATEGORY = {
    "calendar": "calendar",
    "search_and_file": "search_and_file",
    "multi_tool": "multi_tool",
    "ambiguous": "ambiguous",
    "error_recovery": "error_recovery",
    "dependency": "dependency",
    "distractor": "distractor",
    "conflict": "conflict",
    "cleanup": "cleanup",
}


def run_agent_case_study(
    *,
    store: SQLiteStore,
    cache: JsonlCache,
    dataset_path: Path,
    models: list[str],
    concurrency: int,
    max_steps: int,
    out_md: Path,
    out_json: Path,
    suite: str | None = None,
) -> dict[str, Any]:
    loaded = load_dataset(dataset_path)
    categories = {
        c.id: next((t for t in c.tags if t in _AGENT_CATEGORY), "other") for c in loaded.cases
    }
    suite_name = suite or dataset_path.stem
    is_smoke = suite_name == "agent_tasks_30"
    results: list[dict[str, Any]] = []
    for model in models:
        _warmup(model, cache)
        policy = ToolCallingLLMPolicy(_make_agent_complete(model, cache), max_steps=max_steps)
        app = AgentApp(policy)
        model_id = f"agent-{model_slug(model)}"
        cfg = RunConfig(
            dataset_path=str(dataset_path),
            target="tool_calling_agent",
            model=model_id,
            evaluators=["agent_task_success", "agent_tool_accuracy", "agent_efficiency"],
            concurrency=concurrency,
        )
        print(f"[agent] running model {model} on {len(loaded.cases)} tasks...", flush=True)
        run = asyncio.run(
            run_evaluation(
                dataset=loaded,
                target=CallableAdapter(_agent_sync_fn(app), config_hash=model_id),
                evaluators=[
                    AgentTaskSuccessEvaluator(),
                    ToolCallAccuracyEvaluator(),
                    TrajectoryEfficiencyEvaluator(),
                ],
                config=cfg,
                store=store,
            )
        )
        scores = _run_scores(store, run.id)

        per_case: list[dict[str, Any]] = []
        for case in loaded.cases:
            s = scores.get(case.id, {})
            success_val, success_lbl, success_why = s.get("agent_task_success", (None, None, ""))
            tool_val, tool_lbl, _ = s.get("agent_tool_accuracy", (None, None, ""))
            eff_val, eff_lbl, eff_why = s.get("agent_efficiency", (None, None, ""))
            steps = 0
            if "actual_steps=" in eff_why:
                try:
                    steps = int(eff_why.split("actual_steps=", 1)[1].split(",", 1)[0])
                except (IndexError, ValueError):
                    steps = 0
            per_case.append(
                {
                    "case_id": case.id,
                    "category": categories[case.id],
                    "task_success": success_val,
                    "task_success_label": success_lbl,
                    "task_success_rationale": success_why,
                    "tool_accuracy": tool_val,
                    "tool_accuracy_label": tool_lbl,
                    "efficiency": eff_val,
                    "efficiency_label": eff_lbl,
                    "actual_tool_steps": steps,
                    "optimal_steps": case.metadata.get("optimal_steps"),
                }
            )

        def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
            return {
                "n": len(rows),
                "task_success_rate": _mean(
                    [float(r["task_success"]) for r in rows if r["task_success"] is not None]
                ),
                "task_success_pass_rate": _mean(
                    [1.0 if r["task_success_label"] == "pass" else 0.0 for r in rows]
                ),
                "tool_accuracy": _mean(
                    [float(r["tool_accuracy"]) for r in rows if r["tool_accuracy"] is not None]
                ),
                "efficiency": _mean(
                    [float(r["efficiency"]) for r in rows if r["efficiency"] is not None]
                ),
                "mean_tool_steps": _mean([float(r["actual_tool_steps"]) for r in rows]),
            }

        by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in per_case:
            by_cat[row["category"]].append(row)
        results.append(
            {
                "model": model,
                "run_id": run.id,
                "overall": _agg(per_case),
                "by_category": {k: _agg(v) for k, v in sorted(by_cat.items())},
                "cases": per_case,
            }
        )
        print(f"[agent] {model}: {results[-1]['overall']}", flush=True)

    mv_path = out_json.parent / "model_versions.json"
    model_versions: dict[str, str] = {}
    if mv_path.exists():
        mv = json.loads(mv_path.read_text(encoding="utf-8"))
        resolved = mv.get("models", {}) if isinstance(mv, dict) else {}
        model_versions = {m: resolved[m] for m in models if m in resolved}
    payload = {
        "dataset": dataset_path.as_posix(),
        "suite": suite_name,
        "suite_kind": "smoke_ceiling" if is_smoke else "hard",
        "max_steps": max_steps,
        "model_versions": model_versions,
        "models": results,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if is_smoke:
        title = f"# Agent Case Study (Smoke Test): `{suite_name}`"
        desc = (
            "30 tasks: calendar, search-and-file, multi-tool. **Ceiling-effect smoke "
            "test**: both models solved every task in an earlier run, so this suite "
            "demonstrates the tool-calling loop and evaluators rather than measuring "
            "agent reliability. Use `agent_tasks_hard` (43 tasks) for non-ceiling evidence."
        )
    else:
        title = f"# Agent Case Study (Hard Suite): `{suite_name}`"
        desc = (
            f"{len(loaded.cases)} tasks targeting failure modes: ambiguous requests that "
            "should prompt clarification without tool calls, distractor tools, injected "
            "transient tool errors requiring retry, multi-step dependencies, and "
            "conflicting constraints (`forbidden_tools`)."
        )

    lines = [
        title,
        "",
        f"- Dataset: `{dataset_path.as_posix()}` — {desc}",
        "- Environment: deterministic `MockToolEnv` (calendar, mock docs, files, injected "
        "`tool_errors`) exposed via a JSON tool protocol; policy = `ToolCallingLLMPolicy` "
        "with a real LiteLLM/Gemini model",
        f"- Max turns per task: {max_steps}; temperature 0.0; shared JSONL response cache",
        "- Models: explicit pinned IDs (no `-latest` alias)"
        + (
            " — resolved versions: "
            + ", ".join(f"`{m}` = `{v}`" for m, v in model_versions.items())
            if model_versions
            else ""
        ),
        "- Evaluators: `agent_task_success` (end-state assertions), `agent_tool_accuracy` "
        "(expected tool calls + required args), `agent_efficiency` (min(1, optimal/actual steps))",
        "",
        "## Overall results",
        "",
        "| Model | n | Task success (value) | Task success (pass rate) | "
        "Tool accuracy | Efficiency | Mean tool steps |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        o = r["overall"]
        lines.append(
            f"| `{r['model']}` | {o['n']} | {_f3(o['task_success_rate'])} | "
            f"{_pct(o['task_success_pass_rate'])} | {_f3(o['tool_accuracy'])} | "
            f"{_f3(o['efficiency'])} | {_f3(o['mean_tool_steps'])} |"
        )
    lines += [
        "",
        "## By task category",
        "",
        "| Model | Category | n | Task success | Tool accuracy | Efficiency | Mean steps |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        for cat, o in r["by_category"].items():
            lines.append(
                f"| `{r['model']}` | {cat} | {o['n']} | {_f3(o['task_success_rate'])} | "
                f"{_f3(o['tool_accuracy'])} | {_f3(o['efficiency'])} | "
                f"{_f3(o['mean_tool_steps'])} |"
            )
    lines += [
        "",
        "## Notes",
        "",
        "- The model is a real LLM calling tools turn-by-turn; the tool sandbox is deterministic "
        "and local, so the end-state assertions and tool-call matching are reproducible.",
        "- Ambiguous tasks expect clarification with zero tool calls (efficiency is SKIPPED "
        "for those tasks when `optimal_steps=0`).",
        "- Injected 503 tool errors are recorded as tool steps with error output; the tool "
        "accuracy evaluator ignores errored steps and task success requires eventual recovery.",
        f"- Per-case scores, failure rationales, and step counts are in `{out_json.as_posix()}`.",
        "",
    ]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"[agent] wrote {out_md} and {out_json}", flush=True)
    return payload


# --------------------------------------------------------------------------- Gate


def _run_prompt_variant(
    *,
    store: SQLiteStore,
    dataset_path: Path,
    retriever: TfidfRetriever,
    cache: JsonlCache,
    model: str,
    system_prompt: str,
    model_id: str,
    concurrency: int,
) -> str:
    app = ReferenceRAGApp(
        retriever,
        generator=_make_rag_generator(model, cache, system_prompt=system_prompt),
        top_k=4,
    )
    loaded = load_dataset(dataset_path)
    cfg = RunConfig(
        dataset_path=str(dataset_path),
        target="reference_rag",
        model=model_id,
        evaluators=["exact_match", "token_f1"],
        concurrency=concurrency,
    )
    run = asyncio.run(
        run_evaluation(
            dataset=loaded,
            target=CallableAdapter(_rag_sync_fn(app), config_hash=model_id),
            evaluators=[ExactMatchEvaluator(), TokenF1Evaluator()],
            config=cfg,
            store=store,
        )
    )
    return run.id


def run_gate_demo(
    *,
    store: SQLiteStore,
    cache: JsonlCache,
    corpus_path: Path,
    dataset_path: Path,
    model: str,
    concurrency: int,
    out_md: Path,
    out_json: Path,
) -> dict[str, Any]:
    corpus = load_corpus_jsonl(corpus_path)
    retriever = TfidfRetriever(corpus)
    _warmup(model, cache)

    base_id = _run_prompt_variant(
        store=store,
        dataset_path=dataset_path,
        retriever=retriever,
        cache=cache,
        model=model,
        system_prompt=RAG_SYSTEM_PROMPT,
        model_id="gate-baseline",
        concurrency=concurrency,
    )
    aa_id = _run_prompt_variant(
        store=store,
        dataset_path=dataset_path,
        retriever=retriever,
        cache=cache,
        model=model,
        system_prompt=RAG_SYSTEM_PROMPT,
        model_id="gate-baseline-aa",
        concurrency=concurrency,
    )
    degraded_id = _run_prompt_variant(
        store=store,
        dataset_path=dataset_path,
        retriever=retriever,
        cache=cache,
        model=model,
        system_prompt=DEGRADED_RAG_PROMPT,
        model_id="gate-degraded",
        concurrency=concurrency,
    )

    base_map = store.get_score_map(base_id)
    aa_map = store.get_score_map(aa_id)
    degraded_map = store.get_score_map(degraded_id)

    evals = ["exact_match", "token_f1"]
    gate_resamples = 10000
    aa = evaluate_gate_maps(
        base_map,
        aa_map,
        evaluators=evals,
        max_mde=0.10,
        correction="holm",
        n_resamples=gate_resamples,
        seed=42,
    )
    degraded = evaluate_gate_maps(
        base_map,
        degraded_map,
        evaluators=evals,
        max_mde=0.10,
        correction="holm",
        n_resamples=gate_resamples,
        seed=42,
    )

    def _summary(decisions: list[Any]) -> list[dict[str, Any]]:
        return [
            {
                "evaluator": d.evaluator,
                "status": str(d.status),
                "reason": d.reason,
                "baseline_mean": d.comparison.mean_baseline,
                "candidate_mean": d.comparison.mean_candidate,
                "delta": d.comparison.delta,
                "ci_low": d.comparison.ci_low,
                "ci_high": d.comparison.ci_high,
                "p_value": d.comparison.p_value,
                "p_value_adjusted": d.p_value_adjusted,
                "mde_80": d.comparison.mde_80,
            }
            for d in decisions
        ]

    payload = {
        "dataset": dataset_path.as_posix(),
        "model": model,
        "baseline_run_id": base_id,
        "aa_run_id": aa_id,
        "degraded_run_id": degraded_id,
        "gate": {
            "n_resamples": gate_resamples,
            "correction": "holm",
            "max_mde": 0.10,
            "p_value_resolution": 1.0 / (gate_resamples + 1),
            "monte_carlo_note": (
                "p-values are paired-permutation Monte Carlo estimates; the smallest "
                "attainable raw p-value is 1/(n_resamples+1) = "
                f"{1.0 / (gate_resamples + 1):.4f}, and Holm multiplies by the number of "
                "evaluators. Values below 0.001 are displayed as p < 0.001."
            ),
        },
        "aa": {"decisions": _summary(aa), "overall_status": _overall(aa)},
        "degraded": {"decisions": _summary(degraded), "overall_status": _overall(degraded)},
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# Regression Gate Demo",
        "",
        f"- Dataset: `{dataset_path.as_posix()}` (30 held-out FastAPI QA cases)",
        f"- Target: `ReferenceRAGApp` (TF-IDF retriever, top_k=4, `{model}` generator)",
        "- Baseline prompt: precise, answer only from context.",
        "- Degraded prompt: vague answers that avoid naming specific codes, numbers, or values.",
        "- Gate: paired permutation test on per-case scores, 95% bootstrap CI on delta, "
        "Holm correction across evaluators, `max_mde=0.10` (INCONCLUSIVE when underpowered).",
        f"- Permutation resamples: {gate_resamples} per comparison (Monte Carlo p-value "
        f"resolution {1.0 / (gate_resamples + 1):.4f} raw, before Holm correction). p-values "
        "below 0.001 are shown as `p < 0.001`.",
        "",
        "## A/A control (identical baseline re-run)",
        "",
        f"Runs: baseline `{base_id}`, A/A `{aa_id}` — expected **PASS**. Both runs use cached "
        "temperature-0 responses, so this is a pipeline/determinism control, not a live "
        "false-positive estimate. A 100-trial null simulation at temperature>0-equivalent "
        "variance is in `docs/reports/aa_simulation.md` "
        "(0/100 FAIL, Wilson 95% CI [0.000, 0.037]).",
        "",
        format_gate_markdown(aa).rstrip(),
        "",
        "## Degraded prompt vs baseline",
        "",
        f"Runs: baseline `{base_id}`, degraded `{degraded_id}` — expected **FAIL**.",
        "",
        format_gate_markdown(degraded).rstrip(),
        "",
        "## CI usage",
        "",
        "```bash",
        "trusteval export <baseline_run_id> --out baseline.json",
        "trusteval export <candidate_run_id> --out candidate.json",
        "trusteval gate --baseline-file baseline.json --candidate-file candidate.json \\",
        "  -e exact_match -e token_f1 --max-mde 0.10 --markdown-out gate.md",
        "```",
        "",
        "Exit codes: `0` PASS, `1` FAIL, `2` error, `3` INCONCLUSIVE.",
        "",
    ]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"[gate] A/A status={_overall(aa)}; degraded status={_overall(degraded)}", flush=True)
    print(f"[gate] wrote {out_md} and {out_json}", flush=True)
    return payload


def _overall(decisions: list[Any]) -> str:
    if any(d.status is GateStatus.FAIL for d in decisions):
        return "FAIL"
    if any(d.status is GateStatus.INCONCLUSIVE for d in decisions):
        return "INCONCLUSIVE"
    return "PASS"


# --------------------------------------------------------------------------- CLI


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["all", "rag", "agent", "gate"], default="all")
    parser.add_argument("--rag-model", default=DEFAULT_RAG_MODEL)
    parser.add_argument("--agent-models", nargs="+", default=DEFAULT_AGENT_MODELS)
    parser.add_argument("--corpus", default="datasets/fastapi_corpus.jsonl")
    parser.add_argument("--rag-dataset", default="datasets/rag_fastapi_heldout_test_30.jsonl")
    parser.add_argument("--agent-dataset", default="datasets/agent_tasks_30.jsonl")
    parser.add_argument(
        "--agent-out-prefix",
        default="agent_case_study",
        help="Report basename under --reports-dir (e.g. agent_hard_case_study)",
    )
    parser.add_argument("--cache", default="data/case_studies_cache.jsonl")
    parser.add_argument("--db", default="data/case_studies.db")
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--max-agent-steps", type=int, default=6)
    parser.add_argument("--reports-dir", default="docs/reports")
    args = parser.parse_args()

    load_env_file()
    cache = JsonlCache(args.cache)
    store = SQLiteStore(args.db)
    reports = Path(args.reports_dir)
    try:
        if args.only in ("all", "rag"):
            run_rag_case_study(
                store=store,
                cache=cache,
                corpus_path=Path(args.corpus),
                dataset_path=Path(args.rag_dataset),
                model=args.rag_model,
                concurrency=args.concurrency,
                out_md=reports / "rag_case_study.md",
                out_json=reports / "rag_case_study.json",
            )
        if args.only in ("all", "agent"):
            run_agent_case_study(
                store=store,
                cache=cache,
                dataset_path=Path(args.agent_dataset),
                models=args.agent_models,
                concurrency=args.concurrency,
                max_steps=args.max_agent_steps,
                out_md=reports / f"{args.agent_out_prefix}.md",
                out_json=reports / f"{args.agent_out_prefix}.json",
            )
        if args.only in ("all", "gate"):
            run_gate_demo(
                store=store,
                cache=cache,
                corpus_path=Path(args.corpus),
                dataset_path=Path(args.rag_dataset),
                model=args.rag_model,
                concurrency=args.concurrency,
                out_md=reports / "gate_demo.md",
                out_json=reports / "gate_demo.json",
            )
    finally:
        store.close()


if __name__ == "__main__":
    main()
