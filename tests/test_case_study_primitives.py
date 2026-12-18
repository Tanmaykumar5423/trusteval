"""Case-study primitives: embedding retriever, recall metrics, and LLM tool-calling policy."""

from __future__ import annotations

import asyncio
import json

import pytest

from trusteval.apps import (
    AgentApp,
    DocumentChunk,
    EmbeddingRetriever,
    MockToolEnv,
    ReferenceRAGApp,
    TfidfRetriever,
    ToolCallingLLMPolicy,
)
from trusteval.evaluators.rag import RetrievalEvaluator, ndcg_at_k, recall_at_k
from trusteval.models import Case, Trace


def _toy_embed(texts: list[str]) -> list[list[float]]:
    vocab = ("status", "background", "exception")
    return [[1.0 if tok in text.lower() else 0.0 for tok in vocab] for text in texts]


def test_embedding_retriever_ranks_by_cosine_and_validates() -> None:
    chunks = [
        DocumentChunk(id="d1", text="Default status code is 200."),
        DocumentChunk(id="d2", text="BackgroundTasks runs after the response."),
        DocumentChunk(id="d3", text="Raise HTTPException for errors."),
    ]
    retriever = EmbeddingRetriever(chunks, _toy_embed)
    hits = retriever.retrieve("find the background job", top_k=2)
    assert hits[0][0].id == "d2"
    assert len(hits) == 2
    assert retriever.retrieve("status", top_k=0) == []
    empty = EmbeddingRetriever([], _toy_embed)
    assert empty.retrieve("status", top_k=3) == []

    with pytest.raises(ValueError):
        EmbeddingRetriever(chunks, lambda texts: [[1.0]])


def test_retrieval_evaluator_reports_recall_and_mrr() -> None:
    assert recall_at_k(["d1", "d3"], {"d1", "d2"}, 2) == pytest.approx(0.5)
    assert recall_at_k(["d1"], set(), 2) == 0.0
    case = Case(id="q1", input="Q", metadata={"relevant_doc_ids": ["d1", "d2"]})
    trace = Trace(metadata={"retrieved_ids": ["d1", "d3"]})
    score = RetrievalEvaluator(k=2).evaluate(case, "", trace)
    assert score.value == pytest.approx(ndcg_at_k(["d1", "d3"], {"d1", "d2"}, 2))
    assert score.raw_json is not None
    assert score.raw_json["recall_at_k"] == pytest.approx(0.5)
    assert score.raw_json["hit_at_k"] == 1.0
    assert score.raw_json["mrr"] == 1.0

    hit = RetrievalEvaluator(k=2, metric="hit").evaluate(case, "", trace)
    assert hit.value == 1.0
    recall = RetrievalEvaluator(k=2, metric="recall").evaluate(case, "", trace)
    assert recall.value == pytest.approx(0.5)
    skipped = RetrievalEvaluator(k=2).evaluate(Case(id="q2", input="Q"), "")
    assert skipped.value is None


def test_reference_rag_app_custom_generator_and_retriever_name() -> None:
    chunks = [DocumentChunk(id="d1", text="Default status code is 200.")]
    app = ReferenceRAGApp(
        TfidfRetriever(chunks),
        generator=lambda query, ctx: f"{len(ctx)} context chunk(s) for {query}",
        top_k=1,
    )
    resp = asyncio.run(app.generate(Case(id="c1", input="status code")))
    assert resp.output.startswith("1 context chunk(s)")
    assert resp.trace is not None
    assert resp.trace.metadata["retrieved_ids"] == ["d1"]
    assert resp.trace.metadata["retriever"] == "tfidf_retriever"


def test_tool_calling_policy_executes_tools_and_finishes() -> None:
    replies = iter(
        [
            json.dumps({"tool": "search_docs", "args": {"query": "status"}}),
            json.dumps(
                {
                    "tool": "file_write",
                    "args": {"path": "notes/status.md", "content": "200 OK"},
                }
            ),
            json.dumps({"final": "Saved the status note."}),
        ]
    )
    seen: list[list[dict[str, str]]] = []

    def complete(messages: list[dict[str, str]]) -> str:
        seen.append(list(messages))
        return next(replies)

    policy = ToolCallingLLMPolicy(complete, max_steps=5)
    case = Case(id="ag-1", input="Find the status code and save it to notes/status.md")
    resp = asyncio.run(AgentApp(policy).generate(case))
    assert resp.output == "Saved the status note."
    assert resp.trace is not None
    steps = [s for s in resp.trace.steps if s.kind == "tool_call"]
    assert [s.name for s in steps] == ["search_docs", "file_write"]
    assert resp.trace.metadata["end_state"]["files"]["notes/status.md"] == "200 OK"
    assert len(seen) == 3


def test_tool_calling_policy_recovers_from_invalid_json_and_caps_steps() -> None:
    replies = iter(["not json", json.dumps({"final": "Recovered."})])
    policy = ToolCallingLLMPolicy(lambda messages: next(replies), max_steps=3)
    resp = asyncio.run(AgentApp(policy).generate(Case(id="a", input="Do it")))
    assert resp.output == "Recovered."

    endless = ToolCallingLLMPolicy(
        lambda messages: json.dumps({"tool": "search_docs", "args": {"query": "x"}}),
        max_steps=2,
    )
    env = MockToolEnv()
    output = endless(Case(id="b", input="Loop"), env)
    assert output == "Reached maximum steps without a final answer."
    assert len(env.steps) == 2

    bad_replies = iter(
        [
            json.dumps({"tool": "not_a_tool", "args": {}}),
            json.dumps({"final": "Done."}),
        ]
    )
    bad_tool = ToolCallingLLMPolicy(lambda messages: next(bad_replies), max_steps=2)
    env2 = MockToolEnv()
    assert bad_tool(Case(id="c", input="Try"), env2) == "Done."
    assert env2.steps == []
