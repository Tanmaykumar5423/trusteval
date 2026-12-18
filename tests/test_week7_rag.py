"""Week 7 tests: reference RAG app, retrieval metrics, faithfulness, and relevance."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from trusteval.apps import DocumentChunk, ReferenceRAGApp, TfidfRetriever
from trusteval.dataset import LoadedDataset
from trusteval.evaluators.judge import CassetteJudgeClient
from trusteval.evaluators.rag import (
    AnswerRelevanceEvaluator,
    FaithfulnessEvaluator,
    RetrievalEvaluator,
    hit_at_k,
    mrr,
    ndcg_at_k,
)
from trusteval.models import Case, RunConfig
from trusteval.runner import run_evaluation
from trusteval.store import SQLiteStore


def test_retrieval_metrics() -> None:
    retrieved = ["d3", "d1", "d2"]
    relevant = {"d1", "d2"}
    assert hit_at_k(retrieved, relevant, k=1) == 0.0
    assert hit_at_k(retrieved, relevant, k=2) == 1.0
    assert mrr(retrieved, relevant) == pytest.approx(0.5)
    assert 0.0 < ndcg_at_k(retrieved, relevant, k=3) < 1.0


def test_reference_rag_app_and_evaluators(tmp_path: Path) -> None:
    chunks = [
        DocumentChunk(id="d1", text="FastAPI default HTTP status code is 200 OK."),
        DocumentChunk(id="d2", text="BackgroundTasks comes directly from Starlette."),
        DocumentChunk(id="d3", text="Raise HTTPException instead of returning it."),
    ]
    app = ReferenceRAGApp(TfidfRetriever(chunks), top_k=2)
    ds = LoadedDataset(
        name="rag-mini",
        version="1.0.0",
        content_hash="abc123",
        cases=[
            Case(
                id="q1",
                input="What is FastAPI default status code?",
                reference="200 OK",
                metadata={"relevant_doc_ids": ["d1"]},
            ),
            Case(
                id="q2",
                input="Where does BackgroundTasks come from?",
                reference="Starlette",
                metadata={"relevant_doc_ids": ["d2"]},
            ),
        ],
    )
    store = SQLiteStore(tmp_path / "rag.db")
    try:
        faith_client = CassetteJudgeClient(
            [
                json.dumps({"supported_claims": 1, "total_claims": 1, "rationale": "Grounded."}),
                json.dumps({"supported_claims": 1, "total_claims": 1, "rationale": "Grounded."}),
            ]
        )
        rel_client = CassetteJudgeClient(
            [
                json.dumps({"score": 0.95, "rationale": "Directly answers."}),
                json.dumps({"score": 0.90, "rationale": "Directly answers."}),
            ]
        )
        run = asyncio.run(
            run_evaluation(
                dataset=ds,
                target=app,
                evaluators=[
                    RetrievalEvaluator(k=2, metric="hit"),
                    FaithfulnessEvaluator(faith_client),
                    AnswerRelevanceEvaluator(rel_client),
                ],
                config=RunConfig(
                    dataset_path="inline",
                    target="rag",
                    model="extractive",
                    evaluators=["rag_retrieval", "rag_faithfulness", "rag_answer_relevance"],
                ),
                store=store,
            )
        )
        summary = store.get_run_summary(run.id)
        assert summary["outputs_count"] == 2
        metrics = summary["metrics"]
        assert isinstance(metrics, dict)
        assert metrics["rag_retrieval"]["mean"] == 1.0
        assert metrics["rag_faithfulness"]["mean"] == 1.0
    finally:
        store.close()
