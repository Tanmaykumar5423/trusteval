"""RAG evaluators: retrieval (hit@k, MRR, nDCG), claim-level faithfulness, and answer relevance."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence

from pydantic import BaseModel, Field, ValidationError

from trusteval.evaluators.base import BaseEvaluator
from trusteval.evaluators.judge import JudgeClient
from trusteval.models import Case, Score, ScoreStatus, Trace


def hit_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    return 1.0 if any(doc_id in relevant_ids for doc_id in retrieved_ids[:k]) else 0.0


def mrr(retrieved_ids: Sequence[str], relevant_ids: set[str]) -> float:
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids or k <= 0:
        return 0.0
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, doc_id in enumerate(retrieved_ids[:k], start=1)
        if doc_id in relevant_ids
    )
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Share of relevant docs retrieved in the top-k (retrieval recall)."""
    if not relevant_ids or k <= 0:
        return 0.0
    hits = sum(1 for doc_id in retrieved_ids[:k] if doc_id in relevant_ids)
    return hits / len(relevant_ids)


class RetrievalEvaluator(BaseEvaluator):
    """Computes Hit@k, MRR, nDCG@k, and recall@k from trace.metadata['retrieved_ids']."""

    name = "rag_retrieval"
    version = "0.1.0"

    def __init__(self, *, k: int = 3, metric: str = "ndcg") -> None:
        self.k = k
        self.metric = metric

    def evaluate(self, case: Case, output: str, trace: Trace | None = None) -> Score:
        rel_raw = case.metadata.get("relevant_doc_ids")
        if not isinstance(rel_raw, list) or trace is None:
            return Score(
                evaluator=self.name,
                evaluator_version=self.version,
                status=ScoreStatus.SKIPPED,
                rationale="Missing relevant_doc_ids or retrieval trace",
            )
        relevant = {str(x) for x in rel_raw}
        retrieved = [str(x) for x in trace.metadata.get("retrieved_ids", [])]
        h = hit_at_k(retrieved, relevant, self.k)
        r = mrr(retrieved, relevant)
        n = ndcg_at_k(retrieved, relevant, self.k)
        rec = recall_at_k(retrieved, relevant, self.k)
        val = {"hit": h, "mrr": r, "ndcg": n, "recall": rec}.get(self.metric, n)
        return Score(
            evaluator=self.name,
            evaluator_version=self.version,
            value=round(val, 6),
            label="pass" if h > 0 else "fail",
            rationale=(
                f"hit@{self.k}={h:.2f}, recall@{self.k}={rec:.2f}, "
                f"mrr={r:.2f}, ndcg@{self.k}={n:.2f}"
            ),
            raw_json={
                "hit_at_k": h,
                "recall_at_k": rec,
                "mrr": r,
                "ndcg_at_k": n,
                "k": self.k,
            },
        )


class _FaithfulnessSchema(BaseModel):
    supported_claims: int = Field(..., ge=0)
    total_claims: int = Field(..., ge=1)
    rationale: str = Field(..., min_length=1)


class FaithfulnessEvaluator(BaseEvaluator):
    """Claim-level faithfulness of output against trace.retrieved_chunks."""

    name = "rag_faithfulness"
    version = "0.1.0"

    def __init__(self, client: JudgeClient | None = None) -> None:
        self.client = client

    def evaluate(self, case: Case, output: str, trace: Trace | None = None) -> Score:
        if trace is None or not trace.retrieved_chunks:
            return Score(
                evaluator=self.name,
                evaluator_version=self.version,
                status=ScoreStatus.SKIPPED,
                rationale="No retrieved_chunks in trace",
            )

        context = "\n---\n".join(trace.retrieved_chunks)
        if self.client is None:
            # Deterministic lexical fallback when no judge client is configured
            out_words = {w.lower() for w in output.split() if len(w) > 3}
            ctx_words = {w.lower() for w in context.split() if len(w) > 3}
            ratio = len(out_words & ctx_words) / max(1, len(out_words))
            return Score(
                evaluator=self.name,
                evaluator_version=self.version,
                value=round(ratio, 6),
                label="pass" if ratio >= 0.5 else "fail",
                rationale="Lexical grounding ratio against retrieved_chunks",
            )

        prompt = (
            "Decompose the Output into atomic factual claims and count how many are directly "
            "supported by the Context.\n"
            "Return ONLY valid JSON: "
            '{"supported_claims": int, "total_claims": int, "rationale": str}.\n\n'
            f"Context:\n{context}\n\nOutput:\n{output}\n"
        )
        resp = self.client.complete(prompt)
        try:
            parsed = _FaithfulnessSchema.model_validate(json.loads(resp.text))
        except (json.JSONDecodeError, ValidationError) as exc:
            return Score(
                evaluator=self.name,
                evaluator_version=self.version,
                status=ScoreStatus.FAILED,
                rationale=f"Faithfulness judge parse failed: {exc}",
                judge_model=self.client.model,
                cost_usd=resp.cost_usd,
                raw_json={"raw_text": resp.text},
            )
        ratio = min(1.0, parsed.supported_claims / parsed.total_claims)
        return Score(
            evaluator=self.name,
            evaluator_version=self.version,
            value=round(ratio, 6),
            label="pass" if ratio >= 0.8 else "fail",
            rationale=parsed.rationale,
            judge_model=self.client.model,
            cost_usd=resp.cost_usd,
            latency_ms=resp.latency_ms,
            raw_json=parsed.model_dump(),
        )


class _RelevanceSchema(BaseModel):
    score: float = Field(..., ge=0.0, le=1.0)
    rationale: str = Field(..., min_length=1)


class AnswerRelevanceEvaluator(BaseEvaluator):
    """Measures whether the output directly answers case.input."""

    name = "rag_answer_relevance"
    version = "0.1.0"

    def __init__(self, client: JudgeClient | None = None) -> None:
        self.client = client

    def evaluate(self, case: Case, output: str, trace: Trace | None = None) -> Score:
        if self.client is None:
            q_words = {w.lower().strip("?.,") for w in case.input.split() if len(w) > 3}
            o_words = {w.lower().strip("?.,") for w in output.split() if len(w) > 3}
            overlap = len(q_words & o_words) / max(1, len(q_words))
            return Score(
                evaluator=self.name,
                evaluator_version=self.version,
                value=round(min(1.0, overlap), 6),
                label="pass" if overlap >= 0.25 else "fail",
                rationale="Lexical relevance overlap with query",
            )

        prompt = (
            "Rate how directly the Output answers the Question (0.0 to 1.0).\n"
            'Return ONLY valid JSON: {"score": float, "rationale": str}.\n\n'
            f"Question: {case.input}\nOutput: {output}\n"
        )
        resp = self.client.complete(prompt)
        try:
            parsed = _RelevanceSchema.model_validate(json.loads(resp.text))
        except (json.JSONDecodeError, ValidationError) as exc:
            return Score(
                evaluator=self.name,
                evaluator_version=self.version,
                status=ScoreStatus.FAILED,
                rationale=f"Relevance judge parse failed: {exc}",
                judge_model=self.client.model,
                cost_usd=resp.cost_usd,
                raw_json={"raw_text": resp.text},
            )
        return Score(
            evaluator=self.name,
            evaluator_version=self.version,
            value=round(parsed.score, 6),
            label="pass" if parsed.score >= 0.7 else "fail",
            rationale=parsed.rationale,
            judge_model=self.client.model,
            cost_usd=resp.cost_usd,
            latency_ms=resp.latency_ms,
            raw_json=parsed.model_dump(),
        )
