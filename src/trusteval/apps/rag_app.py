"""Reference RAG application (corpus + TF-IDF retriever + generator) with trace capture."""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from trusteval.adapters import TargetResponse
from trusteval.models import Case, Trace, TraceStep


@dataclass(frozen=True)
class DocumentChunk:
    """A single document chunk in the RAG corpus."""

    id: str
    text: str
    source_url: str = ""


class Retriever(Protocol):
    """Anything that can rank corpus chunks for a query."""

    def retrieve(self, query: str, *, top_k: int = 3) -> list[tuple[DocumentChunk, float]]: ...


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


class TfidfRetriever:
    """Zero-setup TF-IDF cosine-similarity retriever."""

    name = "tfidf_retriever"

    def __init__(self, chunks: list[DocumentChunk]) -> None:
        self.chunks = chunks
        self._doc_tf: list[Counter[str]] = [Counter(_tokenize(c.text)) for c in chunks]
        n_docs = max(1, len(chunks))
        df: Counter[str] = Counter()
        for tf in self._doc_tf:
            for tok in tf:
                df[tok] += 1
        self._idf: dict[str, float] = {
            tok: math.log((n_docs + 1) / (freq + 1)) + 1.0 for tok, freq in df.items()
        }

    def _tfidf_vec(self, tf: Counter[str]) -> dict[str, float]:
        return {tok: cnt * self._idf.get(tok, 1.0) for tok, cnt in tf.items()}

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        dot = sum(v * b.get(k, 0.0) for k, v in a.items())
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
        return dot / (na * nb) if na > 0.0 and nb > 0.0 else 0.0

    def retrieve(self, query: str, *, top_k: int = 3) -> list[tuple[DocumentChunk, float]]:
        q_vec = self._tfidf_vec(Counter(_tokenize(query)))
        scored = [
            (chunk, self._cosine(q_vec, self._tfidf_vec(tf)))
            for chunk, tf in zip(self.chunks, self._doc_tf, strict=True)
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


class EmbeddingRetriever:
    """Dense retriever over pre-computed embeddings supplied by an `embed_fn`.

    `embed_fn(texts) -> list[list[float]]` can wrap any embedding API (or a
    deterministic test double); vectors are L2-normalised so dot product is cosine.
    """

    name = "embedding_retriever"

    def __init__(
        self,
        chunks: list[DocumentChunk],
        embed_fn: Callable[[list[str]], list[list[float]]],
    ) -> None:
        self.chunks = chunks
        self.embed_fn = embed_fn
        if not chunks:
            self._doc_vecs = np.zeros((0, 0), dtype=float)
        else:
            raw = np.asarray(embed_fn([c.text for c in chunks]), dtype=float)
            if raw.ndim != 2 or raw.shape[0] != len(chunks):
                raise ValueError("embed_fn must return one vector per input text")
            norms = np.linalg.norm(raw, axis=1, keepdims=True)
            norms[norms == 0.0] = 1.0
            self._doc_vecs = raw / norms

    def retrieve(self, query: str, *, top_k: int = 3) -> list[tuple[DocumentChunk, float]]:
        if not self.chunks or top_k <= 0:
            return []
        q = np.asarray(self.embed_fn([query]), dtype=float)
        if q.ndim != 2 or q.shape[0] != 1:
            raise ValueError("embed_fn must return one vector per input text")
        qn = float(np.linalg.norm(q[0]))
        if qn == 0.0:
            scores = np.zeros(len(self.chunks), dtype=float)
        else:
            scores = self._doc_vecs @ (q[0] / qn)
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [(self.chunks[int(i)], float(scores[int(i)])) for i in order]


def load_corpus_jsonl(path: str | Path) -> list[DocumentChunk]:
    """Load corpus chunks from a JSONL file with {id, text, source_url}."""
    chunks: list[DocumentChunk] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            chunks.append(
                DocumentChunk(
                    id=str(row["id"]),
                    text=str(row["text"]),
                    source_url=str(row.get("source_url", "")),
                )
            )
    return chunks


class ReferenceRAGApp:
    """Minimal RAG pipeline returning TargetResponse with retrieved_chunks trace."""

    def __init__(
        self,
        retriever: Retriever,
        *,
        generator: Callable[[str, list[DocumentChunk]], str] | None = None,
        top_k: int = 3,
        retriever_name: str | None = None,
    ) -> None:
        self.retriever = retriever
        self.generator = generator or self._default_extractive_generator
        self.top_k = top_k
        self.retriever_name = retriever_name or getattr(retriever, "name", type(retriever).__name__)

    @staticmethod
    def _default_extractive_generator(query: str, chunks: list[DocumentChunk]) -> str:
        if not chunks:
            return "I could not find relevant information in the corpus."
        return chunks[0].text

    async def generate(self, case: Case) -> TargetResponse:
        t0 = time.perf_counter()
        hits = self.retriever.retrieve(case.input, top_k=self.top_k)
        ret_ms = (time.perf_counter() - t0) * 1000.0
        chunks = [c for c, _ in hits]

        t1 = time.perf_counter()
        answer = self.generator(case.input, chunks)
        gen_ms = (time.perf_counter() - t1) * 1000.0

        trace = Trace(
            retrieved_chunks=[c.text for c in chunks],
            steps=[
                TraceStep(
                    kind="retrieval",
                    name=self.retriever_name,
                    input={"query": case.input, "top_k": self.top_k},
                    output=[{"id": c.id, "score": round(s, 4)} for c, s in hits],
                    latency_ms=ret_ms,
                )
            ],
            metadata={"retrieved_ids": [c.id for c in chunks], "retriever": self.retriever_name},
        )
        return TargetResponse(
            output=answer,
            latency_ms=ret_ms + gen_ms,
            trace=trace,
        )
