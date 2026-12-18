"""Evaluator plugin contract (ADR 0001)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Protocol, runtime_checkable

from trusteval.models import Case, Score, Trace


@runtime_checkable
class Evaluator(Protocol):
    """Protocol implemented by all deterministic, judge, RAG, and agent evaluators."""

    name: str
    version: str

    def evaluate(
        self,
        case: Case,
        output: str,
        trace: Trace | None = None,
    ) -> Score: ...


class BaseEvaluator(ABC):
    """Convenience base class so custom evaluators stay under 30 lines."""

    name: str = "base"
    version: str = "0.1.0"

    @abstractmethod
    def evaluate(
        self,
        case: Case,
        output: str,
        trace: Trace | None = None,
    ) -> Score:
        raise NotImplementedError
