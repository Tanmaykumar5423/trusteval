"""Evaluator plugin registry with entry-point discovery."""

from __future__ import annotations

from importlib.metadata import entry_points
from typing import Any

from trusteval.evaluators.agent import (
    AgentTaskSuccessEvaluator,
    ToolCallAccuracyEvaluator,
    TrajectoryEfficiencyEvaluator,
)
from trusteval.evaluators.base import Evaluator
from trusteval.evaluators.deterministic import BUILTIN_EVALUATORS
from trusteval.evaluators.rag import (
    AnswerRelevanceEvaluator,
    FaithfulnessEvaluator,
    RetrievalEvaluator,
)

_REGISTRY: dict[str, type[Any]] = {
    **BUILTIN_EVALUATORS,
    "rag_retrieval": RetrievalEvaluator,
    "rag_faithfulness": FaithfulnessEvaluator,
    "rag_answer_relevance": AnswerRelevanceEvaluator,
    "agent_task_success": AgentTaskSuccessEvaluator,
    "agent_tool_accuracy": ToolCallAccuracyEvaluator,
    "agent_efficiency": TrajectoryEfficiencyEvaluator,
}
_ENTRY_POINTS_LOADED = False


def _load_entry_points() -> None:
    global _ENTRY_POINTS_LOADED
    if _ENTRY_POINTS_LOADED:
        return
    for ep in entry_points(group="trusteval.evaluators"):
        _REGISTRY[ep.name] = ep.load()
    _ENTRY_POINTS_LOADED = True


def register_evaluator(name: str, cls: type[Evaluator]) -> None:
    """Register a custom evaluator class under `name`."""
    _REGISTRY[name] = cls


def get_evaluator(name: str, **kwargs: Any) -> Evaluator:
    """Instantiate a built-in or plugin evaluator by name."""
    _load_entry_points()
    cls = _REGISTRY.get(name)
    if cls is None:
        available = ", ".join(sorted(_REGISTRY))
        raise KeyError(f"Unknown evaluator '{name}'. Available: {available}")
    return cls(**kwargs)  # type: ignore[no-any-return]


def list_evaluators() -> list[str]:
    """Return sorted names of all registered evaluators."""
    _load_entry_points()
    return sorted(_REGISTRY)
