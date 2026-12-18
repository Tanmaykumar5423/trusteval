"""Evaluator plugin interfaces, registry, and built-in evaluators."""

from trusteval.evaluators.agent import (
    AgentTaskSuccessEvaluator,
    ToolCallAccuracyEvaluator,
    TrajectoryEfficiencyEvaluator,
)
from trusteval.evaluators.base import BaseEvaluator, Evaluator
from trusteval.evaluators.deterministic import (
    BUILTIN_EVALUATORS,
    ExactMatchEvaluator,
    JsonSchemaValidityEvaluator,
    RegexEvaluator,
    TokenF1Evaluator,
)
from trusteval.evaluators.judge import (
    CachingJudgeClient,
    CassetteJudgeClient,
    JudgeClient,
    JudgeOutputSchema,
    JudgeRawResponse,
    LiteLLMJudgeClient,
    RubricJudgeEvaluator,
)
from trusteval.evaluators.pairwise import PairwiseJudgeEvaluator, PairwiseSchema
from trusteval.evaluators.rag import (
    AnswerRelevanceEvaluator,
    FaithfulnessEvaluator,
    RetrievalEvaluator,
    hit_at_k,
    mrr,
    ndcg_at_k,
)
from trusteval.evaluators.registry import get_evaluator, list_evaluators, register_evaluator

__all__ = [
    "BUILTIN_EVALUATORS",
    "AgentTaskSuccessEvaluator",
    "AnswerRelevanceEvaluator",
    "BaseEvaluator",
    "CachingJudgeClient",
    "CassetteJudgeClient",
    "Evaluator",
    "ExactMatchEvaluator",
    "FaithfulnessEvaluator",
    "JsonSchemaValidityEvaluator",
    "JudgeClient",
    "JudgeOutputSchema",
    "JudgeRawResponse",
    "LiteLLMJudgeClient",
    "PairwiseJudgeEvaluator",
    "PairwiseSchema",
    "RegexEvaluator",
    "RetrievalEvaluator",
    "RubricJudgeEvaluator",
    "TokenF1Evaluator",
    "ToolCallAccuracyEvaluator",
    "TrajectoryEfficiencyEvaluator",
    "get_evaluator",
    "hit_at_k",
    "list_evaluators",
    "mrr",
    "ndcg_at_k",
    "register_evaluator",
]
