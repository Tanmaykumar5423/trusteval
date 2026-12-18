"""Core Pydantic v2 data models for TrustEval."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class ScoreStatus(StrEnum):
    OK = "ok"
    FAILED = "failed"
    SKIPPED = "skipped"


class Case(BaseModel):
    """A single evaluation test case."""

    id: str = Field(..., min_length=1)
    input: str = Field(..., min_length=1)
    reference: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)

    @field_validator("input")
    @classmethod
    def _strip_empty_input(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Case.input must not be blank")
        return v


class TraceStep(BaseModel):
    """A single retrieval or tool-call step in an execution trace."""

    kind: str = Field(..., description="e.g. 'retrieval', 'tool_call', 'llm'")
    name: str = ""
    input: dict[str, Any] = Field(default_factory=dict)
    output: Any = None
    latency_ms: float | None = Field(default=None, ge=0.0)


class Trace(BaseModel):
    """Structured execution trace for RAG or agent targets."""

    retrieved_chunks: list[str] = Field(default_factory=list)
    steps: list[TraceStep] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Score(BaseModel):
    """Result returned by any Evaluator."""

    evaluator: str = Field(..., min_length=1)
    evaluator_version: str = Field(default="0.1.0", min_length=1)
    value: float | None = None
    label: str | None = None
    status: ScoreStatus = ScoreStatus.OK
    rationale: str | None = None
    judge_model: str | None = None
    cost_usd: float = Field(default=0.0, ge=0.0)
    latency_ms: float | None = Field(default=None, ge=0.0)
    raw_json: dict[str, Any] | None = None


class RunConfig(BaseModel):
    """Reproducible configuration for an evaluation run."""

    dataset_path: str
    target: str
    model: str
    evaluators: list[str] = Field(..., min_length=1)
    judge_model: str | None = None
    judge_prompt_version: str | None = None
    concurrency: int = Field(default=8, ge=1)
    seed: int = 42
    max_budget_usd: float = Field(default=5.0, ge=0.0)


class OutputRecord(BaseModel):
    """Stored target output and trace for one case in a run."""

    id: str
    run_id: str
    case_id: str
    output: str
    output_hash: str
    trace: Trace | None = None
    latency_ms: float = Field(ge=0.0)
    tokens_in: int = Field(default=0, ge=0)
    tokens_out: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)


class RunRecord(BaseModel):
    """Metadata for a completed or in-progress evaluation run."""

    id: str
    config_hash: str
    dataset_hash: str
    git_sha: str | None = None
    target: str
    model: str
    status: str = "running"
    cost_usd: float = Field(default=0.0, ge=0.0)
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class HumanLabel(BaseModel):
    """Human annotation keyed by (case_id, output_hash) for judge calibration."""

    id: str
    case_id: str
    output_hash: str
    annotator: str = Field(..., min_length=1)
    label: str = Field(..., min_length=1)
    score: float | None = None
    notes: str | None = None


class JudgeReport(BaseModel):
    """Summary of judge reliability against human/proxy labels and bias probes."""

    judge_config_hash: str
    dataset_id: str
    cohens_kappa: float
    weighted_kappa: float | None = None
    spearman: float
    position_flip_rate: float = Field(ge=0.0, le=1.0)
    verbosity_corr: float
    self_preference_delta: float | None = None
    n_items: int | None = None
    n_dropped: int = 0
    parse_failure_rate: float = 0.0
    kappa_ci_low: float | None = None
    kappa_ci_high: float | None = None
    qwk_ci_low: float | None = None
    qwk_ci_high: float | None = None
    spearman_ci_low: float | None = None
    spearman_ci_high: float | None = None
    fail_prevalence: float | None = None
    fail_precision: float | None = None
    fail_recall: float | None = None
    position_n_pairs: int | None = None
    position_flips: int | None = None
    verbosity_n_pairs: int | None = None
    self_preference_n_pairs: int | None = None
    # Provenance and known-winner position-probe details (new in v0.1.0 audit fixes).
    model: str | None = None
    label_provenance: str | None = None
    position_known_winner_pairs: int | None = None
    position_accuracy: float | None = None
    position_accuracy_ci_low: float | None = None
    position_accuracy_ci_high: float | None = None
    position_forward_accuracy: float | None = None
    position_reverse_accuracy: float | None = None
    position_mean_order_accuracy: float | None = None
    position_mean_order_ci_low: float | None = None
    position_mean_order_ci_high: float | None = None
    position_n_ties: int | None = None
    position_n_dropped: int | None = None
    position_note: str | None = None
    verbosity_verbose_win_rate: float | None = None
    verbosity_mean_delta: float | None = None
    self_preference_self_win_rate: float | None = None
    self_preference_win_ci_low: float | None = None
    self_preference_win_ci_high: float | None = None
    self_preference_delta_ci_low: float | None = None
    self_preference_delta_ci_high: float | None = None
    self_preference_note: str | None = None
