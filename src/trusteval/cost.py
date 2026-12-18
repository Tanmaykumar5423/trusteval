"""Dry-run cost estimator and per-run cost report formatting."""

from __future__ import annotations

from dataclasses import dataclass

from trusteval.dataset import LoadedDataset

# Approximate default per-1M-token rates (USD) for dry-run planning; local/mock = 0.
DEFAULT_MODEL_RATES_PER_1M: dict[str, tuple[float, float]] = {
    "mock": (0.0, 0.0),
    "ollama": (0.0, 0.0),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "gemini/gemini-2.0-flash": (0.10, 0.40),
}


@dataclass(frozen=True)
class DryRunEstimate:
    """Estimated token and USD spend for a planned run."""

    cases_count: int
    est_tokens_in: int
    est_tokens_out: int
    est_target_cost_usd: float
    est_judge_cost_usd: float

    @property
    def est_total_cost_usd(self) -> float:
        return self.est_target_cost_usd + self.est_judge_cost_usd


def _rate_for_model(model: str) -> tuple[float, float]:
    if model.startswith("ollama/") or model == "mock":
        return (0.0, 0.0)
    return DEFAULT_MODEL_RATES_PER_1M.get(model, (1.00, 3.00))


def estimate_run_cost(
    dataset: LoadedDataset,
    *,
    model: str,
    evaluators: list[str],
    judge_model: str | None = None,
    avg_output_tokens: int = 180,
) -> DryRunEstimate:
    """Estimate target + judge token usage and USD cost before executing API calls."""
    n = len(dataset.cases)
    est_in = sum(max(1, len(c.input) // 4) for c in dataset.cases)
    est_out = n * avg_output_tokens

    in_rate, out_rate = _rate_for_model(model)
    target_cost = (est_in / 1_000_000) * in_rate + (est_out / 1_000_000) * out_rate

    judge_calls_per_case = sum(
        2 if "pairwise" in ev else (1 if "judge" in ev else 0) for ev in evaluators
    )
    judge_cost = 0.0
    if judge_calls_per_case > 0:
        j_in_rate, j_out_rate = _rate_for_model(judge_model or model)
        j_in = judge_calls_per_case * (est_in + est_out + n * 120)
        j_out = judge_calls_per_case * n * 80
        judge_cost = (j_in / 1_000_000) * j_in_rate + (j_out / 1_000_000) * j_out_rate

    return DryRunEstimate(
        cases_count=n,
        est_tokens_in=est_in,
        est_tokens_out=est_out,
        est_target_cost_usd=round(target_cost, 6),
        est_judge_cost_usd=round(judge_cost, 6),
    )
