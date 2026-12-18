"""Statistical rigor: bootstrap confidence intervals, paired permutation tests, and MDE."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats as scipy_stats  # type: ignore[import-untyped]


@dataclass(frozen=True)
class BootstrapCI:
    mean: float
    ci_low: float
    ci_high: float


@dataclass(frozen=True)
class ComparisonResult:
    """Paired statistical comparison between baseline (A) and candidate (B) runs."""

    n_pairs: int
    mean_baseline: float
    mean_candidate: float
    delta: float
    ci_low: float
    ci_high: float
    p_value: float
    significant: bool
    mde_80: float
    mde_relative: float = 0.0
    n_resamples: int = 0
    p_value_floor: float = 0.0


def wilson_interval(
    successes: int,
    n: int,
    *,
    alpha: float = 0.05,
) -> tuple[float, float] | None:
    """Wilson score interval for a binomial proportion (better than normal at small n)."""
    if n <= 0:
        return None
    if successes < 0 or successes > n:
        raise ValueError("successes must be between 0 and n")
    z = float(scipy_stats.norm.ppf(1.0 - alpha / 2.0))
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BootstrapCI:
    """Compute a percentile bootstrap CI for the sample mean (vectorised with numpy)."""
    arr = np.asarray(values, dtype=float)
    n = arr.size
    if n == 0:
        raise ValueError("Cannot compute bootstrap CI on empty values")
    mean_val = float(arr.mean())
    if n == 1:
        return BootstrapCI(mean=mean_val, ci_low=mean_val, ci_high=mean_val)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return BootstrapCI(mean=mean_val, ci_low=float(lo), ci_high=float(hi))


def paired_permutation_test(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    n_permutations: int = 2000,
    seed: int = 42,
) -> float:
    """Two-sided paired sign-flip permutation test returning a Monte Carlo p-value."""
    base = np.asarray(baseline, dtype=float)
    cand = np.asarray(candidate, dtype=float)
    if base.shape != cand.shape:
        raise ValueError("baseline and candidate must have equal length")
    n = base.size
    if n == 0:
        raise ValueError("Cannot run permutation test on empty sequences")

    diffs = base - cand
    obs = abs(float(diffs.mean()))
    if obs == 0.0:
        return 1.0

    rng = np.random.default_rng(seed)
    extreme = 0
    # Chunk sign flips so large n does not allocate an excessive temporary matrix.
    remaining = n_permutations
    batch = max(1, min(n_permutations, 2_000_000 // max(1, n)))
    while remaining > 0:
        m = min(batch, remaining)
        signs = rng.integers(0, 2, size=(m, n), dtype=np.int8) * 2 - 1
        perm_means = np.abs((signs * diffs).mean(axis=1))
        extreme += int(np.count_nonzero(perm_means >= obs - 1e-12))
        remaining -= m
    return (extreme + 1) / (n_permutations + 1)


def minimum_detectable_effect(
    diffs: Sequence[float],
    *,
    alpha: float = 0.05,
    power: float = 0.80,
) -> float:
    """Paired MDE at `power` using the t distribution (small-sample aware).

    Uses (t_{1-alpha/2, n-1} + t_{power, n-1}) * sd / sqrt(n). For large n this
    converges to the familiar 2.80 * sd / sqrt(n); for n=10-60 it is wider,
    because the normal approximation understates uncertainty.
    """
    arr = np.asarray(diffs, dtype=float)
    n = arr.size
    if n < 2:
        return 0.0
    sd = float(arr.std(ddof=1))
    if sd == 0.0:
        return 0.0
    df = n - 1
    t_alpha = float(scipy_stats.t.ppf(1.0 - alpha / 2.0, df))
    t_beta = float(scipy_stats.t.ppf(power, df))
    return (t_alpha + t_beta) * sd / float(np.sqrt(n))


def compare_metric_runs(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    alpha: float = 0.05,
    n_resamples: int = 2000,
    seed: int = 42,
) -> ComparisonResult:
    """Compare two paired runs with bootstrap CI on delta, permutation p-value, and MDE."""
    base = np.asarray(baseline, dtype=float)
    cand = np.asarray(candidate, dtype=float)
    if base.shape != cand.shape:
        raise ValueError("baseline and candidate must have equal length")
    n = base.size
    if n == 0:
        raise ValueError("No paired observations to compare")

    diffs = cand - base
    ci = bootstrap_ci(diffs, n_resamples=n_resamples, alpha=alpha, seed=seed)
    p_val = paired_permutation_test(
        base.tolist(), cand.tolist(), n_permutations=n_resamples, seed=seed
    )
    mde = minimum_detectable_effect(diffs, alpha=alpha)
    base_mean = float(base.mean())
    mde_relative = mde / abs(base_mean) if abs(base_mean) > 1e-12 else 0.0

    return ComparisonResult(
        n_pairs=n,
        mean_baseline=round(base_mean, 6),
        mean_candidate=round(float(cand.mean()), 6),
        delta=round(ci.mean, 6),
        ci_low=round(ci.ci_low, 6),
        ci_high=round(ci.ci_high, 6),
        p_value=round(p_val, 6),
        significant=p_val < alpha,
        mde_80=round(mde, 6),
        mde_relative=round(mde_relative, 6),
        n_resamples=n_resamples,
        p_value_floor=round(1.0 / (n_resamples + 1), 10),
    )
