"""Statistical regression gate for CI/CD, with power awareness and multiplicity control."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from trusteval.stats import ComparisonResult, compare_metric_runs
from trusteval.store import SQLiteStore


class GateStatus(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    INCONCLUSIVE = "INCONCLUSIVE"


@dataclass(frozen=True)
class GateDecision:
    """Regression gate decision for one evaluator."""

    evaluator: str
    status: GateStatus
    reason: str
    comparison: ComparisonResult
    alpha: float = 0.05
    p_value_adjusted: float | None = None
    max_mde: float | None = None

    @property
    def passed(self) -> bool:
        """True only for a well-powered PASS (not for INCONCLUSIVE)."""
        return self.status is GateStatus.PASS

    @property
    def failed(self) -> bool:
        return self.status is GateStatus.FAIL

    @property
    def inconclusive(self) -> bool:
        return self.status is GateStatus.INCONCLUSIVE


def format_p_value(p_value: float) -> str:
    """Format a permutation p-value: values below 0.001 are shown as `<0.001`."""
    if p_value < 0.001:
        return "<0.001"
    return f"{p_value:.4f}"


def _format_p_text(cmp: ComparisonResult, *, adjusted: float | None = None) -> str:
    raw = format_p_value(cmp.p_value)
    if adjusted is not None:
        return f"p_holm={format_p_value(adjusted)} (raw p={raw})"
    return f"p={raw}"


def _decide(
    evaluator: str,
    cmp: ComparisonResult,
    *,
    alpha: float,
    p_value: float,
    p_value_adjusted: float | None,
    max_regression: float,
    max_mde: float | None,
) -> GateDecision:
    adjusted = p_value_adjusted if p_value_adjusted is not None else p_value
    p_label = (
        f"p_holm={format_p_value(adjusted)} (raw p={format_p_value(p_value)})"
        if p_value_adjusted is not None
        else f"p={format_p_value(p_value)}"
    )
    regressed = adjusted < alpha and cmp.delta < -abs(max_regression)
    if regressed:
        status = GateStatus.FAIL
        reason = (
            f"FAIL: {evaluator} regressed by {cmp.delta:+.4f} "
            f"(95% CI [{cmp.ci_low:+.4f}, {cmp.ci_high:+.4f}], {p_label} < {alpha})"
        )
    elif adjusted < alpha:
        status = GateStatus.PASS
        reason = (
            f"PASS: {evaluator} changed significantly in a non-regressing direction "
            f"(delta={cmp.delta:+.4f}, {p_label} < {alpha})"
        )
    elif max_mde is not None and cmp.mde_80 > max_mde:
        status = GateStatus.INCONCLUSIVE
        reason = (
            f"INCONCLUSIVE: {evaluator} was underpowered (MDE at 80% power = "
            f"{cmp.mde_80:.4f} > threshold {max_mde:.4f}; delta={cmp.delta:+.4f}, "
            f"95% CI [{cmp.ci_low:+.4f}, {cmp.ci_high:+.4f}], {p_label}). "
            "A regression this small cannot be ruled out; increase n or reduce variance."
        )
    else:
        status = GateStatus.PASS
        reason = (
            f"PASS: {evaluator} delta={cmp.delta:+.4f} "
            f"(95% CI [{cmp.ci_low:+.4f}, {cmp.ci_high:+.4f}], {p_label}, "
            f"MDE={cmp.mde_80:.4f})"
        )
    return GateDecision(
        evaluator=evaluator,
        status=status,
        reason=reason,
        comparison=cmp,
        alpha=alpha,
        p_value_adjusted=p_value_adjusted,
        max_mde=max_mde,
    )


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values (controls family-wise error rate)."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        value = min(1.0, (m - rank) * p_values[idx])
        running = max(running, value)
        adjusted[idx] = min(1.0, running)
    return adjusted


def _paired_lists(
    baseline_scores: Mapping[str, Mapping[str, float]],
    candidate_scores: Mapping[str, Mapping[str, float]],
    evaluator: str,
) -> tuple[list[float], list[float]]:
    base_vals: list[float] = []
    cand_vals: list[float] = []
    for case_id in sorted(set(baseline_scores) & set(candidate_scores)):
        b = baseline_scores[case_id]
        c = candidate_scores[case_id]
        if evaluator in b and evaluator in c:
            base_vals.append(float(b[evaluator]))
            cand_vals.append(float(c[evaluator]))
    return base_vals, cand_vals


def evaluate_gate_maps(
    baseline_scores: Mapping[str, Mapping[str, float]],
    candidate_scores: Mapping[str, Mapping[str, float]],
    *,
    evaluators: Sequence[str],
    alpha: float = 0.05,
    max_regression: float = 0.0,
    max_mde: float | None = 0.10,
    correction: str = "holm",
    n_resamples: int = 2000,
    seed: int = 42,
) -> list[GateDecision]:
    """Gate multiple evaluators with Holm correction across the family of tests."""
    if not evaluators:
        raise ValueError("At least one evaluator is required")
    comparisons: list[ComparisonResult] = []
    for evaluator in evaluators:
        base_vals, cand_vals = _paired_lists(baseline_scores, candidate_scores, evaluator)
        if not base_vals:
            raise ValueError(f"No paired scores found for evaluator '{evaluator}'")
        comparisons.append(
            compare_metric_runs(
                base_vals, cand_vals, alpha=alpha, n_resamples=n_resamples, seed=seed
            )
        )
    raw_ps = [c.p_value for c in comparisons]
    if correction == "holm":
        adjusted_ps: list[float | None] = list(holm_adjust(raw_ps))
    elif correction == "none":
        adjusted_ps = [None] * len(comparisons)
    else:
        raise ValueError(f"Unknown correction '{correction}'. Expected 'holm' or 'none'.")

    return [
        _decide(
            evaluator,
            cmp,
            alpha=alpha,
            p_value=cmp.p_value,
            p_value_adjusted=adjusted_ps[i],
            max_regression=max_regression,
            max_mde=max_mde,
        )
        for i, (evaluator, cmp) in enumerate(zip(evaluators, comparisons, strict=True))
    ]


def evaluate_gate_multi(
    store: SQLiteStore,
    *,
    baseline_run_id: str,
    candidate_run_id: str,
    evaluators: Sequence[str],
    alpha: float = 0.05,
    max_regression: float = 0.0,
    max_mde: float | None = 0.10,
    correction: str = "holm",
    n_resamples: int = 2000,
    seed: int = 42,
) -> list[GateDecision]:
    """Gate a candidate run against a baseline across evaluators (Holm-corrected)."""
    base_map = store.get_score_map(baseline_run_id)
    cand_map = store.get_score_map(candidate_run_id)
    return evaluate_gate_maps(
        base_map,
        cand_map,
        evaluators=evaluators,
        alpha=alpha,
        max_regression=max_regression,
        max_mde=max_mde,
        correction=correction,
        n_resamples=n_resamples,
        seed=seed,
    )


def evaluate_gate(
    store: SQLiteStore,
    *,
    baseline_run_id: str,
    candidate_run_id: str,
    evaluator: str,
    alpha: float = 0.05,
    max_regression: float = 0.0,
    max_mde: float | None = 0.10,
    n_resamples: int = 2000,
    seed: int = 42,
) -> GateDecision:
    """Gate a single evaluator (no multiplicity correction; see evaluate_gate_multi)."""
    decisions = evaluate_gate_multi(
        store,
        baseline_run_id=baseline_run_id,
        candidate_run_id=candidate_run_id,
        evaluators=[evaluator],
        alpha=alpha,
        max_regression=max_regression,
        max_mde=max_mde,
        correction="none",
        n_resamples=n_resamples,
        seed=seed,
    )
    return decisions[0]


def load_exported_run(path: str | Path) -> dict[str, Any]:
    """Load a run snapshot produced by `trusteval export`."""
    payload: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload.get("cases"), dict):
        raise ValueError(f"{path} is not a TrustEval run export (missing 'cases').")
    return payload


def exported_run_score_map(payload: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """Extract {case_id: {evaluator: value}} from an exported run payload."""
    cases = payload.get("cases", {})
    if not isinstance(cases, Mapping):
        raise ValueError("Invalid export: 'cases' must be a mapping")
    out: dict[str, dict[str, float]] = {}
    for case_id, evaluators in cases.items():
        if not isinstance(evaluators, Mapping):
            continue
        for ev, rec in evaluators.items():
            if not isinstance(rec, Mapping):
                continue
            if rec.get("status") == "ok" and rec.get("value") is not None:
                out.setdefault(str(case_id), {})[str(ev)] = float(rec["value"])
    return out


def evaluate_gate_files(
    *,
    baseline_file: str | Path,
    candidate_file: str | Path,
    evaluators: Sequence[str],
    alpha: float = 0.05,
    max_regression: float = 0.0,
    max_mde: float | None = 0.10,
    correction: str = "holm",
    n_resamples: int = 2000,
    seed: int = 42,
) -> list[GateDecision]:
    """Gate two exported run files without a database (CI-friendly)."""
    base_map = exported_run_score_map(load_exported_run(baseline_file))
    cand_map = exported_run_score_map(load_exported_run(candidate_file))
    return evaluate_gate_maps(
        base_map,
        cand_map,
        evaluators=evaluators,
        alpha=alpha,
        max_regression=max_regression,
        max_mde=max_mde,
        correction=correction,
        n_resamples=n_resamples,
        seed=seed,
    )


def format_gate_markdown(decisions: list[GateDecision]) -> str:
    """Format gate decisions as a GitHub PR comment."""
    if any(d.status is GateStatus.FAIL for d in decisions):
        overall = "FAIL"
    elif any(d.status is GateStatus.INCONCLUSIVE for d in decisions):
        overall = "INCONCLUSIVE"
    else:
        overall = "PASS"
    has_adjusted = any(d.p_value_adjusted is not None for d in decisions)
    header = "| Evaluator | Baseline | Candidate | Delta | 95% CI | p-value |"
    align = "| :--- | ---: | ---: | ---: | :---: | ---: |"
    if has_adjusted:
        header += " p (Holm) |"
        align += " ---: |"
    header += " MDE (80%) | Status |"
    align += " ---: | :---: |"
    lines = [
        f"## TrustEval Regression Gate: **{overall}**",
        "",
        header,
        align,
    ]
    for d in decisions:
        c = d.comparison
        status = (
            "**FAIL**"
            if d.status is GateStatus.FAIL
            else ("INCONCLUSIVE" if d.status is GateStatus.INCONCLUSIVE else "PASS")
        )
        row = (
            f"| `{d.evaluator}` | {c.mean_baseline:.3f} | {c.mean_candidate:.3f} | "
            f"{c.delta:+.3f} | [{c.ci_low:+.3f}, {c.ci_high:+.3f}] | "
            f"{format_p_value(c.p_value)} |"
        )
        if has_adjusted:
            adj = format_p_value(d.p_value_adjusted) if d.p_value_adjusted is not None else "-"
            row += f" {adj} |"
        row += f" {c.mde_80:.3f} | {status} |"
        lines.append(row)
    notes: list[str] = []
    if has_adjusted:
        notes.append(
            f"_p-values are Holm-adjusted across {len(decisions)} evaluator test(s) to control "
            "the family-wise false-positive rate._"
        )
    if any(d.comparison.p_value < 0.001 for d in decisions):
        notes.append(
            "_Permutation p-values below 0.001 are shown as `<0.001`; the Monte Carlo "
            "resolution floor is 1/(n_resamples + 1) per raw test (e.g., 0.0001 at 10,000 "
            "resamples). Increase n_resamples for finer resolution._"
        )
    for d in decisions:
        if d.status is GateStatus.INCONCLUSIVE:
            threshold = (
                f", above the configured threshold {d.max_mde:.3f}" if d.max_mde is not None else ""
            )
            notes.append(
                f"- `{d.evaluator}` is INCONCLUSIVE (underpowered): MDE at 80% power is "
                f"{d.comparison.mde_80:.3f}{threshold}. The gate cannot rule out a meaningful "
                "regression at this sample size."
            )
    if notes:
        lines.append("")
        lines.extend(notes)
    lines.append("")
    return "\n".join(lines)
