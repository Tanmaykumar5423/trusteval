"""Judge reliability report generation combining calibration agreement and bias probes."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from trusteval.calibration import AgreementSummary
from trusteval.models import JudgeReport
from trusteval.probes import PositionBiasResult, SelfPreferenceResult, VerbosityBiasResult


def build_judge_report(
    *,
    judge_config_hash: str,
    dataset_id: str,
    agreement: AgreementSummary,
    position: PositionBiasResult,
    verbosity: VerbosityBiasResult,
    self_pref: SelfPreferenceResult | None = None,
    self_pref_n_pairs: int | None = None,
    self_preference_delta: float | None = None,
    self_pref_win_rate: float | None = None,
    self_pref_win_ci_low: float | None = None,
    self_pref_win_ci_high: float | None = None,
    self_pref_delta_ci_low: float | None = None,
    self_pref_delta_ci_high: float | None = None,
    self_pref_note: str | None = None,
    model: str | None = None,
    label_provenance: str | None = None,
) -> JudgeReport:
    """Assemble a validated JudgeReport record from agreement and bias probe outputs.

    `self_preference_delta` overrides `self_pref.self_preference_delta` so callers can
    pass a judge's directional delta from `run_cross_self_preference_probe` together
    with the matching directional CI via the `self_pref_*` keyword arguments.
    """
    delta = (
        self_preference_delta
        if self_preference_delta is not None
        else (self_pref.self_preference_delta if self_pref is not None else None)
    )
    n_pairs = (
        self_pref_n_pairs
        if self_pref_n_pairs is not None
        else (self_pref.n_pairs if self_pref is not None else None)
    )
    return JudgeReport(
        judge_config_hash=judge_config_hash,
        dataset_id=dataset_id,
        cohens_kappa=round(agreement.cohens_kappa, 6),
        weighted_kappa=(
            round(agreement.quadratic_weighted_kappa, 6)
            if agreement.quadratic_weighted_kappa is not None
            else None
        ),
        spearman=round(agreement.spearman_rho or 0.0, 6),
        position_flip_rate=position.flip_rate,
        verbosity_corr=verbosity.length_score_corr,
        self_preference_delta=delta,
        n_items=agreement.n_items,
        n_dropped=agreement.n_dropped,
        parse_failure_rate=agreement.parse_failure_rate,
        kappa_ci_low=agreement.kappa_ci[0] if agreement.kappa_ci else None,
        kappa_ci_high=agreement.kappa_ci[1] if agreement.kappa_ci else None,
        qwk_ci_low=agreement.qwk_ci[0] if agreement.qwk_ci else None,
        qwk_ci_high=agreement.qwk_ci[1] if agreement.qwk_ci else None,
        spearman_ci_low=agreement.spearman_ci[0] if agreement.spearman_ci else None,
        spearman_ci_high=agreement.spearman_ci[1] if agreement.spearman_ci else None,
        fail_prevalence=agreement.fail_prevalence,
        fail_precision=agreement.fail_precision,
        fail_recall=agreement.fail_recall,
        position_n_pairs=position.n_pairs,
        position_flips=position.n_flips,
        verbosity_n_pairs=verbosity.n_pairs,
        self_preference_n_pairs=n_pairs,
        model=model,
        label_provenance=label_provenance,
        position_known_winner_pairs=position.n_known_winner_pairs or None,
        position_accuracy=position.accuracy,
        position_accuracy_ci_low=position.accuracy_ci_low,
        position_accuracy_ci_high=position.accuracy_ci_high,
        position_forward_accuracy=position.forward_accuracy,
        position_reverse_accuracy=position.reverse_accuracy,
        position_mean_order_accuracy=position.mean_order_accuracy,
        position_mean_order_ci_low=position.mean_order_accuracy_ci_low,
        position_mean_order_ci_high=position.mean_order_accuracy_ci_high,
        position_n_ties=position.n_ties if position.n_known_winner_pairs else None,
        position_n_dropped=position.n_dropped if position.n_known_winner_pairs else None,
        position_note=position.note or None,
        verbosity_verbose_win_rate=verbosity.verbose_win_rate,
        verbosity_mean_delta=verbosity.mean_score_delta,
        self_preference_self_win_rate=(
            self_pref_win_rate
            if self_pref_win_rate is not None
            else (self_pref.self_win_rate if self_pref is not None else None)
        ),
        self_preference_win_ci_low=(
            self_pref_win_ci_low
            if self_pref_win_ci_low is not None
            else (self_pref.win_rate_ci_low if self_pref is not None else None)
        ),
        self_preference_win_ci_high=(
            self_pref_win_ci_high
            if self_pref_win_ci_high is not None
            else (self_pref.win_rate_ci_high if self_pref is not None else None)
        ),
        self_preference_delta_ci_low=(
            self_pref_delta_ci_low
            if self_pref_delta_ci_low is not None
            else (self_pref.delta_ci_low if self_pref is not None else None)
        ),
        self_preference_delta_ci_high=(
            self_pref_delta_ci_high
            if self_pref_delta_ci_high is not None
            else (self_pref.delta_ci_high if self_pref is not None else None)
        ),
        self_preference_note=(
            self_pref_note
            if self_pref_note is not None
            else (self_pref.note if self_pref is not None else None)
        ),
    )


def _fmt_ci(
    point: Any,
    low: Any = None,
    high: Any = None,
    *,
    digits: int = 3,
    signed: bool = False,
) -> str:
    if point is None:
        return "-"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}"
    base = fmt.format(float(point))
    if low is None or high is None:
        return base
    return f"{base} [{fmt.format(float(low))}, {fmt.format(float(high))}]"


def _fmt_pct(value: Any) -> str:
    if value is None:
        return "-"
    return f"{float(value) * 100:.1f}%"


def format_judge_comparison_markdown(rows: list[Mapping[str, Any]]) -> str:
    """Render a Markdown comparison table across judges or judge prompt versions."""
    lines = [
        "# Judge Reliability Comparison Report",
        "",
        "| Judge / Prompt | Label provenance | Valid N | Dropped | Parse fail | "
        "Cohen's kappa (95% CI) | QWK (95% CI) | Spearman rho (95% CI) | Fail prev. | "
        "Fail P / R | Position acc (95% CI) | Position flip | Verbosity corr | "
        "Self-pref delta (95% CI) |",
        "| :--- | :--- | ---: | ---: | ---: | :--- | :--- | :--- | ---: | :---: | :--- | "
        "---: | ---: | :--- |",
    ]
    for r in rows:
        kappa = _fmt_ci(r.get("cohens_kappa"), r.get("kappa_ci_low"), r.get("kappa_ci_high"))
        qwk = _fmt_ci(r.get("weighted_kappa"), r.get("qwk_ci_low"), r.get("qwk_ci_high"))
        rho = _fmt_ci(r.get("spearman"), r.get("spearman_ci_low"), r.get("spearman_ci_high"))
        precision = r.get("fail_precision")
        recall = r.get("fail_recall")
        pr = (
            f"{precision:.2f} / {recall:.2f}"
            if precision is not None and recall is not None
            else "-"
        )
        n_items = r.get("n_items")
        pos_acc = _fmt_ci(
            r.get("position_accuracy"),
            r.get("position_accuracy_ci_low"),
            r.get("position_accuracy_ci_high"),
        )
        n_pos = r.get("position_n_pairs")
        flips = r.get("position_flips")
        pos_flip = _fmt_pct(r.get("position_flip_rate"))
        if n_pos is not None and flips is not None:
            pos_flip = f"{pos_flip} ({flips}/{n_pos})"
        self_pref = _fmt_ci(
            r.get("self_preference_delta"),
            r.get("self_preference_delta_ci_low"),
            r.get("self_preference_delta_ci_high"),
            signed=True,
        )
        provenance = r.get("label_provenance") or "-"
        lines.append(
            f"| {r.get('name', '-')} | {provenance} | "
            f"{n_items if n_items is not None else '-'} | "
            f"{r.get('n_dropped', 0)} | {_fmt_pct(r.get('parse_failure_rate'))} | "
            f"{kappa} | {qwk} | {rho} | {_fmt_pct(r.get('fail_prevalence'))} | {pr} | "
            f"{pos_acc} | {pos_flip} | "
            f"{_fmt_ci(r.get('verbosity_corr'), signed=True)} | {self_pref} |"
        )
    lines.append("")
    lines.append(
        "_Agreement is computed only on valid judge responses (`status == ok`). "
        "`Dropped` counts judge calls that failed to return schema-valid output; they are "
        "excluded, not counted as `fail`. Fail P / R is judge precision and recall on the "
        "reference `fail` class (human or proxy annotator). Position acc is strict accuracy "
        "on known-winner pairs (one output pass, one fail): a pair counts as correct only when "
        "the judge picks the known winner in BOTH A/B orders; ties count as incorrect. "
        "Position flip counts pairs whose winner changed under A/B swap (includes some "
        "forced choices on ties). Self-pref delta = self win rate - 0.5 with a percentile "
        "bootstrap 95% CI; `-` means no cross-model pairs were run for that row._"
    )
    lines.append("")
    return "\n".join(lines)
