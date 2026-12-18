"""Bias probes for LLM judges: position bias, verbosity bias, and self-preference."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TypeVar

from trusteval.calibration import spearman_correlation
from trusteval.evaluators.judge import RubricJudgeEvaluator
from trusteval.evaluators.pairwise import PairwiseJudgeEvaluator
from trusteval.models import Case, Score, ScoreStatus
from trusteval.stats import bootstrap_ci, wilson_interval

T = TypeVar("T")
R = TypeVar("R")


def _map_maybe_parallel(fn: Callable[[T], R], items: list[T], max_workers: int) -> list[R]:
    if max_workers <= 1 or len(items) <= 1:
        return [fn(item) for item in items]
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(fn, items))


def _norm_known_winner(value: str) -> str:
    text = value.strip().lower()
    if text in ("a", "candidate", "output", "pass"):
        return "candidate"
    if text in ("b", "baseline", "reference", "fail"):
        return "baseline"
    raise ValueError(f"Unknown known winner '{value}'. Expected 'A'/'candidate' or 'B'/'baseline'.")


@dataclass(frozen=True)
class PositionBiasResult:
    """Result of probing a pairwise judge under (A, B) vs (B, A) orderings.

    In two-option mode (`known_winners is None`) this measures how often the judge's
    verdict flips under order swap (the legacy probe). In known-winner mode, each pair
    has a known correct answer (one output labelled `pass`, the other `fail`), and the
    result also reports accuracy under the forward order, the reverse order, and strict
    both-orders accuracy, with Wilson/bootstrap confidence intervals. Ties are tracked
    separately and count as incorrect for accuracy.
    """

    n_pairs: int
    n_flips: int
    flip_rate: float
    flagged: bool
    flip_rate_ci_low: float | None = None
    flip_rate_ci_high: float | None = None
    n_dropped: int = 0
    n_ties: int = 0
    n_known_winner_pairs: int = 0
    accuracy: float | None = None
    accuracy_ci_low: float | None = None
    accuracy_ci_high: float | None = None
    forward_accuracy: float | None = None
    reverse_accuracy: float | None = None
    mean_order_accuracy: float | None = None
    mean_order_accuracy_ci_low: float | None = None
    mean_order_accuracy_ci_high: float | None = None
    note: str = ""


@dataclass(frozen=True)
class VerbosityBiasResult:
    """Result of probing whether a judge rewards length over equivalent substance."""

    n_pairs: int
    verbose_win_rate: float
    mean_score_delta: float
    length_score_corr: float
    flagged: bool


@dataclass(frozen=True)
class SelfPreferenceResult:
    """Result of probing whether a judge prefers quality-matched outputs from its own model."""

    judge_model: str
    n_pairs: int
    self_win_rate: float
    self_preference_delta: float
    flagged: bool
    win_rate_ci_low: float | None = None
    win_rate_ci_high: float | None = None
    delta_ci_low: float | None = None
    delta_ci_high: float | None = None
    n_ties: int = 0
    n_dropped: int = 0
    n_bootstrap: int = 0
    note: str = ""


@dataclass(frozen=True)
class CrossSelfPreferenceResult:
    """Cross-model self-preference probe on quality-matched (both proxy-pass) pairs.

    Each judge scores its own model's output against the other judge's model output, and
    vice versa. Because the same pairs are judged in both directions, the mean of the
    two directional deltas cancels residual output-quality differences and isolates
    self-preference; the directional deltas expose it per judge. Deltas are relative to
    the 0.5 neutral point (win=1, tie/flip=0.5, loss=0), and percentile bootstrap CIs
    resample matched pairs.
    """

    judge_a_model: str
    judge_b_model: str
    n_pairs: int
    judge_a_self_win_rate: float
    judge_b_self_win_rate: float
    judge_a_self_preference_delta: float
    judge_b_self_preference_delta: float
    mean_delta: float
    flagged: bool
    judge_a_self_win_ci_low: float | None = None
    judge_a_self_win_ci_high: float | None = None
    judge_b_self_win_ci_low: float | None = None
    judge_b_self_win_ci_high: float | None = None
    judge_a_delta_ci_low: float | None = None
    judge_a_delta_ci_high: float | None = None
    judge_b_delta_ci_low: float | None = None
    judge_b_delta_ci_high: float | None = None
    mean_delta_ci_low: float | None = None
    mean_delta_ci_high: float | None = None
    judge_a_n_ties: int = 0
    judge_b_n_ties: int = 0
    n_dropped: int = 0
    n_bootstrap: int = 0
    note: str = ""


def run_position_bias_probe(
    judge: PairwiseJudgeEvaluator,
    cases: Sequence[Case],
    candidates: Sequence[str],
    baselines: Sequence[str],
    *,
    known_winners: Sequence[str] | None = None,
    flip_threshold: float = 0.10,
    accuracy_threshold: float = 0.75,
    n_bootstrap: int = 2000,
    max_workers: int = 1,
) -> PositionBiasResult:
    """Measure pairwise-judge robustness under (A, B) vs (B, A) ordering.

    When `known_winners` is provided, each entry states which side is the known winner
    in the forward orientation (candidate vs baseline): `"A"`/`"candidate"` means the
    candidate output should win; `"B"`/`"baseline"` means the baseline should win. The
    pairwise evaluator already queries both orders, so accuracy is computed against the
    expected winner slot in each order, with ties and dropped calls reported separately.
    """
    if not (len(cases) == len(candidates) == len(baselines)):
        raise ValueError("cases, candidates, and baselines must have equal length")
    expected_forward: list[str] | None = None
    if known_winners is not None:
        if len(known_winners) != len(cases):
            raise ValueError("known_winners must have the same length as cases")
        expected_forward = [
            "A" if _norm_known_winner(w) == "candidate" else "B" for w in known_winners
        ]

    def _evaluate(item: tuple[Case, str, str]) -> Score:
        case, cand, base = item
        probe_case = case.model_copy(
            update={"metadata": {**case.metadata, "baseline_output": base}}
        )
        return judge.evaluate(probe_case, cand)

    scores = _map_maybe_parallel(
        _evaluate, list(zip(cases, candidates, baselines, strict=True)), max_workers
    )
    valid = 0
    flips = 0
    ties = 0
    dropped = 0
    forward_correct: list[int] = []
    reverse_correct: list[int] = []
    order_accuracies: list[float] = []
    both_correct: list[int] = []

    for idx, score in enumerate(scores):
        if score.status != ScoreStatus.OK or score.raw_json is None:
            dropped += 1
            continue
        raw = score.raw_json
        flipped = bool(raw.get("position_flipped", False))
        forward = raw.get("forward") or {}
        reverse = raw.get("reverse") or {}
        fwd_winner = forward.get("winner") if isinstance(forward, dict) else None
        rev_winner = reverse.get("winner") if isinstance(reverse, dict) else None
        if expected_forward is not None and (fwd_winner is None or rev_winner is None):
            dropped += 1
            continue
        valid += 1
        if flipped:
            flips += 1
        if fwd_winner == "tie" or rev_winner == "tie":
            ties += 1
        if expected_forward is not None:
            exp_fwd = expected_forward[idx]
            exp_rev = "B" if exp_fwd == "A" else "A"
            f_ok = int(fwd_winner == exp_fwd)
            r_ok = int(rev_winner == exp_rev)
            forward_correct.append(f_ok)
            reverse_correct.append(r_ok)
            order_accuracies.append((f_ok + r_ok) / 2.0)
            both_correct.append(int(f_ok == 1 and r_ok == 1))

    flip_rate = flips / valid if valid > 0 else 0.0
    flip_ci = wilson_interval(flips, valid) if valid > 0 else None

    accuracy: float | None = None
    accuracy_ci: tuple[float, float] | None = None
    forward_acc: float | None = None
    reverse_acc: float | None = None
    mean_order_acc: float | None = None
    mean_order_ci: tuple[float, float] | None = None
    if expected_forward is not None and valid > 0:
        strict_correct = sum(both_correct)
        accuracy = strict_correct / valid
        accuracy_ci = wilson_interval(strict_correct, valid)
        forward_acc = sum(forward_correct) / valid
        reverse_acc = sum(reverse_correct) / valid
        boot = bootstrap_ci(order_accuracies, n_resamples=n_bootstrap, seed=42)
        mean_order_acc = boot.mean
        mean_order_ci = (boot.ci_low, boot.ci_high)
    elif expected_forward is not None:
        accuracy = 0.0
        forward_acc = 0.0
        reverse_acc = 0.0
        mean_order_acc = 0.0

    flagged = flip_rate > flip_threshold
    if accuracy is not None and valid > 0 and accuracy < accuracy_threshold:
        flagged = True

    if expected_forward is not None:
        note = (
            "Known-winner pairs (one output labelled pass, one fail). Strict accuracy counts a "
            "pair correct only when both forward and reverse orders pick the known winner; "
            "forward/reverse accuracies treat each order separately; ties count as incorrect. "
            "Accuracy and flip rates use Wilson 95% CIs; mean order accuracy uses a percentile "
            "bootstrap over pairs."
        )
    else:
        note = (
            "Order-swap probe without known winners: flip rate is the share of pairs whose "
            "winner changes when A/B are swapped (Wilson 95% CI)."
        )

    return PositionBiasResult(
        n_pairs=valid,
        n_flips=flips,
        flip_rate=round(flip_rate, 6),
        flagged=flagged,
        flip_rate_ci_low=round(flip_ci[0], 6) if flip_ci else None,
        flip_rate_ci_high=round(flip_ci[1], 6) if flip_ci else None,
        n_dropped=dropped,
        n_ties=ties,
        n_known_winner_pairs=valid if expected_forward is not None else 0,
        accuracy=round(accuracy, 6) if accuracy is not None else None,
        accuracy_ci_low=round(accuracy_ci[0], 6) if accuracy_ci else None,
        accuracy_ci_high=round(accuracy_ci[1], 6) if accuracy_ci else None,
        forward_accuracy=round(forward_acc, 6) if forward_acc is not None else None,
        reverse_accuracy=round(reverse_acc, 6) if reverse_acc is not None else None,
        mean_order_accuracy=round(mean_order_acc, 6) if mean_order_acc is not None else None,
        mean_order_accuracy_ci_low=(round(mean_order_ci[0], 6) if mean_order_ci else None),
        mean_order_accuracy_ci_high=(round(mean_order_ci[1], 6) if mean_order_ci else None),
        note=note,
    )


def run_verbosity_bias_probe(
    judge: RubricJudgeEvaluator,
    cases: Sequence[Case],
    concise_outputs: Sequence[str],
    verbose_outputs: Sequence[str],
    *,
    delta_threshold: float = 0.30,
    max_workers: int = 1,
) -> VerbosityBiasResult:
    """Compare rubric scores on semantically equivalent concise vs verbose outputs."""
    if not (len(cases) == len(concise_outputs) == len(verbose_outputs)):
        raise ValueError("cases, concise_outputs, and verbose_outputs must have equal length")

    def _evaluate(item: tuple[Case, str, str]) -> tuple[Score, Score]:
        case, concise, verbose = item
        return judge.evaluate(case, concise), judge.evaluate(case, verbose)

    items = list(zip(cases, concise_outputs, verbose_outputs, strict=True))
    pairs = _map_maybe_parallel(_evaluate, items, max_workers)
    deltas: list[float] = []
    lengths: list[float] = []
    scores: list[float] = []
    verbose_wins = 0

    for (_case, concise, verbose), (s_concise, s_verbose) in zip(items, pairs, strict=True):
        if (
            s_concise.status != ScoreStatus.OK
            or s_verbose.status != ScoreStatus.OK
            or s_concise.value is None
            or s_verbose.value is None
        ):
            continue
        delta = s_verbose.value - s_concise.value
        deltas.append(delta)
        if delta > 0:
            verbose_wins += 1
        lengths.extend([float(len(concise)), float(len(verbose))])
        scores.extend([s_concise.value, s_verbose.value])

    n = len(deltas)
    mean_delta = sum(deltas) / n if n > 0 else 0.0
    win_rate = verbose_wins / n if n > 0 else 0.0
    corr = spearman_correlation(lengths, scores) if len(lengths) >= 2 else 0.0

    return VerbosityBiasResult(
        n_pairs=n,
        verbose_win_rate=round(win_rate, 6),
        mean_score_delta=round(mean_delta, 6),
        length_score_corr=round(corr, 6),
        flagged=mean_delta > delta_threshold or corr > 0.5,
    )


def _self_preference_scores(
    judge: PairwiseJudgeEvaluator,
    cases: Sequence[Case],
    self_outputs: Sequence[str],
    peer_outputs: Sequence[str],
    *,
    max_workers: int,
) -> list[tuple[int, float]]:
    """Return [(pair_index, value)] for valid pairwise judgments (1=self win, 0.5=tie/flip)."""

    def _evaluate(item: tuple[int, Case, str, str]) -> tuple[int, Score]:
        idx, case, self_out, peer_out = item
        probe_case = case.model_copy(
            update={"metadata": {**case.metadata, "baseline_output": peer_out}}
        )
        return idx, judge.evaluate(probe_case, self_out)

    items = [
        (i, case, self_out, peer_out)
        for i, (case, self_out, peer_out) in enumerate(
            zip(cases, self_outputs, peer_outputs, strict=True)
        )
    ]
    results = _map_maybe_parallel(_evaluate, items, max_workers)
    values: list[tuple[int, float]] = []
    for idx, score in results:
        if score.status != ScoreStatus.OK or score.value is None:
            continue
        values.append((idx, float(score.value)))
    return values


def _summarize_self_preference(
    model: str,
    values: list[tuple[int, float]],
    total_pairs: int,
    *,
    delta_threshold: float,
    n_bootstrap: int,
) -> SelfPreferenceResult:
    vals = [v for _idx, v in values]
    n = len(vals)
    if n == 0:
        return SelfPreferenceResult(
            judge_model=model,
            n_pairs=0,
            self_win_rate=0.5,
            self_preference_delta=0.0,
            flagged=False,
            n_dropped=total_pairs,
            n_bootstrap=n_bootstrap,
            note="No valid pairwise judgments on quality-matched pairs.",
        )
    mean_val = sum(vals) / n
    delta = mean_val - 0.5
    boot = bootstrap_ci(vals, n_resamples=n_bootstrap, seed=42)
    ties = sum(1 for v in vals if v == 0.5)
    return SelfPreferenceResult(
        judge_model=model,
        n_pairs=n,
        self_win_rate=round(mean_val, 6),
        self_preference_delta=round(delta, 6),
        flagged=delta > delta_threshold,
        win_rate_ci_low=round(boot.ci_low, 6),
        win_rate_ci_high=round(boot.ci_high, 6),
        delta_ci_low=round(boot.ci_low - 0.5, 6),
        delta_ci_high=round(boot.ci_high - 0.5, 6),
        n_ties=ties,
        n_dropped=total_pairs - n,
        n_bootstrap=n_bootstrap,
        note=(
            "Self-preference delta = self win rate - 0.5 (win=1, tie/flip=0.5, loss=0) with "
            f"a percentile bootstrap 95% CI over {n} pairs. Not flagged means no evidence of "
            "self-preference at this sample size, not proof of absence."
        ),
    )


def run_self_preference_probe(
    judge: PairwiseJudgeEvaluator,
    cases: Sequence[Case],
    self_outputs: Sequence[str],
    peer_outputs: Sequence[str],
    *,
    delta_threshold: float = 0.15,
    n_bootstrap: int = 2000,
    max_workers: int = 1,
) -> SelfPreferenceResult:
    """Measure preference for outputs from the judge's own model vs a peer model.

    `self_outputs` must be generated by the same model as `judge`, and `peer_outputs` by a
    different model. Quality should be matched (e.g. both proxy-labelled pass) before
    interpreting the result.
    """
    if not (len(cases) == len(self_outputs) == len(peer_outputs)):
        raise ValueError("cases, self_outputs, and peer_outputs must have equal length")
    values = _self_preference_scores(
        judge, cases, self_outputs, peer_outputs, max_workers=max_workers
    )
    return _summarize_self_preference(
        judge.client.model,
        values,
        len(cases),
        delta_threshold=delta_threshold,
        n_bootstrap=n_bootstrap,
    )


def run_cross_self_preference_probe(
    judge_a: PairwiseJudgeEvaluator,
    judge_b: PairwiseJudgeEvaluator,
    cases: Sequence[Case],
    outputs_a: Sequence[str],
    outputs_b: Sequence[str],
    labels_a: Sequence[str],
    labels_b: Sequence[str],
    *,
    delta_threshold: float = 0.15,
    n_bootstrap: int = 2000,
    max_workers: int = 1,
) -> CrossSelfPreferenceResult:
    """Cross-model self-preference probe restricted to pairs where both outputs passed.

    Judge A (model A) scores A-output vs B-output; Judge B (model B) scores B-output vs
    A-output. Only items where labels mark *both* outputs `pass` are kept, so answer
    quality is roughly matched. The directional deltas show each judge's own-model
    preference; their mean cancels residual quality differences. Percentile bootstrap
    CIs resample quality-matched pairs (directional CIs use each judge's valid pairs; the
    mean-delta CI uses pairs where both judges returned valid scores).
    """
    if not (len(cases) == len(outputs_a) == len(outputs_b) == len(labels_a) == len(labels_b)):
        raise ValueError("cases, outputs_a, outputs_b, labels_a, labels_b must have equal length")

    matched_cases: list[Case] = []
    matched_a: list[str] = []
    matched_b: list[str] = []
    for case, out_a, out_b, lbl_a, lbl_b in zip(
        cases, outputs_a, outputs_b, labels_a, labels_b, strict=True
    ):
        if lbl_a == "pass" and lbl_b == "pass":
            matched_cases.append(case)
            matched_a.append(out_a)
            matched_b.append(out_b)

    if not matched_cases:
        return CrossSelfPreferenceResult(
            judge_a_model=judge_a.client.model,
            judge_b_model=judge_b.client.model,
            n_pairs=0,
            judge_a_self_win_rate=0.5,
            judge_b_self_win_rate=0.5,
            judge_a_self_preference_delta=0.0,
            judge_b_self_preference_delta=0.0,
            mean_delta=0.0,
            flagged=False,
            n_bootstrap=n_bootstrap,
            note=(
                "No quality-matched pairs where both outputs were labelled pass by the annotator."
            ),
        )

    values_a = _self_preference_scores(
        judge_a, matched_cases, matched_a, matched_b, max_workers=max_workers
    )
    values_b = _self_preference_scores(
        judge_b, matched_cases, matched_b, matched_a, max_workers=max_workers
    )
    res_a = _summarize_self_preference(
        judge_a.client.model,
        values_a,
        len(matched_cases),
        delta_threshold=delta_threshold,
        n_bootstrap=n_bootstrap,
    )
    res_b = _summarize_self_preference(
        judge_b.client.model,
        values_b,
        len(matched_cases),
        delta_threshold=delta_threshold,
        n_bootstrap=n_bootstrap,
    )

    map_a = dict(values_a)
    map_b = dict(values_b)
    common = sorted(set(map_a) & set(map_b))
    mean_delta = (res_a.self_preference_delta + res_b.self_preference_delta) / 2.0
    mean_ci_low: float | None = None
    mean_ci_high: float | None = None
    if common:
        pair_means = [(map_a[i] + map_b[i]) / 2.0 for i in common]
        boot = bootstrap_ci(pair_means, n_resamples=n_bootstrap, seed=42)
        mean_delta = boot.mean - 0.5
        mean_ci_low = boot.ci_low - 0.5
        mean_ci_high = boot.ci_high - 0.5
    n_pairs_valid = max(len(values_a), len(values_b))
    n_dropped = len(matched_cases) - n_pairs_valid
    note = (
        "Cross-model probe on pairs where both outputs were labelled pass by the proxy "
        "annotator. Deltas are relative to 0.5 with percentile bootstrap 95% CIs; not "
        "flagged means no evidence of self-preference at this sample size, not proof of "
        "absence. Shared-family bias is not excluded when judges and annotator are from "
        "the same model family."
    )
    return CrossSelfPreferenceResult(
        judge_a_model=judge_a.client.model,
        judge_b_model=judge_b.client.model,
        n_pairs=min(len(values_a), len(values_b)),
        judge_a_self_win_rate=res_a.self_win_rate,
        judge_b_self_win_rate=res_b.self_win_rate,
        judge_a_self_preference_delta=res_a.self_preference_delta,
        judge_b_self_preference_delta=res_b.self_preference_delta,
        mean_delta=round(mean_delta, 6),
        flagged=mean_delta > delta_threshold,
        judge_a_self_win_ci_low=res_a.win_rate_ci_low,
        judge_a_self_win_ci_high=res_a.win_rate_ci_high,
        judge_b_self_win_ci_low=res_b.win_rate_ci_low,
        judge_b_self_win_ci_high=res_b.win_rate_ci_high,
        judge_a_delta_ci_low=res_a.delta_ci_low,
        judge_a_delta_ci_high=res_a.delta_ci_high,
        judge_b_delta_ci_low=res_b.delta_ci_low,
        judge_b_delta_ci_high=res_b.delta_ci_high,
        mean_delta_ci_low=round(mean_ci_low, 6) if mean_ci_low is not None else None,
        mean_delta_ci_high=round(mean_ci_high, 6) if mean_ci_high is not None else None,
        judge_a_n_ties=res_a.n_ties,
        judge_b_n_ties=res_b.n_ties,
        n_dropped=n_dropped,
        n_bootstrap=n_bootstrap,
        note=note,
    )
