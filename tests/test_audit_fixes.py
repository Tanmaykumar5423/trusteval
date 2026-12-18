"""Tests for the v0.1.0 audit fixes: p-value floor formatting, known-winner probes, CIs."""

from __future__ import annotations

import json

import pytest

from trusteval import (
    Case,
    GateStatus,
    PairwiseJudgeEvaluator,
    RubricJudgeEvaluator,
    build_judge_report,
    compute_agreement,
    evaluate_gate_maps,
    format_gate_markdown,
    format_judge_comparison_markdown,
    format_p_value,
    run_cross_self_preference_probe,
    run_position_bias_probe,
    run_self_preference_probe,
    run_verbosity_bias_probe,
    wilson_interval,
)
from trusteval.evaluators.judge import JudgeRawResponse


class _AlwaysAJudge:
    model = "fake-always-a"

    def complete(self, prompt: str) -> JudgeRawResponse:
        return JudgeRawResponse(text=json.dumps({"winner": "A", "rationale": "A wins"}))


class _ContentJudge:
    """Picks the answer containing the marker [GOOD]; ties otherwise."""

    model = "fake-content"

    def complete(self, prompt: str) -> JudgeRawResponse:
        a_section = prompt.split("Response A:\n", 1)[1].split("\n\nResponse B:\n", 1)[0]
        b_section = prompt.split("\n\nResponse B:\n", 1)[1]
        a_good = "[GOOD]" in a_section
        b_good = "[GOOD]" in b_section
        winner = "tie" if a_good == b_good else ("A" if a_good else "B")
        return JudgeRawResponse(text=json.dumps({"winner": winner, "rationale": "content"}))


class _AllTieJudge:
    model = "fake-tie"

    def complete(self, prompt: str) -> JudgeRawResponse:
        return JudgeRawResponse(text=json.dumps({"winner": "tie", "rationale": "same"}))


class _RubricJudge:
    model = "fake-rubric"

    def complete(self, prompt: str) -> JudgeRawResponse:
        score = 5 if "[GOOD]" in prompt else 2
        return JudgeRawResponse(
            text=json.dumps(
                {"score": score, "label": "pass" if score >= 4 else "fail", "rationale": "r"}
            )
        )


class _ModelLoyalJudge:
    """Picks whichever response contains its own model's marker."""

    def __init__(self, model: str, marker: str) -> None:
        self.model = model
        self.marker = marker

    def complete(self, prompt: str) -> JudgeRawResponse:
        a_section = prompt.split("Response A:\n", 1)[1].split("\n\nResponse B:\n", 1)[0]
        b_section = prompt.split("\n\nResponse B:\n", 1)[1]
        a_own = self.marker in a_section
        b_own = self.marker in b_section
        winner = "tie" if a_own == b_own else ("A" if a_own else "B")
        return JudgeRawResponse(text=json.dumps({"winner": winner, "rationale": "loyal"}))


def test_format_p_value_and_gate_floor() -> None:
    assert format_p_value(0.0005) == "<0.001"
    assert format_p_value(0.001) == "0.0010"
    assert format_p_value(0.0123) == "0.0123"

    base = {f"c{i}": {"m": 1.0} for i in range(60)}
    cand = {f"c{i}": {"m": 0.0} for i in range(60)}
    decisions = evaluate_gate_maps(base, cand, evaluators=["m"], n_resamples=2000)
    d = decisions[0]
    assert d.status is GateStatus.FAIL
    assert d.comparison.n_resamples == 2000
    assert d.comparison.p_value_floor == pytest.approx(1 / 2001, abs=1e-9)
    md = format_gate_markdown(decisions)
    assert "<0.001" in md
    assert "Monte Carlo" in md
    assert "0.0005" not in md


def test_underpowered_gate_is_inconclusive() -> None:
    base = {f"c{i}": {"m": 1.0 if i < 20 else 0.0} for i in range(40)}
    cand = dict(base)
    for i in range(0, 40, 2):
        cand[f"c{i}"] = {"m": 0.0 if base[f"c{i}"]["m"] == 1.0 else 1.0}
    # Flip half the cases in both directions -> mean delta 0 but noisy; widen with one drop.
    cand["c0"] = {"m": 0.0}
    decisions = evaluate_gate_maps(base, cand, evaluators=["m"], max_mde=0.01, n_resamples=500)
    assert decisions[0].status is GateStatus.INCONCLUSIVE
    md = format_gate_markdown(decisions)
    assert "INCONCLUSIVE" in md
    assert "underpowered" in md


def test_wilson_interval_bounds_and_validation() -> None:
    bounds = wilson_interval(7, 16)
    assert bounds is not None
    lo, hi = bounds
    assert 0.2 < lo < 0.45
    assert 0.6 < hi < 0.75
    assert wilson_interval(0, 0) is None
    with pytest.raises(ValueError):
        wilson_interval(5, 4)


def test_known_winner_position_probe_tracks_both_orders() -> None:
    cases = [Case(id=f"c{i}", input=f"Q{i}") for i in range(6)]
    candidates = [f"[GOOD] pass answer {i}" for i in range(6)]
    baselines = [f"[BAD] fail answer {i}" for i in range(6)]

    good = run_position_bias_probe(
        PairwiseJudgeEvaluator(_ContentJudge()),
        cases,
        candidates,
        baselines,
        known_winners=["A"] * 6,
        n_bootstrap=200,
    )
    assert good.n_known_winner_pairs == 6
    assert good.accuracy == 1.0
    assert good.forward_accuracy == 1.0
    assert good.reverse_accuracy == 1.0
    assert good.accuracy_ci_low is not None and good.accuracy_ci_high == 1.0
    assert good.n_ties == 0
    assert good.flip_rate == 0.0
    assert good.flagged is False

    # Always-A judge: correct in forward order, wrong in reverse order -> strict acc = 0.
    biased = run_position_bias_probe(
        PairwiseJudgeEvaluator(_AlwaysAJudge()),
        cases,
        candidates,
        baselines,
        known_winners=["A"] * 6,
        n_bootstrap=200,
    )
    assert biased.forward_accuracy == 1.0
    assert biased.reverse_accuracy == 0.0
    assert biased.accuracy == 0.0
    assert biased.mean_order_accuracy == 0.5
    assert biased.flip_rate == 1.0
    assert biased.flagged is True

    # Known winner B (baseline is the pass answer in forward orientation).
    flipped_known = run_position_bias_probe(
        PairwiseJudgeEvaluator(_ContentJudge()),
        cases,
        baselines,  # candidate contains [BAD]
        candidates,  # baseline contains [GOOD]
        known_winners=["B"] * 6,
        n_bootstrap=200,
    )
    assert flipped_known.accuracy == 1.0

    ties = run_position_bias_probe(
        PairwiseJudgeEvaluator(_AllTieJudge()),
        cases,
        candidates,
        baselines,
        known_winners=["A"] * 6,
        n_bootstrap=200,
    )
    assert ties.n_ties == 6
    assert ties.accuracy == 0.0
    assert ties.flip_rate == 0.0
    assert ties.flagged is True


def test_known_winner_probe_rejects_mismatched_lengths_and_bad_winner() -> None:
    cases = [Case(id="c1", input="Q")]
    judge = PairwiseJudgeEvaluator(_ContentJudge())
    with pytest.raises(ValueError):
        run_position_bias_probe(judge, cases, ["a"], ["b"], known_winners=["A", "B"])
    with pytest.raises(ValueError):
        run_position_bias_probe(judge, cases, ["a"], ["b"], known_winners=["C"])


def test_self_preference_has_bootstrap_ci_and_no_evidence_wording() -> None:
    cases = [Case(id=f"c{i}", input=f"Q{i}") for i in range(6)]
    judge = PairwiseJudgeEvaluator(_ContentJudge())
    # Equivalent outputs: all ties, win rate 0.5, delta 0, CI includes 0, not flagged.
    res = run_self_preference_probe(
        judge,
        cases,
        ["same answer"] * 6,
        ["same answer"] * 6,
        n_bootstrap=200,
    )
    assert res.self_win_rate == 0.5
    assert res.self_preference_delta == 0.0
    assert res.delta_ci_low is not None and res.delta_ci_high is not None
    assert res.delta_ci_low <= 0.0 <= res.delta_ci_high
    assert res.flagged is False
    assert "no evidence" in res.note.lower()
    assert "not proof of absence" in res.note.lower()

    # True self-preference: self output always good, peer always bad.
    res2 = run_self_preference_probe(
        judge,
        cases,
        ["[GOOD] self"] * 6,
        ["[BAD] peer"] * 6,
        n_bootstrap=200,
    )
    assert res2.self_win_rate == 1.0
    assert res2.self_preference_delta == 0.5
    assert res2.flagged is True


def test_cross_self_preference_reports_cis_and_caveat() -> None:
    cases = [Case(id=f"c{i}", input=f"Q{i}") for i in range(4)]
    judge_a = PairwiseJudgeEvaluator(_ModelLoyalJudge("model-a", "[A-OWN]"))
    judge_b = PairwiseJudgeEvaluator(_ModelLoyalJudge("model-b", "[B-OWN]"))
    res = run_cross_self_preference_probe(
        judge_a,
        judge_b,
        cases,
        ["[A-OWN] answer"] * 4,
        ["[B-OWN] answer"] * 4,
        ["pass"] * 4,
        ["pass"] * 4,
        n_bootstrap=200,
    )
    assert res.n_pairs == 4
    assert res.judge_a_self_preference_delta == pytest.approx(0.5)
    assert res.judge_b_self_preference_delta == pytest.approx(0.5)
    assert res.mean_delta == 0.5
    assert res.flagged is True
    assert res.mean_delta_ci_low is not None and res.mean_delta_ci_high is not None
    assert res.judge_a_delta_ci_low is not None
    assert "shared-family bias" in res.note.lower()

    # No self-preference: each judge picks the better content regardless of model.
    content_a = PairwiseJudgeEvaluator(_ContentJudge())
    content_b = PairwiseJudgeEvaluator(_ContentJudge())
    neutral = run_cross_self_preference_probe(
        content_a,
        content_b,
        cases,
        ["[GOOD] a"] * 4,
        ["[BAD] b"] * 4,
        ["pass"] * 4,
        ["pass"] * 4,
        n_bootstrap=200,
    )
    assert neutral.judge_a_self_preference_delta == pytest.approx(0.5)
    assert neutral.judge_b_self_preference_delta == pytest.approx(-0.5)
    assert neutral.mean_delta == 0.0
    assert neutral.flagged is False


def test_report_and_markdown_include_known_winner_and_provenance_fields() -> None:
    cases = [Case(id=f"c{i}", input=f"Q{i}") for i in range(4)]
    pos = run_position_bias_probe(
        PairwiseJudgeEvaluator(_ContentJudge()),
        cases,
        ["[GOOD] a"] * 4,
        ["[BAD] b"] * 4,
        known_winners=["A"] * 4,
        n_bootstrap=100,
    )
    verb = run_verbosity_bias_probe(
        RubricJudgeEvaluator(_RubricJudge()),
        cases,
        ["[GOOD]"] * 4,
        ["[GOOD] and a very long trailing clause " * 10] * 4,
    )
    agreement = compute_agreement(
        ["pass", "fail", "pass", "fail"], ["pass", "fail", "pass", "pass"]
    )
    report = build_judge_report(
        judge_config_hash="cfg",
        dataset_id="cal",
        agreement=agreement,
        position=pos,
        verbosity=verb,
        model="fake/model",
        label_provenance="proxy (llm-proxy-v1, not human)",
    )
    assert report.position_accuracy == 1.0
    assert report.position_known_winner_pairs == 4
    assert report.label_provenance is not None and "not human" in report.label_provenance
    assert report.model == "fake/model"
    md = format_judge_comparison_markdown(
        [{"name": "judge-x", "n_items": 4, **report.model_dump()}]
    )
    assert "Label provenance" in md
    assert "Position acc" in md
    assert "1.000" in md
    assert "proxy" in md
