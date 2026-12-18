"""Reliability v2 tests: dropped judge failures, fail-class metrics, cross self-preference,
CI-friendly exported-file gating, Holm correction, and INCONCLUSIVE handling."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from trusteval import (
    Case,
    CassetteJudgeClient,
    PairwiseJudgeEvaluator,
    RubricJudgeEvaluator,
    ScoreStatus,
    build_judge_report,
    compute_agreement,
    fail_class_metrics,
    format_judge_comparison_markdown,
    holm_adjust,
    run_cross_self_preference_probe,
    run_position_bias_probe,
    run_verbosity_bias_probe,
)
from trusteval.evaluators.judge import JudgeRawResponse
from trusteval.gate import (
    GateStatus,
    evaluate_gate_files,
    evaluate_gate_maps,
    exported_run_score_map,
    format_gate_markdown,
    load_exported_run,
)


def test_dropped_failures_are_not_counted_as_fail_predictions() -> None:
    human = ["pass", "fail", "pass", "fail", "fail"]
    judge = ["pass", "pass", "pass", "fail", "pass"]
    summary = compute_agreement(
        human,
        judge,
        labels=["pass", "fail"],
        n_dropped=3,
        parse_failure_rate=3 / 8,
        n_bootstrap=40,
        seed=3,
    )
    assert summary.n_items == 5
    assert summary.n_dropped == 3
    assert summary.failure_rate == pytest.approx(3 / 8)
    assert summary.fail_prevalence == pytest.approx(3 / 5)
    assert summary.judge_fail_rate == pytest.approx(1 / 5)
    assert summary.fail_precision == pytest.approx(1.0)
    assert summary.fail_recall == pytest.approx(1 / 3)
    assert summary.fail_f1 == pytest.approx(0.5)
    assert summary.kappa_ci is not None and summary.kappa_ci[0] <= summary.kappa_ci[1]
    assert summary.spearman_ci is None

    metrics = fail_class_metrics([], [])
    assert metrics["prevalence"] is None
    assert metrics["precision"] is None


def test_invalid_judge_output_is_failed_never_fail_label() -> None:
    client = CassetteJudgeClient(["not json at all", "still not json"])
    judge = RubricJudgeEvaluator(client, max_parse_retries=1)
    score = judge.evaluate(Case(id="c1", input="Q", reference="R"), "candidate")
    assert score.status == ScoreStatus.FAILED
    assert score.value is None
    assert score.label == "failed"


class _ModelLoyalJudge:
    """Picks whichever slot contains the judge's favourite model marker."""

    def __init__(self, model: str, marker: str) -> None:
        self.model = model
        self.marker = marker

    def complete(self, prompt: str) -> JudgeRawResponse:
        a_section, b_section = prompt.split("Response B:", maxsplit=1)
        if self.marker in a_section:
            winner = "A"
        elif self.marker in b_section:
            winner = "B"
        else:
            winner = "tie"
        return JudgeRawResponse(text=json.dumps({"winner": winner, "rationale": "loyal"}))


class _FixedRubricJudge:
    """Valid JSON rubric judge whose score depends on prompt length."""

    model = "fixed-rubric"

    def complete(self, prompt: str) -> JudgeRawResponse:
        score = 5 if len(prompt) > 250 else 3
        return JudgeRawResponse(
            text=json.dumps(
                {
                    "score": score,
                    "label": "pass" if score >= 4 else "fail",
                    "rationale": "Length-based check.",
                }
            )
        )


def test_cross_self_preference_probe_uses_pass_pass_pairs_only() -> None:
    cases = [Case(id=f"c{i}", input=f"Q{i}") for i in range(3)]
    outputs_a = ["[MODEL_A] answer"] * 3
    outputs_b = ["[MODEL_B] answer"] * 3
    labels_a = ["pass", "pass", "fail"]
    labels_b = ["pass", "fail", "pass"]

    judge_a = PairwiseJudgeEvaluator(_ModelLoyalJudge("model-a", "[MODEL_A]"))
    judge_b = PairwiseJudgeEvaluator(_ModelLoyalJudge("model-b", "[MODEL_B]"))
    res = run_cross_self_preference_probe(
        judge_a, judge_b, cases, outputs_a, outputs_b, labels_a, labels_b
    )
    assert res.n_pairs == 1
    assert res.judge_a_self_win_rate == pytest.approx(1.0)
    assert res.judge_b_self_win_rate == pytest.approx(1.0)
    assert res.judge_a_self_preference_delta == pytest.approx(0.5)
    assert res.judge_b_self_preference_delta == pytest.approx(0.5)
    assert res.mean_delta == pytest.approx(0.5)
    assert res.flagged is True

    # Peer-loyal judge B cancels judge A's bias in the mean delta.
    judge_b_peer = PairwiseJudgeEvaluator(_ModelLoyalJudge("model-b", "[MODEL_A]"))
    res2 = run_cross_self_preference_probe(
        judge_a, judge_b_peer, cases, outputs_a, outputs_b, labels_a, labels_b
    )
    assert res2.judge_b_self_preference_delta == pytest.approx(-0.5)
    assert res2.mean_delta == pytest.approx(0.0)
    assert res2.flagged is False

    empty = run_cross_self_preference_probe(
        judge_a,
        judge_b,
        cases,
        outputs_a,
        outputs_b,
        ["fail"] * 3,
        ["pass"] * 3,
    )
    assert empty.n_pairs == 0
    assert empty.flagged is False

    with pytest.raises(ValueError):
        run_cross_self_preference_probe(judge_a, judge_b, cases, outputs_a, outputs_b, ["pass"], [])


def test_judge_report_includes_failure_and_precision_fields() -> None:
    agreement = compute_agreement(
        ["pass", "fail", "pass", "fail"],
        ["pass", "fail", "fail", "fail"],
        n_dropped=2,
        parse_failure_rate=2 / 6,
        n_bootstrap=0,
    )
    case = Case(id="p1", input="Q")
    pos = run_position_bias_probe(
        PairwiseJudgeEvaluator(_ModelLoyalJudge("j", "[X]")), [case], ["a"], ["b"]
    )
    verb = run_verbosity_bias_probe(
        RubricJudgeEvaluator(_FixedRubricJudge()), [case], ["short"], ["long " * 60]
    )
    report = build_judge_report(
        judge_config_hash="cfg",
        dataset_id="cal",
        agreement=agreement,
        position=pos,
        verbosity=verb,
        self_preference_delta=0.25,
        self_pref_n_pairs=7,
    )
    assert report.n_dropped == 2
    assert report.parse_failure_rate == pytest.approx(2 / 6)
    assert report.fail_prevalence == pytest.approx(0.5)
    assert report.fail_precision == pytest.approx(2 / 3)
    assert report.fail_recall == pytest.approx(1.0)
    assert report.self_preference_delta == 0.25
    assert report.self_preference_n_pairs == 7
    md = format_judge_comparison_markdown(
        [
            {
                "name": "judge-x",
                "model": "judge-x",
                "failure_rate": 2 / 6,
                "n_items": 4,
                **report.model_dump(),
            }
        ]
    )
    assert "Parse fail" in md
    assert "Dropped" in md
    assert "Fail P / R" in md


def test_holm_adjust_and_multi_evaluator_gate() -> None:
    assert holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm_adjust([0.5, 0.6]) == pytest.approx([1.0, 1.0])

    base_map: dict[str, dict[str, float]] = {}
    cand_map: dict[str, dict[str, float]] = {}
    for i in range(100):
        base_map[f"c{i}"] = {"big_reg": 1.0, "marg_a": 1.0, "marg_b": 1.0}
        marginal = 0.0 if i < 6 else 1.0
        cand_map[f"c{i}"] = {"big_reg": 0.0, "marg_a": marginal, "marg_b": marginal}
    decisions = evaluate_gate_maps(
        base_map,
        cand_map,
        evaluators=["big_reg", "marg_a", "marg_b"],
        max_mde=0.25,
        n_resamples=2000,
    )
    by_name = {d.evaluator: d for d in decisions}
    assert by_name["big_reg"].status is GateStatus.FAIL
    # Raw p ~= 0.031 for each marginal test. With 3 tests, Holm step-down raises the
    # adjusted p to ~0.063 (above alpha), so the marginal regressions no longer fail.
    assert by_name["marg_a"].comparison.p_value < 0.05
    assert by_name["marg_a"].p_value_adjusted is not None
    assert by_name["marg_a"].p_value_adjusted > 0.05
    assert by_name["marg_a"].status is GateStatus.PASS
    assert by_name["marg_b"].status is GateStatus.PASS
    assert by_name["marg_b"].p_value_adjusted is not None
    assert by_name["marg_b"].p_value_adjusted >= by_name["marg_b"].comparison.p_value

    uncorrected = evaluate_gate_maps(
        base_map,
        cand_map,
        evaluators=["marg_a"],
        correction="none",
        max_mde=0.25,
        n_resamples=2000,
    )
    assert uncorrected[0].p_value_adjusted is None
    assert uncorrected[0].status is GateStatus.FAIL

    with pytest.raises(ValueError):
        evaluate_gate_maps(base_map, cand_map, evaluators=["missing"], n_resamples=50)
    with pytest.raises(ValueError):
        evaluate_gate_maps(
            base_map,
            cand_map,
            evaluators=["marginal"],
            correction="bonferroni",
            n_resamples=50,
        )
    with pytest.raises(ValueError):
        evaluate_gate_maps(base_map, cand_map, evaluators=[], n_resamples=50)


def _write_export(path: Path, values: dict[str, float]) -> None:
    payload = {
        "format": "trusteval.run.v1",
        "cases": {
            case_id: {"exact_match": {"value": value, "status": "ok"}}
            for case_id, value in values.items()
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_inconclusive_when_underpowered_and_threshold_is_configurable(tmp_path: Path) -> None:
    base = {f"c{i}": 1.0 for i in range(6)}
    cand = {f"c{i}": (0.5 if i < 3 else 1.0) for i in range(6)}
    base_map = {k: {"exact_match": v} for k, v in base.items()}
    cand_map = {k: {"exact_match": v} for k, v in cand.items()}
    decisions = evaluate_gate_maps(
        base_map, cand_map, evaluators=["exact_match"], max_mde=0.10, n_resamples=300
    )
    decision = decisions[0]
    assert decision.status is GateStatus.INCONCLUSIVE
    assert decision.inconclusive is True
    assert decision.passed is False
    assert decision.comparison.mde_80 > 0.10
    text = format_gate_markdown(decisions)
    assert "INCONCLUSIVE" in text
    assert "underpowered" in text

    relaxed = evaluate_gate_maps(
        base_map, cand_map, evaluators=["exact_match"], max_mde=2.0, n_resamples=300
    )
    assert relaxed[0].status is GateStatus.PASS

    # File-based gate from exported JSON snapshots (no SQLite required).
    base_file = tmp_path / "base.json"
    cand_file = tmp_path / "cand.json"
    _write_export(base_file, base)
    _write_export(cand_file, cand)
    file_decisions = evaluate_gate_files(
        baseline_file=base_file,
        candidate_file=cand_file,
        evaluators=["exact_match"],
        max_mde=0.10,
        n_resamples=300,
    )
    assert file_decisions[0].status is GateStatus.INCONCLUSIVE
    loaded = load_exported_run(base_file)
    score_map = exported_run_score_map(loaded)
    assert score_map["c0"]["exact_match"] == 1.0
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"not_cases": {}}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_exported_run(bad)
    # Failed scores are excluded from exported maps.
    failed_map = exported_run_score_map(
        {"cases": {"c0": {"exact_match": {"value": 0.0, "status": "failed"}}}}
    )
    assert failed_map == {}
