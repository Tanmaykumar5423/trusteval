"""Week 6 tests: injected-bias judge probes and judge-reliability report."""

from __future__ import annotations

import json
from pathlib import Path

from trusteval import (
    Case,
    PairwiseJudgeEvaluator,
    RubricJudgeEvaluator,
    SQLiteStore,
    build_judge_report,
    compute_agreement,
    format_judge_comparison_markdown,
    run_position_bias_probe,
    run_self_preference_probe,
    run_verbosity_bias_probe,
)
from trusteval.evaluators.judge import JudgeRawResponse


class _PositionBiasedJudge:
    model = "fake-position-biased"

    def complete(self, prompt: str) -> JudgeRawResponse:
        return JudgeRawResponse(text=json.dumps({"winner": "A", "rationale": "Always pick A."}))


class _VerbosityBiasedJudge:
    model = "fake-verbosity-biased"

    def complete(self, prompt: str) -> JudgeRawResponse:
        # Longer prompts (longer candidate outputs) get higher scores
        score = 5 if len(prompt) > 220 else 2
        return JudgeRawResponse(
            text=json.dumps(
                {"score": score, "label": "pass" if score >= 4 else "fail", "rationale": "Len"}
            )
        )


class _SelfPreferringJudge:
    model = "fake-self-biased"

    def complete(self, prompt: str) -> JudgeRawResponse:
        # Prefers whichever slot contains the "[SELF]" stylistic marker
        a_section = prompt.split("Response B:")[0]
        winner = "A" if "[SELF]" in a_section else "B"
        return JudgeRawResponse(
            text=json.dumps({"winner": winner, "rationale": "Style preference"})
        )


def test_position_bias_probe_flags_biased_judge() -> None:
    cases = [Case(id=f"c{i}", input=f"Q{i}") for i in range(4)]
    judge = PairwiseJudgeEvaluator(_PositionBiasedJudge())
    res = run_position_bias_probe(judge, cases, ["cand"] * 4, ["base"] * 4)
    assert res.n_pairs == 4
    assert res.flip_rate == 1.0
    assert res.flagged is True


def test_verbosity_bias_probe_flags_length_bias() -> None:
    cases = [Case(id=f"c{i}", input=f"Q{i}") for i in range(4)]
    judge = RubricJudgeEvaluator(_VerbosityBiasedJudge())
    concise = ["Paris."] * 4
    verbose = ["Paris is the capital city of France, known globally for its landmarks. " * 3] * 4
    res = run_verbosity_bias_probe(judge, cases, concise, verbose)
    assert res.n_pairs == 4
    assert res.verbose_win_rate == 1.0
    assert res.mean_score_delta > 0.3
    assert res.flagged is True


def test_self_preference_probe_flags_self_bias() -> None:
    cases = [Case(id=f"c{i}", input=f"Q{i}") for i in range(4)]
    judge = PairwiseJudgeEvaluator(_SelfPreferringJudge())
    res = run_self_preference_probe(judge, cases, ["[SELF] answer"] * 4, ["peer answer"] * 4)
    assert res.self_win_rate == 1.0
    assert res.self_preference_delta == 0.5
    assert res.flagged is True


def test_judge_report_and_sqlite_persistence(tmp_path: Path) -> None:
    agreement = compute_agreement(
        ["pass", "fail", "pass", "pass"], ["pass", "fail", "pass", "fail"]
    )
    pos = run_position_bias_probe(
        PairwiseJudgeEvaluator(_PositionBiasedJudge()), [Case(id="1", input="Q")], ["a"], ["b"]
    )
    verb = run_verbosity_bias_probe(
        RubricJudgeEvaluator(_VerbosityBiasedJudge()),
        [Case(id="1", input="Q")],
        ["short"],
        ["long " * 40],
    )
    sp = run_self_preference_probe(
        PairwiseJudgeEvaluator(_SelfPreferringJudge()),
        [Case(id="1", input="Q")],
        ["[SELF]"],
        ["peer"],
    )

    report = build_judge_report(
        judge_config_hash="cfg-1",
        dataset_id="cal-300",
        agreement=agreement,
        position=pos,
        verbosity=verb,
        self_pref=sp,
    )
    md = format_judge_comparison_markdown(
        [{"name": "judge-v1", "n_items": 4, **report.model_dump()}]
    )
    assert "Judge Reliability Comparison Report" in md

    store = SQLiteStore(tmp_path / "rep.db")
    try:
        store.save_judge_report("rep-1", report)
        count = store._conn.execute("SELECT COUNT(*) FROM judge_reports").fetchone()[0]
        assert count == 1
    finally:
        store.close()
