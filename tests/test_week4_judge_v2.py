"""Week 4 tests: pairwise position swap, prompt versioning, dry-run cost, and fault injection."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from trusteval import (
    CallableAdapter,
    Case,
    CassetteJudgeClient,
    PairwiseJudgeEvaluator,
    RubricJudgeEvaluator,
    ScoreStatus,
    estimate_run_cost,
    get_judge_prompt,
    load_dataset,
)


def test_pairwise_judge_position_swap_and_flip() -> None:
    case = Case(id="c1", input="Summarize X", reference="Baseline summary")

    # Consistent win: fwd=A (candidate), rev=B (candidate in swapped order)
    client_win = CassetteJudgeClient(
        [
            json.dumps({"winner": "A", "rationale": "Candidate is clearer."}),
            json.dumps({"winner": "B", "rationale": "Second (candidate) is clearer."}),
        ]
    )
    ev = PairwiseJudgeEvaluator(client_win)
    score_win = ev.evaluate(case, "Candidate summary")
    assert score_win.status == ScoreStatus.OK
    assert score_win.value == 1.0
    assert score_win.label == "win"
    assert score_win.raw_json is not None and score_win.raw_json["position_flipped"] is False

    # Position flip: judge always picks A regardless of content
    client_flip = CassetteJudgeClient(
        [
            json.dumps({"winner": "A", "rationale": "First looks better."}),
            json.dumps({"winner": "A", "rationale": "First looks better."}),
        ]
    )
    score_flip = PairwiseJudgeEvaluator(client_flip).evaluate(case, "Candidate summary")
    assert score_flip.value == 0.5
    assert score_flip.label == "tie_flipped"
    assert score_flip.raw_json is not None and score_flip.raw_json["position_flipped"] is True


def test_prompt_version_pinned_in_evaluator_version() -> None:
    tmpl = get_judge_prompt("rubric", "v1")
    judge = RubricJudgeEvaluator(CassetteJudgeClient([]), prompt_version="v1")
    assert judge.version == f"v1:{tmpl.content_hash}"


def test_dry_run_cost_estimate(tmp_path: Path) -> None:
    ds = tmp_path / "ds.jsonl"
    ds.write_text(
        "\n".join(
            json.dumps({"id": f"c{i}", "input": "Explain FastAPI Depends()."}) for i in range(10)
        )
        + "\n",
        encoding="utf-8",
    )
    loaded = load_dataset(ds)
    est = estimate_run_cost(
        loaded, model="gpt-4o-mini", evaluators=["exact_match", "pairwise_judge"]
    )
    assert est.cases_count == 10
    assert est.est_total_cost_usd > 0.0


def test_fault_injection_timeout_exhaustion() -> None:
    def _always_timeout(case: Case) -> str:
        raise TimeoutError("Simulated request timeout")

    adapter = CallableAdapter(_always_timeout, max_retries=2, retry_delay_s=0.001)
    with pytest.raises(TimeoutError):
        asyncio.run(adapter.generate(Case(id="c1", input="hi")))
