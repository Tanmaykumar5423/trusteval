"""Hello-world tests for core models and evaluator protocol."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from trusteval import BaseEvaluator, Case, Evaluator, Score, ScoreStatus, Trace


class ExactMatchExample(BaseEvaluator):
    name = "exact_match"
    version = "0.1.0"

    def evaluate(
        self,
        case: Case,
        output: str,
        trace: Trace | None = None,
    ) -> Score:
        matched = case.reference is not None and output.strip() == case.reference.strip()
        return Score(
            evaluator=self.name,
            evaluator_version=self.version,
            value=1.0 if matched else 0.0,
            label="pass" if matched else "fail",
            status=ScoreStatus.OK,
        )


def test_case_rejects_blank_input() -> None:
    with pytest.raises(ValidationError):
        Case(id="c1", input="   ")


def test_evaluator_protocol_and_score() -> None:
    evaluator = ExactMatchExample()
    assert isinstance(evaluator, Evaluator)

    case = Case(id="c1", input="Capital of France?", reference="Paris")
    score = evaluator.evaluate(case, "Paris")
    assert score.value == 1.0
    assert score.label == "pass"
    assert score.status == ScoreStatus.OK
