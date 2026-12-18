"""Deterministic evaluators: exact match, regex, JSON-schema validity, and token F1."""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from trusteval.evaluators.base import BaseEvaluator
from trusteval.models import Case, Score, ScoreStatus, Trace


class ExactMatchEvaluator(BaseEvaluator):
    """Checks whether normalized output matches case.reference."""

    name = "exact_match"
    version = "0.1.0"

    def __init__(self, *, case_sensitive: bool = False) -> None:
        self.case_sensitive = case_sensitive

    def evaluate(self, case: Case, output: str, trace: Trace | None = None) -> Score:
        if case.reference is None:
            return Score(
                evaluator=self.name,
                evaluator_version=self.version,
                status=ScoreStatus.SKIPPED,
                rationale="No reference provided",
            )
        lhs = output.strip() if self.case_sensitive else output.strip().lower()
        rhs = case.reference.strip() if self.case_sensitive else case.reference.strip().lower()
        matched = lhs == rhs
        return Score(
            evaluator=self.name,
            evaluator_version=self.version,
            value=1.0 if matched else 0.0,
            label="pass" if matched else "fail",
        )


class RegexEvaluator(BaseEvaluator):
    """Matches output against `case.metadata['pattern']` or a default pattern."""

    name = "regex"
    version = "0.1.0"

    def __init__(self, pattern: str | None = None) -> None:
        self.pattern = pattern

    def evaluate(self, case: Case, output: str, trace: Trace | None = None) -> Score:
        pat = self.pattern or case.metadata.get("pattern") or case.reference
        if not isinstance(pat, str) or not pat:
            return Score(
                evaluator=self.name,
                evaluator_version=self.version,
                status=ScoreStatus.SKIPPED,
                rationale="No regex pattern provided",
            )
        matched = re.search(pat, output) is not None
        return Score(
            evaluator=self.name,
            evaluator_version=self.version,
            value=1.0 if matched else 0.0,
            label="pass" if matched else "fail",
        )


class JsonSchemaValidityEvaluator(BaseEvaluator):
    """Validates that output is valid JSON and satisfies optional required keys/types."""

    name = "json_schema"
    version = "0.1.0"

    def evaluate(self, case: Case, output: str, trace: Trace | None = None) -> Score:
        try:
            parsed: Any = json.loads(output)
        except json.JSONDecodeError as exc:
            return Score(
                evaluator=self.name,
                evaluator_version=self.version,
                value=0.0,
                label="fail",
                rationale=f"Invalid JSON: {exc.msg}",
            )

        schema = case.metadata.get("json_schema")
        if isinstance(schema, dict):
            expected_type = schema.get("type")
            if expected_type == "object" and not isinstance(parsed, dict):
                return Score(
                    evaluator=self.name,
                    evaluator_version=self.version,
                    value=0.0,
                    label="fail",
                    rationale="Expected JSON object",
                )
            required = schema.get("required", [])
            if isinstance(parsed, dict) and isinstance(required, list):
                missing = [k for k in required if k not in parsed]
                if missing:
                    return Score(
                        evaluator=self.name,
                        evaluator_version=self.version,
                        value=0.0,
                        label="fail",
                        rationale=f"Missing required keys: {missing}",
                    )

        return Score(
            evaluator=self.name,
            evaluator_version=self.version,
            value=1.0,
            label="pass",
        )


class TokenF1Evaluator(BaseEvaluator):
    """Computes whitespace/punctuation-normalized token F1 against case.reference."""

    name = "token_f1"
    version = "0.1.0"

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"\w+", text.lower())

    def evaluate(self, case: Case, output: str, trace: Trace | None = None) -> Score:
        if case.reference is None:
            return Score(
                evaluator=self.name,
                evaluator_version=self.version,
                status=ScoreStatus.SKIPPED,
                rationale="No reference provided",
            )
        pred_tokens = self._tokenize(output)
        ref_tokens = self._tokenize(case.reference)
        if not pred_tokens and not ref_tokens:
            f1 = 1.0
        elif not pred_tokens or not ref_tokens:
            f1 = 0.0
        else:
            common = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
            if common == 0:
                f1 = 0.0
            else:
                precision = common / len(pred_tokens)
                recall = common / len(ref_tokens)
                f1 = 2 * precision * recall / (precision + recall)
        return Score(
            evaluator=self.name,
            evaluator_version=self.version,
            value=round(f1, 6),
            label="pass" if f1 >= 0.5 else "fail",
        )


BUILTIN_EVALUATORS: dict[str, type[BaseEvaluator]] = {
    "exact_match": ExactMatchEvaluator,
    "regex": RegexEvaluator,
    "json_schema": JsonSchemaValidityEvaluator,
    "token_f1": TokenF1Evaluator,
}
