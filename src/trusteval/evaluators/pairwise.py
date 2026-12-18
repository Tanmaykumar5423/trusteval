"""Position-swapped pairwise LLM judge (ADR 0003)."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from trusteval.evaluators.base import BaseEvaluator
from trusteval.evaluators.judge import JudgeClient
from trusteval.models import Case, Score, ScoreStatus, Trace
from trusteval.prompts import get_judge_prompt


class PairwiseSchema(BaseModel):
    """Validated JSON schema for a single pairwise comparison."""

    winner: Literal["A", "B", "tie"]
    rationale: str = Field(..., min_length=1)


class PairwiseJudgeEvaluator(BaseEvaluator):
    """Compares candidate `output` against `baseline` in both (A, B) and (B, A) orders."""

    name = "pairwise_judge"
    version = "v1"

    def __init__(
        self,
        client: JudgeClient,
        *,
        prompt_version: str = "v1",
        max_parse_retries: int = 1,
    ) -> None:
        self.client = client
        self.prompt_template = get_judge_prompt("pairwise", prompt_version)
        self.version = f"{prompt_version}:{self.prompt_template.content_hash}"
        self.max_parse_retries = max_parse_retries

    def _call_once(
        self, prompt: str
    ) -> tuple[PairwiseSchema | None, str, float, float, str | None]:
        total_cost = 0.0
        total_latency = 0.0
        last_text = ""
        last_err: str | None = None
        for attempt in range(self.max_parse_retries + 1):
            p = (
                prompt
                if attempt == 0
                else f"{prompt}\nInvalid JSON ({last_err}). Return JSON only."
            )
            resp = self.client.complete(p)
            total_cost += resp.cost_usd
            total_latency += resp.latency_ms
            last_text = resp.text
            try:
                parsed = PairwiseSchema.model_validate(json.loads(resp.text))
                return parsed, last_text, total_cost, total_latency, None
            except (json.JSONDecodeError, ValidationError) as exc:
                last_err = str(exc)
        return None, last_text, total_cost, total_latency, last_err

    def evaluate(self, case: Case, output: str, trace: Trace | None = None) -> Score:
        baseline = case.metadata.get("baseline_output") or case.reference
        if not isinstance(baseline, str) or not baseline.strip():
            return Score(
                evaluator=self.name,
                evaluator_version=self.version,
                status=ScoreStatus.SKIPPED,
                rationale="No baseline_output or reference to compare against",
            )

        # Forward order: A = candidate (output), B = baseline
        p_fwd = self.prompt_template.template.format(
            input=case.input,
            reference=case.reference or "(none)",
            output_a=output,
            output_b=baseline,
        )
        # Swapped order: A = baseline, B = candidate (output)
        p_rev = self.prompt_template.template.format(
            input=case.input,
            reference=case.reference or "(none)",
            output_a=baseline,
            output_b=output,
        )

        res_fwd, raw_fwd, cost_fwd, lat_fwd, err_fwd = self._call_once(p_fwd)
        res_rev, raw_rev, cost_rev, lat_rev, err_rev = self._call_once(p_rev)
        total_cost = cost_fwd + cost_rev
        total_lat = lat_fwd + lat_rev

        if res_fwd is None or res_rev is None:
            return Score(
                evaluator=self.name,
                evaluator_version=self.version,
                value=None,
                label="failed",
                status=ScoreStatus.FAILED,
                rationale=f"Pairwise parse failed (fwd={err_fwd}, rev={err_rev})",
                judge_model=self.client.model,
                cost_usd=total_cost,
                latency_ms=total_lat,
                raw_json={"forward": raw_fwd, "reverse": raw_rev},
            )

        # Map reverse winner back to candidate ("A" in fwd) vs baseline ("B" in fwd)
        rev_mapped = {"A": "B", "B": "A", "tie": "tie"}[res_rev.winner]
        flipped = res_fwd.winner != rev_mapped

        if flipped or res_fwd.winner == "tie":
            value = 0.5
            label = "tie_flipped" if flipped else "tie"
        elif res_fwd.winner == "A":
            value = 1.0
            label = "win"
        else:
            value = 0.0
            label = "loss"

        raw_payload: dict[str, Any] = {
            "forward": {"winner": res_fwd.winner, "rationale": res_fwd.rationale, "raw": raw_fwd},
            "reverse": {"winner": res_rev.winner, "rationale": res_rev.rationale, "raw": raw_rev},
            "position_flipped": flipped,
        }
        return Score(
            evaluator=self.name,
            evaluator_version=self.version,
            value=value,
            label=label,
            status=ScoreStatus.OK,
            rationale=f"fwd={res_fwd.winner}, rev={res_rev.winner} (flipped={flipped})",
            judge_model=self.client.model,
            cost_usd=total_cost,
            latency_ms=total_lat,
            raw_json=raw_payload,
        )
