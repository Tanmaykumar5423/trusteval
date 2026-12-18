"""Structured LLM rubric judge with pinned prompt versions and cassette support (ADR 0003)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, Field, ValidationError

from trusteval.cache import CachedResponse, ResponseCache, make_cache_key
from trusteval.evaluators.base import BaseEvaluator
from trusteval.models import Case, Score, ScoreStatus, Trace
from trusteval.prompts import get_judge_prompt


class JudgeOutputSchema(BaseModel):
    """Validated JSON schema expected from the rubric judge LLM."""

    score: float = Field(..., ge=1.0, le=5.0)
    label: str = Field(..., min_length=1)
    rationale: str = Field(..., min_length=1)


@dataclass
class JudgeRawResponse:
    """Raw completion returned by a JudgeClient."""

    text: str
    cost_usd: float = 0.0
    latency_ms: float = 0.0


class JudgeClient(Protocol):
    """Protocol for calling a judge model (live LiteLLM or mock/cassette)."""

    model: str

    def complete(self, prompt: str) -> JudgeRawResponse: ...


class LiteLLMJudgeClient:
    """Synchronous LiteLLM client requesting JSON-object responses."""

    def __init__(self, model: str, *, temperature: float = 0.0) -> None:
        self.model = model
        self.temperature = temperature

    def complete(self, prompt: str) -> JudgeRawResponse:
        import os

        os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        import litellm

        litellm.drop_params = True
        t0 = time.perf_counter()
        resp = litellm.completion(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            response_format={"type": "json_object"},
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        text = resp.choices[0].message.content or ""
        cost_usd = float(resp._hidden_params.get("response_cost", 0.0) or 0.0)
        return JudgeRawResponse(text=text, cost_usd=cost_usd, latency_ms=latency_ms)


class CachingJudgeClient:
    """Wraps any JudgeClient with a content-addressed SQLite cache (0 repeat calls)."""

    def __init__(self, client: JudgeClient, cache_path: str | Path = "data/judge_cache.db") -> None:
        self.client = client
        self.model = client.model
        self._cache = ResponseCache(cache_path)

    def complete(self, prompt: str) -> JudgeRawResponse:
        key = make_cache_key(model=self.model, prompt=prompt, input_text="", params={})
        hit = self._cache.get(key)
        if hit is not None:
            return JudgeRawResponse(text=hit.output, cost_usd=0.0, latency_ms=0.0)
        resp = self.client.complete(prompt)
        self._cache.put(
            key,
            model=self.model,
            value=CachedResponse(
                output=resp.text,
                tokens_in=0,
                tokens_out=0,
                cost_usd=resp.cost_usd,
            ),
        )
        return resp

    def close(self) -> None:
        self._cache.close()


class CassetteJudgeClient:
    """Deterministic mock/cassette judge client for offline tests and CI."""

    def __init__(self, responses: list[str], *, model: str = "mock-judge") -> None:
        self.model = model
        self._responses = list(responses)
        self.calls: int = 0

    def complete(self, prompt: str) -> JudgeRawResponse:
        if not self._responses:
            raise RuntimeError("CassetteJudgeClient exhausted all recorded responses")
        self.calls += 1
        return JudgeRawResponse(text=self._responses.pop(0), cost_usd=0.001, latency_ms=1.0)


class RubricJudgeEvaluator(BaseEvaluator):
    """LLM rubric judge with pinned prompt versions, schema validation, and raw logging."""

    name = "rubric_judge"
    version = "v1"

    def __init__(
        self,
        client: JudgeClient,
        *,
        rubric_prompt: str | None = None,
        prompt_version: str = "v1",
        max_parse_retries: int = 2,
    ) -> None:
        self.client = client
        tmpl = get_judge_prompt("rubric", prompt_version)
        self.rubric_prompt = rubric_prompt or tmpl.template
        self.version = f"{prompt_version}:{tmpl.content_hash}"
        self.max_parse_retries = max_parse_retries

    def evaluate(self, case: Case, output: str, trace: Trace | None = None) -> Score:
        prompt = self.rubric_prompt.format(
            input=case.input,
            reference=case.reference or "(none)",
            output=output,
        )
        total_cost = 0.0
        total_latency = 0.0
        last_raw_text = ""
        last_error = ""

        for attempt in range(self.max_parse_retries + 1):
            raw_resp = self.client.complete(
                prompt
                if attempt == 0
                else f"{prompt}\nInvalid JSON ({last_error}). Return valid JSON only."
            )
            total_cost += raw_resp.cost_usd
            total_latency += raw_resp.latency_ms
            last_raw_text = raw_resp.text
            try:
                data: Any = json.loads(raw_resp.text)
                parsed = JudgeOutputSchema.model_validate(data)
                return Score(
                    evaluator=self.name,
                    evaluator_version=self.version,
                    value=parsed.score,
                    label=parsed.label,
                    status=ScoreStatus.OK,
                    rationale=parsed.rationale,
                    judge_model=self.client.model,
                    cost_usd=total_cost,
                    latency_ms=total_latency,
                    raw_json={"raw_text": raw_resp.text, "parsed": data, "attempts": attempt + 1},
                )
            except (json.JSONDecodeError, ValidationError) as exc:
                last_error = str(exc)

        return Score(
            evaluator=self.name,
            evaluator_version=self.version,
            value=None,
            label="failed",
            status=ScoreStatus.FAILED,
            rationale=(
                f"Judge output failed validation after "
                f"{self.max_parse_retries + 1} attempts: {last_error}"
            ),
            judge_model=self.client.model,
            cost_usd=total_cost,
            latency_ms=total_latency,
            raw_json={"raw_text": last_raw_text, "error": last_error},
        )
