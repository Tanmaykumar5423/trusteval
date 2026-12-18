"""Mocked LiteLLM adapter tests and API error-path tests (no network calls)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from trusteval import (
    CallableAdapter,
    Case,
    LiteLLMAdapter,
    ResponseCache,
    TargetResponse,
)
from trusteval.adapters import call_with_retry


class _RateLimitError(Exception):
    status_code = 429


def test_litellm_adapter_retries_caches_and_reads_usage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import litellm

    calls: list[dict[str, Any]] = []

    async def fake_acompletion(**kwargs: Any) -> Any:
        calls.append(kwargs)
        if len(calls) == 1:
            raise _RateLimitError("429 Too Many Requests")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="200 is the default."))],
            usage=SimpleNamespace(prompt_tokens=11, completion_tokens=5),
            _hidden_params={"response_cost": 0.0025},
        )

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    cache = ResponseCache(tmp_path / "cache.db")
    try:
        adapter = LiteLLMAdapter(
            "mock/model",
            system_prompt="Be concise.",
            max_tokens=64,
            cache=cache,
            max_retries=1,
        )
        case = Case(id="c1", input="What is FastAPI's default status code?")
        first = asyncio.run(adapter.generate(case))
        assert first.output == "200 is the default."
        assert first.tokens_in == 11
        assert first.tokens_out == 5
        assert first.cost_usd == pytest.approx(0.0025)
        assert first.cached is False
        assert len(calls) == 2
        assert calls[0]["drop_params"] is True
        assert calls[0]["max_tokens"] == 64
        assert calls[0]["messages"][0] == {"role": "system", "content": "Be concise."}

        second = asyncio.run(adapter.generate(case))
        assert second.cached is True
        assert second.output == "200 is the default."
        assert second.cost_usd == 0.0
        assert len(calls) == 2
    finally:
        cache.close()


def test_callable_adapter_async_cache_and_non_retryable(tmp_path: Path) -> None:
    attempts = {"n": 0}

    async def async_target(case: Case) -> TargetResponse:
        attempts["n"] += 1
        return TargetResponse(output=f"answer:{case.input}", latency_ms=1.0, tokens_in=2)

    cache = ResponseCache(tmp_path / "c.db")
    try:
        adapter = CallableAdapter(async_target, model_id="async-target", cache=cache)
        case = Case(id="c1", input="hi")
        first = asyncio.run(adapter.generate(case))
        assert first.output == "answer:hi"
        second = asyncio.run(adapter.generate(case))
        assert second.cached is True
        assert attempts["n"] == 1
    finally:
        cache.close()

    with pytest.raises(ValueError):
        CallableAdapter(lambda c: "x", cache=cache)

    retry_counts = {"n": 0}

    def always_bad(case: Case) -> str:
        retry_counts["n"] += 1
        raise ValueError("bad request, not retryable")

    bad_adapter = CallableAdapter(always_bad, max_retries=3, retry_delay_s=0.001)
    with pytest.raises(ValueError):
        asyncio.run(bad_adapter.generate(Case(id="c2", input="hi")))
    assert retry_counts["n"] == 1


def test_call_with_retry_exhaustion_and_success() -> None:
    attempts = {"n": 0}

    async def flaky() -> TargetResponse:
        attempts["n"] += 1
        if attempts["n"] < 2:
            raise TimeoutError("slow")
        return TargetResponse(output="ok", latency_ms=0.5)

    resp = asyncio.run(call_with_retry(flaky, max_retries=2, base_delay_s=0.001))
    assert resp.output == "ok"
    assert attempts["n"] == 2

    async def always_timeout() -> TargetResponse:
        raise TimeoutError("slow")

    with pytest.raises(TimeoutError):
        asyncio.run(call_with_retry(always_timeout, max_retries=1, base_delay_s=0.001))


def test_fastapi_error_paths_and_empty_judge_reports(tmp_path: Path) -> None:
    fastapi_testclient = pytest.importorskip("fastapi.testclient")
    from trusteval.api import create_app

    db_path = tmp_path / "empty.db"
    client = fastapi_testclient.TestClient(create_app(db_path))
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/runs").json() == []
    assert client.get("/runs/missing").status_code == 404
    assert client.get("/runs/missing/scores").status_code == 404
    missing_pair = client.get(
        "/compare",
        params={"baseline": "a", "candidate": "b", "evaluator": "exact_match"},
    )
    assert missing_pair.status_code == 404
    assert client.get("/judge-reports").json() == []
    with db_path.open("rb") as fh:
        assert fh.read(16) == b"SQLite format 3\x00"


def test_dataset_validation_errors(tmp_path: Path) -> None:
    from trusteval.dataset import load_dataset

    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_dataset(empty)

    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"id": "c1", "input": "   "}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_dataset(bad)

    dup = tmp_path / "dup.jsonl"
    dup.write_text(
        json.dumps({"id": "c1", "input": "Q", "reference": "A"})
        + "\n"
        + json.dumps({"id": "c1", "input": "Q2", "reference": "A2"})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_dataset(dup)

    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "missing.jsonl")
