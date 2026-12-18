"""Week 3 tests: cache, retries, resume, budget cap, plugin registry, and rubric judge."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from trusteval import (
    BaseEvaluator,
    BudgetExceededError,
    CallableAdapter,
    Case,
    CassetteJudgeClient,
    ExactMatchEvaluator,
    ResponseCache,
    RubricJudgeEvaluator,
    RunConfig,
    Score,
    ScoreStatus,
    SQLiteStore,
    TargetResponse,
    Trace,
    get_evaluator,
    load_dataset,
    register_evaluator,
    run_evaluation,
)


class _RateLimitError(Exception):
    status_code = 429


def test_response_cache_hit_and_miss(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path / "cache.db")
    calls = 0

    def _fn(case: Case) -> TargetResponse:
        nonlocal calls
        calls += 1
        return TargetResponse(
            output=f"ans:{case.input}", latency_ms=5.0, tokens_in=10, tokens_out=5, cost_usd=0.01
        )

    adapter = CallableAdapter(_fn, model_id="m1", cache=cache)
    case = Case(id="c1", input="hello")
    r1 = asyncio.run(adapter.generate(case))
    r2 = asyncio.run(adapter.generate(case))
    assert calls == 1
    assert r1.cached is False
    assert r2.cached is True
    assert r2.output == "ans:hello"
    cache.close()


def test_retry_on_429_rate_limit() -> None:
    attempts = 0

    def _flaky(case: Case) -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise _RateLimitError("429 Too Many Requests")
        return "recovered"

    adapter = CallableAdapter(_flaky, retry_delay_s=0.001)
    resp = asyncio.run(adapter.generate(Case(id="c1", input="hi")))
    assert attempts == 3
    assert resp.output == "recovered"


def test_resume_killed_run_skips_completed_cases(tmp_path: Path) -> None:
    ds_file = tmp_path / "ds.jsonl"
    ds_file.write_text(
        "\n".join(
            json.dumps({"id": f"c{i}", "input": f"Q{i}", "reference": f"A{i}"}) for i in range(4)
        )
        + "\n",
        encoding="utf-8",
    )
    loaded = load_dataset(ds_file)
    store = SQLiteStore(tmp_path / "run.db")

    calls_phase1: list[str] = []

    def _fail_on_c2(case: Case) -> str:
        calls_phase1.append(case.id)
        if case.id == "c2":
            raise RuntimeError("Simulated mid-run crash")
        return case.reference or ""

    cfg = RunConfig(
        dataset_path=str(ds_file),
        target="mock",
        model="mock",
        evaluators=["exact_match"],
        concurrency=1,
    )
    with pytest.raises(RuntimeError, match="Simulated mid-run crash"):
        asyncio.run(
            run_evaluation(
                dataset=loaded,
                target=CallableAdapter(_fail_on_c2, max_retries=0),
                evaluators=[ExactMatchEvaluator()],
                config=cfg,
                store=store,
            )
        )

    run_id = store._conn.execute("SELECT id FROM runs").fetchone()[0]
    completed = store.get_completed_case_ids(run_id)
    assert completed == {"c0", "c1"}

    calls_phase2: list[str] = []

    def _succeed(case: Case) -> str:
        calls_phase2.append(case.id)
        return case.reference or ""

    resumed = asyncio.run(
        run_evaluation(
            dataset=loaded,
            target=CallableAdapter(_succeed),
            evaluators=[ExactMatchEvaluator()],
            config=cfg,
            store=store,
            resume_run_id=run_id,
        )
    )
    assert resumed.status == "completed"
    assert set(calls_phase2) == {"c2", "c3"}
    assert store.get_run_summary(run_id)["outputs_count"] == 4
    store.close()


def test_budget_cap_stops_run(tmp_path: Path) -> None:
    ds_file = tmp_path / "ds.jsonl"
    ds_file.write_text(
        "\n".join(
            json.dumps({"id": f"c{i}", "input": f"Q{i}", "reference": f"A{i}"}) for i in range(5)
        )
        + "\n",
        encoding="utf-8",
    )
    loaded = load_dataset(ds_file)
    store = SQLiteStore(tmp_path / "budget.db")
    adapter = CallableAdapter(lambda c: TargetResponse(output="ok", latency_ms=1.0, cost_usd=0.60))
    cfg = RunConfig(
        dataset_path=str(ds_file),
        target="mock",
        model="mock",
        evaluators=["exact_match"],
        concurrency=1,
        max_budget_usd=1.00,
    )
    with pytest.raises(BudgetExceededError):
        asyncio.run(
            run_evaluation(
                dataset=loaded,
                target=adapter,
                evaluators=[ExactMatchEvaluator()],
                config=cfg,
                store=store,
            )
        )
    store.close()


def test_rubric_judge_retries_malformed_then_succeeds_or_fails() -> None:
    case = Case(id="c1", input="2+2?", reference="4")

    client_ok = CassetteJudgeClient(
        [
            "not json at all",
            json.dumps({"score": 5, "label": "pass", "rationale": "Exact and concise."}),
        ]
    )
    judge_ok = RubricJudgeEvaluator(client_ok, max_parse_retries=2)
    score_ok = judge_ok.evaluate(case, "4")
    assert score_ok.status == ScoreStatus.OK
    assert score_ok.value == 5.0
    assert score_ok.raw_json is not None and score_ok.raw_json["attempts"] == 2

    client_bad = CassetteJudgeClient(["bad", "still bad"])
    judge_bad = RubricJudgeEvaluator(client_bad, max_parse_retries=1)
    score_bad = judge_bad.evaluate(case, "5")
    assert score_bad.status == ScoreStatus.FAILED
    assert score_bad.value is None


def test_plugin_registry() -> None:
    class LengthEvaluator(BaseEvaluator):
        name = "min_len"
        version = "0.1.0"

        def evaluate(self, case: Case, output: str, trace: Trace | None = None) -> Score:
            return Score(evaluator=self.name, value=1.0 if len(output) > 0 else 0.0)

    register_evaluator("min_len", LengthEvaluator)
    ev = get_evaluator("min_len")
    assert ev.evaluate(Case(id="1", input="hi"), "ok").value == 1.0
