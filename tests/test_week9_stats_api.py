"""Week 9 tests: bootstrap CIs, A/A false-positive simulation, and FastAPI endpoints."""

from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path

import pytest

from trusteval import (
    CallableAdapter,
    ExactMatchEvaluator,
    RunConfig,
    SQLiteStore,
    bootstrap_ci,
    compare_metric_runs,
    load_dataset,
    run_evaluation,
)
from trusteval.api import create_app


def test_bootstrap_ci_and_significant_effect() -> None:
    ci = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0])
    assert ci.ci_low <= ci.mean <= ci.ci_high

    base = [0.5] * 40
    cand = [0.85] * 40
    res = compare_metric_runs(base, cand, n_resamples=500, seed=7)
    assert res.delta == pytest.approx(0.35)
    assert res.significant is True
    assert res.p_value < 0.05


def test_aa_simulation_false_positive_rate_under_5_percent() -> None:
    rng = random.Random(123)
    false_positives = 0
    trials = 100
    for t in range(trials):
        a = [1.0 if rng.random() < 0.7 else 0.0 for _ in range(80)]
        b = [1.0 if rng.random() < 0.7 else 0.0 for _ in range(80)]
        res = compare_metric_runs(a, b, n_resamples=300, seed=t)
        if res.significant:
            false_positives += 1
    assert false_positives / trials <= 0.06  # 5% nominal alpha with small Monte Carlo margin


def test_fastapi_endpoints(tmp_path: Path) -> None:
    fastapi_testclient = pytest.importorskip("fastapi.testclient")
    ds_file = tmp_path / "ds.jsonl"
    ds_file.write_text(
        "\n".join(
            json.dumps({"id": f"c{i}", "input": f"Q{i}", "reference": f"A{i}"}) for i in range(10)
        )
        + "\n",
        encoding="utf-8",
    )
    loaded = load_dataset(ds_file)
    db_path = tmp_path / "api.db"
    store = SQLiteStore(db_path)
    try:
        cfg = RunConfig(
            dataset_path=str(ds_file), target="mock", model="mock", evaluators=["exact_match"]
        )
        r1 = asyncio.run(
            run_evaluation(
                dataset=loaded,
                target=CallableAdapter(lambda c: c.reference or ""),
                evaluators=[ExactMatchEvaluator()],
                config=cfg,
                store=store,
            )
        )
        r2 = asyncio.run(
            run_evaluation(
                dataset=loaded,
                target=CallableAdapter(lambda c: "wrong"),
                evaluators=[ExactMatchEvaluator()],
                config=cfg,
                store=store,
            )
        )
    finally:
        store.close()

    client = fastapi_testclient.TestClient(create_app(db_path))
    assert client.get("/health").status_code == 200
    assert len(client.get("/runs").json()) == 2
    assert client.get(f"/runs/{r1.id}/scores").status_code == 200
    cmp_resp = client.get(
        "/compare",
        params={"baseline": r1.id, "candidate": r2.id, "evaluator": "exact_match"},
    )
    assert cmp_resp.status_code == 200
    body = cmp_resp.json()
    assert body["delta"] == pytest.approx(-1.0)
    assert body["significant"] is True
