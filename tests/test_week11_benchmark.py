"""Week 11 benchmark: 200 cases x 3 evaluators must complete well under 5 minutes."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

from trusteval import (
    CallableAdapter,
    Case,
    ExactMatchEvaluator,
    LoadedDataset,
    RegexEvaluator,
    RunConfig,
    SQLiteStore,
    TokenF1Evaluator,
    run_evaluation,
)


def test_throughput_200_cases_3_evaluators(tmp_path: Path) -> None:
    cases = [
        Case(
            id=f"b-{i}",
            input=f"Question {i}",
            reference=f"Answer {i}",
            metadata={"pattern": f"Answer {i}"},
        )
        for i in range(200)
    ]
    ds = LoadedDataset(name="bench-200", version="1.0.0", content_hash="bench200", cases=cases)
    store = SQLiteStore(tmp_path / "bench.db")
    try:
        t0 = time.perf_counter()
        run = asyncio.run(
            run_evaluation(
                dataset=ds,
                target=CallableAdapter(lambda c: c.reference or ""),
                evaluators=[ExactMatchEvaluator(), TokenF1Evaluator(), RegexEvaluator()],
                config=RunConfig(
                    dataset_path="inline",
                    target="mock",
                    model="mock",
                    evaluators=["exact_match", "token_f1", "regex"],
                    concurrency=16,
                ),
                store=store,
            )
        )
        elapsed = time.perf_counter() - t0
        assert run.status == "completed"
        assert store.get_run_summary(run.id)["outputs_count"] == 200
        assert elapsed < 300.0  # Goal G1: under 5 minutes
    finally:
        store.close()
