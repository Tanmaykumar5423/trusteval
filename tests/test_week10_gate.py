"""Week 10 tests: A/A passes the gate, deliberately degraded prompt fails."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from trusteval import (
    CallableAdapter,
    ExactMatchEvaluator,
    RunConfig,
    SQLiteStore,
    load_dataset,
    run_evaluation,
)
from trusteval.gate import evaluate_gate, format_gate_markdown


def test_gate_aa_passes_and_degraded_prompt_fails(tmp_path: Path) -> None:
    ds_file = tmp_path / "ds.jsonl"
    ds_file.write_text(
        "\n".join(
            json.dumps({"id": f"c{i}", "input": f"Q{i}", "reference": f"A{i}"}) for i in range(40)
        )
        + "\n",
        encoding="utf-8",
    )
    loaded = load_dataset(ds_file)
    store = SQLiteStore(tmp_path / "gate.db")
    try:
        cfg = RunConfig(
            dataset_path=str(ds_file), target="mock", model="mock", evaluators=["exact_match"]
        )
        base = asyncio.run(
            run_evaluation(
                dataset=loaded,
                target=CallableAdapter(lambda c: c.reference or ""),
                evaluators=[ExactMatchEvaluator()],
                config=cfg,
                store=store,
            )
        )
        aa_cand = asyncio.run(
            run_evaluation(
                dataset=loaded,
                target=CallableAdapter(lambda c: c.reference or ""),
                evaluators=[ExactMatchEvaluator()],
                config=cfg,
                store=store,
            )
        )
        degraded_cand = asyncio.run(
            run_evaluation(
                dataset=loaded,
                target=CallableAdapter(
                    lambda c: (c.reference or "") if int(c.id[1:]) < 20 else "wrong"
                ),
                evaluators=[ExactMatchEvaluator()],
                config=cfg,
                store=store,
            )
        )

        aa_decision = evaluate_gate(
            store, baseline_run_id=base.id, candidate_run_id=aa_cand.id, evaluator="exact_match"
        )
        assert aa_decision.passed is True

        bad_decision = evaluate_gate(
            store,
            baseline_run_id=base.id,
            candidate_run_id=degraded_cand.id,
            evaluator="exact_match",
        )
        assert bad_decision.passed is False
        assert "FAIL" in format_gate_markdown([bad_decision])
    finally:
        store.close()
