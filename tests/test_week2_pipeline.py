"""Week 2 tests: dataset loader, deterministic evaluators, SQLiteStore, and 50-case async run."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from trusteval import (
    CallableAdapter,
    Case,
    ExactMatchEvaluator,
    JsonSchemaValidityEvaluator,
    RegexEvaluator,
    RunConfig,
    SQLiteStore,
    TokenF1Evaluator,
    load_dataset,
    run_evaluation,
)


def test_dataset_loader_validates_and_hashes(tmp_path: Path) -> None:
    ds_file = tmp_path / "cases.jsonl"
    ds_file.write_text(
        json.dumps({"id": "1", "input": "Q1", "reference": "A1"})
        + "\n"
        + json.dumps({"id": "2", "input": "Q2", "reference": "A2"})
        + "\n",
        encoding="utf-8",
    )
    loaded1 = load_dataset(ds_file)
    loaded2 = load_dataset(ds_file)
    assert len(loaded1.cases) == 2
    assert loaded1.content_hash == loaded2.content_hash


def test_dataset_loader_rejects_duplicates(tmp_path: Path) -> None:
    ds_file = tmp_path / "dup.jsonl"
    row = json.dumps({"id": "dup", "input": "Hello"}) + "\n"
    ds_file.write_text(row + row, encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate case id"):
        load_dataset(ds_file)


def test_deterministic_evaluators() -> None:
    case = Case(
        id="c1",
        input="Return JSON",
        reference="Paris France",
        metadata={"pattern": r"Paris", "json_schema": {"type": "object", "required": ["city"]}},
    )
    assert ExactMatchEvaluator().evaluate(case, "paris france").value == 1.0
    assert RegexEvaluator().evaluate(case, "The city is Paris").value == 1.0
    assert TokenF1Evaluator().evaluate(case, "Paris").value == pytest.approx(2 / 3, rel=1e-4)
    assert JsonSchemaValidityEvaluator().evaluate(case, '{"city": "Paris"}').value == 1.0
    assert JsonSchemaValidityEvaluator().evaluate(case, '{"name": "Paris"}').value == 0.0


def test_end_to_end_50_cases(tmp_path: Path) -> None:
    ds_file = tmp_path / "fifty.jsonl"
    lines = [
        json.dumps({"id": f"case-{i}", "input": f"Question {i}", "reference": f"Answer {i}"})
        for i in range(50)
    ]
    ds_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    loaded = load_dataset(ds_file)

    store = SQLiteStore(tmp_path / "test.db")
    try:
        adapter = CallableAdapter(lambda c: c.reference or "")
        config = RunConfig(
            dataset_path=str(ds_file),
            target="mock",
            model="mock",
            evaluators=["exact_match", "token_f1"],
            concurrency=10,
        )
        run = asyncio.run(
            run_evaluation(
                dataset=loaded,
                target=adapter,
                evaluators=[ExactMatchEvaluator(), TokenF1Evaluator()],
                config=config,
                store=store,
            )
        )
        assert run.status == "completed"
        summary = store.get_run_summary(run.id)
        assert summary["outputs_count"] == 50
        metrics = summary["metrics"]
        assert isinstance(metrics, dict)
        assert metrics["exact_match"]["mean"] == 1.0
        assert metrics["token_f1"]["mean"] == 1.0
    finally:
        store.close()
