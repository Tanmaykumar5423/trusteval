"""Read-only store mode and dashboard formatting helpers."""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import pytest

from trusteval import (
    Case,
    HumanLabel,
    JudgeReport,
    RunConfig,
    RunRecord,
    SQLiteStore,
)
from trusteval.dataset import LoadedDataset, compute_cases_hash
from trusteval.ui.dashboard_app import format_judge_report_rows


def _make_dataset() -> LoadedDataset:
    cases = [Case(id="c1", input="What is the default status code?", reference="200 OK")]
    return LoadedDataset(
        name="tiny",
        version="1.0.0",
        content_hash=compute_cases_hash(cases),
        cases=cases,
    )


def test_readonly_store_reads_and_rejects_writes(tmp_path: Path) -> None:
    db_path = tmp_path / "runs.db"
    writer = SQLiteStore(db_path)
    try:
        loaded = _make_dataset()
        dataset_id = writer.upsert_dataset(loaded)
        cfg = RunConfig(
            dataset_path="tiny.jsonl", target="mock", model="mock", evaluators=["exact_match"]
        )
        run = RunRecord(
            id="run-ro-1",
            config_hash=hashlib.sha256(cfg.model_dump_json().encode()).hexdigest(),
            dataset_hash=loaded.content_hash,
            target="mock",
            model="mock",
        )
        writer.create_run(run, dataset_id)
        writer.save_human_label(
            HumanLabel(
                id="c1:abc:human",
                case_id="c1",
                output_hash="abc",
                annotator="human",
                label="pass",
                score=5.0,
            )
        )
        writer.save_judge_report(
            "judge-ro-1",
            JudgeReport(
                judge_config_hash="mock:judge:v1",
                dataset_id="cal",
                cohens_kappa=0.6,
                weighted_kappa=0.7,
                spearman=0.65,
                position_flip_rate=0.05,
                verbosity_corr=0.1,
                self_preference_delta=0.02,
                n_items=300,
                n_dropped=3,
                parse_failure_rate=0.01,
                kappa_ci_low=0.5,
                kappa_ci_high=0.7,
                qwk_ci_low=0.6,
                qwk_ci_high=0.8,
                spearman_ci_low=0.55,
                spearman_ci_high=0.75,
                fail_prevalence=0.3,
                fail_precision=0.8,
                fail_recall=0.7,
                position_n_pairs=16,
                position_flips=1,
                verbosity_n_pairs=16,
                self_preference_n_pairs=20,
            ),
        )
    finally:
        writer.close()

    reader = SQLiteStore(db_path, readonly=True)
    try:
        assert reader.readonly is True
        runs = reader.list_runs()
        assert [r["id"] for r in runs] == ["run-ro-1"]
        summary = reader.get_run_summary("run-ro-1")
        run_summary = summary["run"]
        assert isinstance(run_summary, dict)
        assert run_summary["id"] == "run-ro-1"
        assert len(reader.list_human_labels(annotator="human")) == 1
        reports = reader.list_judge_reports()
        assert reports and reports[0]["judge_config_hash"] == "mock:judge:v1"
        rows = format_judge_report_rows(reports)
        assert rows[0]["judge_config"] == "mock:judge:v1"
        assert rows[0]["dropped"] == "3"
        assert rows[0]["fail_P/R"] == "0.80 / 0.70"
        assert rows[0]["kappa"].startswith("0.600 [0.500, 0.700]")
        assert rows[0]["n_pairs"] == "pos=16, verb=16, self=20"

        with pytest.raises(sqlite3.OperationalError):
            reader.save_human_label(
                HumanLabel(
                    id="c1:def:human",
                    case_id="c1",
                    output_hash="def",
                    annotator="human",
                    label="fail",
                    score=1.0,
                )
            )
    finally:
        reader.close()


def test_readonly_missing_database_fails(tmp_path: Path) -> None:
    with pytest.raises(sqlite3.OperationalError):
        SQLiteStore(tmp_path / "missing.db", readonly=True)


def test_dashboard_formatting_handles_missing_values() -> None:
    rows = format_judge_report_rows(
        [
            {
                "judge_config_hash": "j2",
                "n_items": 10,
                "n_dropped": 1,
                "parse_failure_rate": 0.1,
                "cohens_kappa": 0.0,
                "position_flip_rate": 0.0,
                "verbosity_corr": 0.0,
                "fail_prevalence": None,
                "fail_precision": None,
                "fail_recall": None,
                "self_preference_delta": None,
            }
        ]
    )
    row = rows[0]
    assert row["kappa"] == "0.000"
    assert row["qwk"] == "-"
    assert row["spearman"] == "-"
    assert row["fail_P/R"] == "-"
    assert row["fail_prev"] == "-"
    assert row["self_pref_delta"] == "-"
    assert row["n_pairs"] == "pos=-, verb=-, self=-"
