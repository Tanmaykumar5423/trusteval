"""Week 5 tests: calibration metrics vs scikit-learn/scipy and MT-Bench importer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from trusteval import (
    SQLiteStore,
    cohens_kappa,
    compute_agreement,
    confusion_matrix,
    import_mt_bench_judgments,
    spearman_correlation,
)


def test_calibration_metrics_match_sklearn_and_scipy() -> None:
    y_true = ["1", "2", "3", "4", "5", "2", "3", "4", "5", "1"]
    y_pred = ["1", "2", "4", "4", "5", "1", "3", "5", "4", "2"]
    labels = ["1", "2", "3", "4", "5"]

    summary = compute_agreement(
        y_true,
        y_pred,
        human_scores=[float(x) for x in y_true],
        judge_scores=[float(x) for x in y_pred],
        labels=labels,
        ordinal=True,
    )
    assert summary.n_items == 10
    assert summary.quadratic_weighted_kappa is not None
    assert summary.spearman_rho is not None

    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    scipy_stats = pytest.importorskip("scipy.stats")

    sk_kappa = sklearn_metrics.cohen_kappa_score(y_true, y_pred, labels=labels)
    sk_qwk = sklearn_metrics.cohen_kappa_score(y_true, y_pred, labels=labels, weights="quadratic")
    sk_cm = sklearn_metrics.confusion_matrix(y_true, y_pred, labels=labels).tolist()
    sp_rho = float(
        scipy_stats.spearmanr([float(x) for x in y_true], [float(x) for x in y_pred]).statistic
    )

    assert cohens_kappa(y_true, y_pred, labels=labels) == pytest.approx(sk_kappa, abs=1e-6)
    assert summary.quadratic_weighted_kappa == pytest.approx(sk_qwk, abs=1e-6)
    assert confusion_matrix(y_true, y_pred, labels=labels)[1] == sk_cm
    rho = spearman_correlation([float(x) for x in y_true], [float(x) for x in y_pred])
    assert rho == pytest.approx(sp_rho, abs=1e-6)


def test_import_mt_bench_and_persist_human_labels(tmp_path: Path) -> None:
    mt_file = tmp_path / "mtbench.jsonl"
    mt_file.write_text(
        json.dumps(
            {
                "question_id": 81,
                "model_a": "gpt-4",
                "model_b": "llama-2-13b",
                "winner": "model_a",
                "judge": "human_1",
                "turn": 1,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    labels = import_mt_bench_judgments(mt_file)
    assert len(labels) == 1
    assert labels[0].label == "A"
    assert labels[0].score == 1.0

    store = SQLiteStore(tmp_path / "cal.db")
    try:
        store.save_human_label(labels[0])
        stored = store.list_human_labels(annotator="human_1")
        assert len(stored) == 1
        assert stored[0].case_id == "mtbench:81:t1"
    finally:
        store.close()
