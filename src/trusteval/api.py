"""Read-only FastAPI backend for TrustEval runs, scores, comparisons, and judge reports."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from trusteval.stats import compare_metric_runs
from trusteval.store import SQLiteStore


def create_app(db_path: str | Path = "trusteval.db") -> Any:
    """Create a FastAPI application backed by SQLiteStore."""
    from fastapi import FastAPI, HTTPException, Query

    app = FastAPI(title="TrustEval API", version="0.1.0")
    store = SQLiteStore(db_path)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/runs")
    def list_runs(limit: int = Query(50, ge=1, le=200)) -> list[dict[str, Any]]:
        return store.list_runs(limit=limit)

    @app.get("/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, object]:
        try:
            return store.get_run_summary(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/runs/{run_id}/scores")
    def get_run_scores(run_id: str) -> list[dict[str, Any]]:
        if store.get_run(run_id) is None:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
        return store.get_run_scores(run_id)

    @app.get("/compare")
    def compare_runs(
        baseline: str = Query(..., description="Baseline run ID"),
        candidate: str = Query(..., description="Candidate run ID"),
        evaluator: str = Query(..., description="Evaluator name"),
    ) -> dict[str, Any]:
        base_vals, cand_vals = store.get_paired_scores(baseline, candidate, evaluator)
        if not base_vals:
            raise HTTPException(
                status_code=404,
                detail=f"No paired scores found for evaluator '{evaluator}'",
            )
        res = compare_metric_runs(base_vals, cand_vals)
        return {"baseline": baseline, "candidate": candidate, "evaluator": evaluator, **asdict(res)}

    @app.get("/judge-reports")
    def list_judge_reports() -> list[dict[str, Any]]:
        return store.list_judge_reports()

    return app
