"""SQLite persistence for datasets, cases, runs, outputs, scores, labels, and reports."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from trusteval.dataset import LoadedDataset
from trusteval.models import HumanLabel, JudgeReport, OutputRecord, RunRecord, Score

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    version TEXT NOT NULL,
    content_hash TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS cases (
    id TEXT NOT NULL,
    dataset_id TEXT NOT NULL REFERENCES datasets(id),
    input TEXT NOT NULL,
    reference TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    tags_json TEXT NOT NULL DEFAULT '[]',
    PRIMARY KEY (dataset_id, id)
);

CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    config_hash TEXT NOT NULL,
    dataset_id TEXT NOT NULL REFERENCES datasets(id),
    dataset_hash TEXT NOT NULL,
    git_sha TEXT,
    target TEXT NOT NULL,
    model TEXT NOT NULL,
    status TEXT NOT NULL,
    cost_usd REAL NOT NULL DEFAULT 0.0,
    started_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS outputs (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(id),
    case_id TEXT NOT NULL,
    output TEXT NOT NULL,
    output_hash TEXT NOT NULL,
    trace_json TEXT,
    latency_ms REAL NOT NULL,
    tokens_in INTEGER NOT NULL DEFAULT 0,
    tokens_out INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0.0,
    UNIQUE (run_id, case_id)
);

CREATE TABLE IF NOT EXISTS scores (
    id TEXT PRIMARY KEY,
    output_id TEXT NOT NULL REFERENCES outputs(id),
    evaluator TEXT NOT NULL,
    evaluator_version TEXT NOT NULL,
    value REAL,
    label TEXT,
    status TEXT NOT NULL DEFAULT 'ok',
    rationale TEXT,
    judge_model TEXT,
    cost_usd REAL NOT NULL DEFAULT 0.0,
    latency_ms REAL,
    raw_json TEXT,
    UNIQUE (output_id, evaluator, evaluator_version)
);

CREATE TABLE IF NOT EXISTS human_labels (
    id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    output_hash TEXT NOT NULL,
    annotator TEXT NOT NULL,
    label TEXT NOT NULL,
    score REAL,
    notes TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (case_id, output_hash, annotator)
);

CREATE TABLE IF NOT EXISTS judge_reports (
    id TEXT PRIMARY KEY,
    judge_config_hash TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    cohens_kappa REAL NOT NULL,
    weighted_kappa REAL,
    spearman REAL NOT NULL,
    position_flip_rate REAL NOT NULL,
    verbosity_corr REAL NOT NULL,
    self_preference_delta REAL,
    n_items INTEGER,
    n_dropped INTEGER NOT NULL DEFAULT 0,
    parse_failure_rate REAL NOT NULL DEFAULT 0.0,
    kappa_ci_low REAL,
    kappa_ci_high REAL,
    qwk_ci_low REAL,
    qwk_ci_high REAL,
    spearman_ci_low REAL,
    spearman_ci_high REAL,
    fail_prevalence REAL,
    fail_precision REAL,
    fail_recall REAL,
    position_n_pairs INTEGER,
    position_flips INTEGER,
    verbosity_n_pairs INTEGER,
    self_preference_n_pairs INTEGER,
    model TEXT,
    label_provenance TEXT,
    position_known_winner_pairs INTEGER,
    position_accuracy REAL,
    position_accuracy_ci_low REAL,
    position_accuracy_ci_high REAL,
    position_forward_accuracy REAL,
    position_reverse_accuracy REAL,
    position_n_ties INTEGER,
    position_n_dropped INTEGER,
    self_preference_self_win_rate REAL,
    self_preference_delta_ci_low REAL,
    self_preference_delta_ci_high REAL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""

_JUDGE_REPORT_MIGRATIONS: dict[str, str] = {
    "n_items": "INTEGER",
    "n_dropped": "INTEGER NOT NULL DEFAULT 0",
    "parse_failure_rate": "REAL NOT NULL DEFAULT 0.0",
    "kappa_ci_low": "REAL",
    "kappa_ci_high": "REAL",
    "qwk_ci_low": "REAL",
    "qwk_ci_high": "REAL",
    "spearman_ci_low": "REAL",
    "spearman_ci_high": "REAL",
    "fail_prevalence": "REAL",
    "fail_precision": "REAL",
    "fail_recall": "REAL",
    "position_n_pairs": "INTEGER",
    "position_flips": "INTEGER",
    "verbosity_n_pairs": "INTEGER",
    "self_preference_n_pairs": "INTEGER",
    "model": "TEXT",
    "label_provenance": "TEXT",
    "position_known_winner_pairs": "INTEGER",
    "position_accuracy": "REAL",
    "position_accuracy_ci_low": "REAL",
    "position_accuracy_ci_high": "REAL",
    "position_forward_accuracy": "REAL",
    "position_reverse_accuracy": "REAL",
    "position_n_ties": "INTEGER",
    "position_n_dropped": "INTEGER",
    "self_preference_self_win_rate": "REAL",
    "self_preference_delta_ci_low": "REAL",
    "self_preference_delta_ci_high": "REAL",
}


class SQLiteStore:
    """Zero-setup SQLite store for TrustEval runs and artifacts."""

    def __init__(self, db_path: str | Path = "trusteval.db", *, readonly: bool = False) -> None:
        self.db_path = Path(db_path)
        self.readonly = readonly
        if readonly:
            uri = f"{self.db_path.resolve().as_uri()}?mode=ro"
            self._conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA query_only = ON;")
            return
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._conn.executescript(SCHEMA_SQL)
        self._migrate()
        self._conn.commit()

    def _migrate(self) -> None:
        """Add newly introduced columns to pre-existing judge_reports tables."""
        existing = {
            str(r["name"])
            for r in self._conn.execute("PRAGMA table_info(judge_reports)").fetchall()
        }
        for column, ddl in _JUDGE_REPORT_MIGRATIONS.items():
            if column not in existing:
                self._conn.execute(f"ALTER TABLE judge_reports ADD COLUMN {column} {ddl}")

    def close(self) -> None:
        self._conn.close()

    def upsert_dataset(self, dataset: LoadedDataset) -> str:
        dataset_id = dataset.content_hash[:16]
        with self._conn:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO datasets (id, name, version, content_hash)
                VALUES (?, ?, ?, ?)
                """,
                (dataset_id, dataset.name, dataset.version, dataset.content_hash),
            )
            for case in dataset.cases:
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO cases (
                        id, dataset_id, input, reference, metadata_json, tags_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        case.id,
                        dataset_id,
                        case.input,
                        case.reference,
                        json.dumps(case.metadata, ensure_ascii=False),
                        json.dumps(case.tags, ensure_ascii=False),
                    ),
                )
        return dataset_id

    def create_run(self, run: RunRecord, dataset_id: str) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO runs (
                    id, config_hash, dataset_id, dataset_hash, git_sha,
                    target, model, status, cost_usd, started_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.id,
                    run.config_hash,
                    dataset_id,
                    run.dataset_hash,
                    run.git_sha,
                    run.target,
                    run.model,
                    run.status,
                    run.cost_usd,
                    run.started_at.isoformat(),
                ),
            )

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        row = self._conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        return dict(row) if row is not None else None

    def list_runs(self, *, limit: int = 50) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM runs ORDER BY started_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_completed_case_ids(self, run_id: str) -> set[str]:
        rows = self._conn.execute(
            "SELECT case_id FROM outputs WHERE run_id = ?",
            (run_id,),
        ).fetchall()
        return {str(r["case_id"]) for r in rows}

    def update_run_status(self, run_id: str, status: str, cost_usd: float) -> None:
        with self._conn:
            self._conn.execute(
                "UPDATE runs SET status = ?, cost_usd = ? WHERE id = ?",
                (status, cost_usd, run_id),
            )

    def save_output(self, record: OutputRecord) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO outputs (
                    id, run_id, case_id, output, output_hash, trace_json,
                    latency_ms, tokens_in, tokens_out, cost_usd
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.run_id,
                    record.case_id,
                    record.output,
                    record.output_hash,
                    record.trace.model_dump_json() if record.trace else None,
                    record.latency_ms,
                    record.tokens_in,
                    record.tokens_out,
                    record.cost_usd,
                ),
            )

    def save_score(self, score_id: str, output_id: str, score: Score) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO scores (
                    id, output_id, evaluator, evaluator_version, value, label,
                    status, rationale, judge_model, cost_usd, latency_ms, raw_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    score_id,
                    output_id,
                    score.evaluator,
                    score.evaluator_version,
                    score.value,
                    score.label,
                    score.status.value,
                    score.rationale,
                    score.judge_model,
                    score.cost_usd,
                    score.latency_ms,
                    json.dumps(score.raw_json, ensure_ascii=False) if score.raw_json else None,
                ),
            )

    def get_run_scores(self, run_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            SELECT o.case_id, o.output, s.evaluator, s.evaluator_version,
                   s.value, s.label, s.status, s.rationale, s.judge_model
            FROM scores s
            JOIN outputs o ON o.id = s.output_id
            WHERE o.run_id = ?
            ORDER BY o.case_id, s.evaluator
            """,
            (run_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_paired_scores(
        self,
        baseline_run_id: str,
        candidate_run_id: str,
        evaluator: str,
    ) -> tuple[list[float], list[float]]:
        """Return aligned score lists for cases scored in both runs by `evaluator`."""
        rows = self._conn.execute(
            """
            SELECT a.value AS base_val, b.value AS cand_val
            FROM outputs oa
            JOIN scores a ON a.output_id = oa.id
                AND a.evaluator = ? AND a.status = 'ok' AND a.value IS NOT NULL
            JOIN outputs ob ON ob.case_id = oa.case_id AND ob.run_id = ?
            JOIN scores b ON b.output_id = ob.id
                AND b.evaluator = ? AND b.status = 'ok' AND b.value IS NOT NULL
            WHERE oa.run_id = ?
            ORDER BY oa.case_id
            """,
            (evaluator, candidate_run_id, evaluator, baseline_run_id),
        ).fetchall()
        return [float(r["base_val"]) for r in rows], [float(r["cand_val"]) for r in rows]

    def get_score_map(self, run_id: str) -> dict[str, dict[str, float]]:
        """Return {case_id: {evaluator: value}} for valid (status='ok') scores of a run."""
        rows = self._conn.execute(
            """
            SELECT o.case_id, s.evaluator, s.value
            FROM scores s
            JOIN outputs o ON o.id = s.output_id
            WHERE o.run_id = ? AND s.status = 'ok' AND s.value IS NOT NULL
            ORDER BY o.case_id, s.evaluator
            """,
            (run_id,),
        ).fetchall()
        out: dict[str, dict[str, float]] = {}
        for r in rows:
            out.setdefault(str(r["case_id"]), {})[str(r["evaluator"])] = float(r["value"])
        return out

    def export_run(self, run_id: str) -> dict[str, Any]:
        """Export a compact, CI-friendly JSON snapshot of a run's scores."""
        from datetime import UTC, datetime

        run = self.get_run(run_id)
        if run is None:
            raise KeyError(f"Run not found: {run_id}")
        rows = self._conn.execute(
            """
            SELECT o.case_id, s.evaluator, s.evaluator_version, s.value, s.label, s.status
            FROM scores s
            JOIN outputs o ON o.id = s.output_id
            WHERE o.run_id = ?
            ORDER BY o.case_id, s.evaluator
            """,
            (run_id,),
        ).fetchall()
        cases: dict[str, dict[str, Any]] = {}
        for r in rows:
            cases.setdefault(str(r["case_id"]), {})[str(r["evaluator"])] = {
                "value": float(r["value"]) if r["value"] is not None else None,
                "label": r["label"],
                "status": r["status"],
                "evaluator_version": r["evaluator_version"],
            }
        ds = self._conn.execute(
            "SELECT name, version, content_hash FROM datasets WHERE id = ?",
            (run["dataset_id"],),
        ).fetchone()
        return {
            "format": "trusteval.run.v1",
            "exported_at": datetime.now(UTC).isoformat(),
            "run": {
                "id": run["id"],
                "config_hash": run["config_hash"],
                "dataset_id": run["dataset_id"],
                "dataset_hash": run["dataset_hash"],
                "git_sha": run["git_sha"],
                "target": run["target"],
                "model": run["model"],
                "status": run["status"],
                "cost_usd": run["cost_usd"],
                "started_at": run["started_at"],
            },
            "dataset": (
                {"name": ds["name"], "version": ds["version"], "content_hash": ds["content_hash"]}
                if ds is not None
                else None
            ),
            "cases": cases,
        }

    def save_human_label(self, label: HumanLabel) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO human_labels (
                    id, case_id, output_hash, annotator, label, score, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    label.id,
                    label.case_id,
                    label.output_hash,
                    label.annotator,
                    label.label,
                    label.score,
                    label.notes,
                ),
            )

    def list_human_labels(self, *, annotator: str | None = None) -> list[HumanLabel]:
        if annotator:
            rows = self._conn.execute(
                "SELECT * FROM human_labels WHERE annotator = ? ORDER BY created_at",
                (annotator,),
            ).fetchall()
        else:
            rows = self._conn.execute("SELECT * FROM human_labels ORDER BY created_at").fetchall()
        return [
            HumanLabel(
                id=str(r["id"]),
                case_id=str(r["case_id"]),
                output_hash=str(r["output_hash"]),
                annotator=str(r["annotator"]),
                label=str(r["label"]),
                score=float(r["score"]) if r["score"] is not None else None,
                notes=r["notes"],
            )
            for r in rows
        ]

    def save_judge_report(self, report_id: str, report: JudgeReport) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO judge_reports (
                    id, judge_config_hash, dataset_id, cohens_kappa, weighted_kappa,
                    spearman, position_flip_rate, verbosity_corr, self_preference_delta,
                    n_items, n_dropped, parse_failure_rate,
                    kappa_ci_low, kappa_ci_high, qwk_ci_low, qwk_ci_high,
                    spearman_ci_low, spearman_ci_high,
                    fail_prevalence, fail_precision, fail_recall,
                    position_n_pairs, position_flips, verbosity_n_pairs,
                    self_preference_n_pairs, model, label_provenance,
                    position_known_winner_pairs, position_accuracy,
                    position_accuracy_ci_low, position_accuracy_ci_high,
                    position_forward_accuracy, position_reverse_accuracy,
                    position_n_ties, position_n_dropped,
                    self_preference_self_win_rate,
                    self_preference_delta_ci_low, self_preference_delta_ci_high
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    report_id,
                    report.judge_config_hash,
                    report.dataset_id,
                    report.cohens_kappa,
                    report.weighted_kappa,
                    report.spearman,
                    report.position_flip_rate,
                    report.verbosity_corr,
                    report.self_preference_delta,
                    report.n_items,
                    report.n_dropped,
                    report.parse_failure_rate,
                    report.kappa_ci_low,
                    report.kappa_ci_high,
                    report.qwk_ci_low,
                    report.qwk_ci_high,
                    report.spearman_ci_low,
                    report.spearman_ci_high,
                    report.fail_prevalence,
                    report.fail_precision,
                    report.fail_recall,
                    report.position_n_pairs,
                    report.position_flips,
                    report.verbosity_n_pairs,
                    report.self_preference_n_pairs,
                    report.model,
                    report.label_provenance,
                    report.position_known_winner_pairs,
                    report.position_accuracy,
                    report.position_accuracy_ci_low,
                    report.position_accuracy_ci_high,
                    report.position_forward_accuracy,
                    report.position_reverse_accuracy,
                    report.position_n_ties,
                    report.position_n_dropped,
                    report.self_preference_self_win_rate,
                    report.self_preference_delta_ci_low,
                    report.self_preference_delta_ci_high,
                ),
            )

    def list_judge_reports(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM judge_reports ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]

    def get_run_summary(self, run_id: str) -> dict[str, object]:
        row = self._conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"Run not found: {run_id}")
        outputs_count = self._conn.execute(
            "SELECT COUNT(*) FROM outputs WHERE run_id = ?", (run_id,)
        ).fetchone()[0]
        agg = self._conn.execute(
            """
            SELECT s.evaluator, AVG(s.value) AS mean_value, COUNT(*) AS count
            FROM scores s
            JOIN outputs o ON o.id = s.output_id
            WHERE o.run_id = ? AND s.status = 'ok' AND s.value IS NOT NULL
            GROUP BY s.evaluator
            """,
            (run_id,),
        ).fetchall()
        token_totals = self._conn.execute(
            """
            SELECT COALESCE(SUM(tokens_in), 0) AS tokens_in,
                   COALESCE(SUM(tokens_out), 0) AS tokens_out,
                   COALESCE(SUM(cost_usd), 0.0) AS target_cost_usd
            FROM outputs WHERE run_id = ?
            """,
            (run_id,),
        ).fetchone()
        judge_cost = self._conn.execute(
            """
            SELECT COALESCE(SUM(s.cost_usd), 0.0) AS judge_cost_usd
            FROM scores s
            JOIN outputs o ON o.id = s.output_id
            WHERE o.run_id = ?
            """,
            (run_id,),
        ).fetchone()
        return {
            "run": dict(row),
            "outputs_count": outputs_count,
            "tokens_in": token_totals["tokens_in"],
            "tokens_out": token_totals["tokens_out"],
            "target_cost_usd": token_totals["target_cost_usd"],
            "judge_cost_usd": judge_cost["judge_cost_usd"],
            "metrics": {
                r["evaluator"]: {"mean": r["mean_value"], "count": r["count"]} for r in agg
            },
        }
