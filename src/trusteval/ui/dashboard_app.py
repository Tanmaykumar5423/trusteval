"""Streamlit dashboard: runs, comparisons, failure explorer, and judge reliability."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from trusteval.gate import GateStatus, evaluate_gate_maps
from trusteval.stats import compare_metric_runs
from trusteval.store import SQLiteStore


def _fmt_ci(point: Any, low: Any, high: Any, *, digits: int = 3, signed: bool = False) -> str:
    if point is None:
        return "-"
    spec = f"{{:{'+' if signed else ''}.{digits}f}}"
    base = spec.format(float(point))
    if low is None or high is None:
        return base
    return f"{base} [{spec.format(float(low))}, {spec.format(float(high))}]"


def _fmt_pct(value: Any) -> str:
    return "-" if value is None else f"{float(value) * 100:.1f}%"


def format_judge_report_rows(reports: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Format persisted judge reports for a compact dashboard table."""
    rows: list[dict[str, str]] = []
    for report in reports:
        precision = report.get("fail_precision")
        recall = report.get("fail_recall")
        rows.append(
            {
                "judge_config": str(report.get("judge_config_hash", "-")),
                "n_items": str(report.get("n_items", "-")),
                "dropped": str(report.get("n_dropped", 0)),
                "parse_fail": _fmt_pct(report.get("parse_failure_rate")),
                "kappa": _fmt_ci(
                    report.get("cohens_kappa"),
                    report.get("kappa_ci_low"),
                    report.get("kappa_ci_high"),
                ),
                "qwk": _fmt_ci(
                    report.get("weighted_kappa"),
                    report.get("qwk_ci_low"),
                    report.get("qwk_ci_high"),
                ),
                "spearman": _fmt_ci(
                    report.get("spearman"),
                    report.get("spearman_ci_low"),
                    report.get("spearman_ci_high"),
                ),
                "fail_prev": _fmt_pct(report.get("fail_prevalence")),
                "fail_P/R": (
                    f"{float(precision):.2f} / {float(recall):.2f}"
                    if precision is not None and recall is not None
                    else "-"
                ),
                "position_flip": _fmt_pct(report.get("position_flip_rate")),
                "verbosity_corr": _fmt_ci(report.get("verbosity_corr"), None, None, signed=True),
                "self_pref_delta": _fmt_ci(
                    report.get("self_preference_delta"), None, None, signed=True
                ),
                "n_pairs": (
                    f"pos={report.get('position_n_pairs', '-')}, "
                    f"verb={report.get('verbosity_n_pairs', '-')}, "
                    f"self={report.get('self_preference_n_pairs', '-')}"
                ),
            }
        )
    return rows


def main() -> None:
    import plotly.express as px  # type: ignore[import-untyped]
    import streamlit as st

    st.set_page_config(page_title="TrustEval Dashboard", layout="wide")
    st.title("TrustEval Dashboard")
    st.caption("Read-only viewer: the database is opened in SQLite read-only mode.")

    db_path = st.sidebar.text_input("SQLite DB", value="trusteval.db")
    if not Path(db_path).exists():
        st.info(f"Database '{db_path}' not found yet. Run `trusteval run` first.")
        return

    store = SQLiteStore(db_path, readonly=True)
    try:
        page = st.sidebar.radio(
            "Page",
            ["Runs & Metrics", "Compare Runs", "Failure Explorer", "Judge Reliability"],
        )
        runs = store.list_runs()

        if page == "Runs & Metrics":
            if not runs:
                st.info("No evaluation runs recorded yet.")
                return
            st.subheader("Recent Runs")
            st.dataframe(runs, use_container_width=True)
            selected = st.selectbox("Inspect run", [r["id"] for r in runs])
            summary = store.get_run_summary(selected)
            metrics = summary["metrics"]
            if isinstance(metrics, dict) and metrics:
                chart_rows = [
                    {"evaluator": k, "mean_score": v["mean"], "count": v["count"]}
                    for k, v in metrics.items()
                ]
                fig = px.bar(
                    chart_rows,
                    x="evaluator",
                    y="mean_score",
                    title=f"Run {selected} Metrics",
                )
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(chart_rows, use_container_width=True)

        elif page == "Compare Runs":
            if len(runs) < 2:
                st.warning("Need at least 2 runs to compare.")
                return
            run_ids = [r["id"] for r in runs]
            col1, col2, col3 = st.columns(3)
            base_id = col1.selectbox("Baseline run", run_ids, index=1)
            cand_id = col2.selectbox("Candidate run", run_ids, index=0)
            ev_names = sorted({s["evaluator"] for s in store.get_run_scores(cand_id)})
            if not ev_names:
                st.info("No scores available for candidate run.")
                return
            ev = col3.selectbox("Evaluator", ev_names)
            base_vals, cand_vals = store.get_paired_scores(base_id, cand_id, ev)
            if not base_vals:
                st.warning("No overlapping cases for that evaluator.")
                return
            res = compare_metric_runs(base_vals, cand_vals)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Delta", f"{res.delta:+.4f}")
            c2.metric("95% CI", f"[{res.ci_low:+.4f}, {res.ci_high:+.4f}]")
            c3.metric("p-value", f"{res.p_value:.4f}")
            c4.metric("MDE (80%)", f"{res.mde_80:.4f}")
            decision = evaluate_gate_maps(
                store.get_score_map(base_id),
                store.get_score_map(cand_id),
                evaluators=[ev],
                correction="none",
                max_mde=0.10,
            )[0]
            if decision.status is GateStatus.FAIL:
                st.error(decision.reason)
            elif decision.status is GateStatus.INCONCLUSIVE:
                st.warning(decision.reason)
            else:
                st.success(decision.reason)

        elif page == "Failure Explorer":
            if not runs:
                st.info("No evaluation runs recorded yet.")
                return
            selected = st.selectbox("Run", [r["id"] for r in runs])
            rows = store.get_run_scores(selected)
            failures = [
                r
                for r in rows
                if r["status"] != "ok"
                or r["label"] == "fail"
                or (r["value"] is not None and r["value"] < 0.5)
            ]
            st.subheader(f"Failures & Low-Score Cases ({len(failures)})")
            if not failures:
                st.success("No failing cases in this run.")
                return
            for item in failures[:50]:
                with st.expander(f"{item['case_id']} - {item['evaluator']} ({item['value']})"):
                    st.markdown("**Output**")
                    st.code(item["output"], language=None)
                    st.markdown("**Rationale**")
                    st.write(item.get("rationale") or "_No rationale recorded_")

        else:  # Judge Reliability
            st.subheader("Judge Reliability Reports")
            reports = store.list_judge_reports()
            if not reports:
                st.info("No judge reliability reports saved yet.")
                return
            formatted = format_judge_report_rows(reports)
            st.dataframe(formatted, use_container_width=True)
            st.caption(
                "Agreement uses only valid judge responses (status == ok); dropped calls are "
                "reported separately and never counted as 'fail'. CIs are item-level bootstrap "
                "95% intervals. `fail_P/R` is precision/recall on the annotator's fail class."
            )
            chart_rows = [
                {
                    "judge_config": r["judge_config_hash"],
                    "cohens_kappa": r["cohens_kappa"],
                    "weighted_kappa": r.get("weighted_kappa"),
                    "spearman": r["spearman"],
                }
                for r in reports
            ]
            fig = px.bar(
                chart_rows,
                x="judge_config",
                y=["cohens_kappa", "weighted_kappa", "spearman"],
                barmode="group",
                title="Judge agreement by report",
            )
            st.plotly_chart(fig, use_container_width=True)
    finally:
        store.close()


if __name__ == "__main__":
    main()
