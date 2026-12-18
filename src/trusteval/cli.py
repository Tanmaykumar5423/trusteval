"""TrustEval CLI entry point."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated

import typer

from trusteval import __version__
from trusteval.adapters import CallableAdapter, LiteLLMAdapter, TargetAdapter
from trusteval.cache import ResponseCache
from trusteval.cost import estimate_run_cost
from trusteval.dataset import load_dataset
from trusteval.evaluators.base import Evaluator
from trusteval.evaluators.registry import get_evaluator, list_evaluators
from trusteval.gate import (
    GateDecision,
    GateStatus,
    evaluate_gate_files,
    evaluate_gate_multi,
    format_gate_markdown,
)
from trusteval.models import RunConfig
from trusteval.runner import BudgetExceededError, run_evaluation
from trusteval.store import SQLiteStore

app = typer.Typer(
    name="trusteval",
    help="Evaluate LLM apps, measure LLM-judge reliability, and gate regressions in CI.",
    no_args_is_help=True,
)

EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_ERROR = 2
EXIT_INCONCLUSIVE = 3


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"trusteval {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Show the TrustEval version and exit.",
        ),
    ] = False,
) -> None:
    """TrustEval command-line interface."""


@app.command()
def check() -> None:
    """Verify the TrustEval installation."""
    typer.echo(f"trusteval {__version__} is ready.")


@app.command()
def run(
    dataset: Annotated[Path, typer.Option("--dataset", "-d", help="Path to JSONL dataset file.")],
    model: Annotated[
        str, typer.Option("--model", "-m", help="LiteLLM model name or 'mock'.")
    ] = "mock",
    evaluators: Annotated[
        list[str] | None,
        typer.Option("--evaluator", "-e", help="Evaluator name(s) to run."),
    ] = None,
    db: Annotated[Path, typer.Option("--db", help="SQLite database path.")] = Path("trusteval.db"),
    cache_db: Annotated[
        Path, typer.Option("--cache-db", help="Response cache SQLite path.")
    ] = Path("trusteval_cache.db"),
    concurrency: Annotated[
        int, typer.Option("--concurrency", "-c", min=1, help="Max concurrent calls.")
    ] = 8,
    max_budget_usd: Annotated[
        float, typer.Option("--budget", min=0.0, help="Max budget in USD.")
    ] = 5.0,
    judge_prompt_version: Annotated[
        str, typer.Option("--judge-prompt-version", help="Pinned judge prompt version.")
    ] = "v1",
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Print estimated token and USD cost without running calls."),
    ] = False,
    resume_run_id: Annotated[
        str | None, typer.Option("--resume", help="Resume an interrupted run ID.")
    ] = None,
    api_base: Annotated[
        str | None, typer.Option("--api-base", help="Optional API base (e.g. Ollama).")
    ] = None,
) -> None:
    """Run an evaluation over a dataset and store results in SQLite."""
    eval_names = evaluators or ["exact_match", "token_f1"]
    try:
        loaded = load_dataset(dataset)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"Dataset error: {exc}", err=True)
        raise typer.Exit(code=EXIT_ERROR) from exc

    if dry_run:
        est = estimate_run_cost(loaded, model=model, evaluators=eval_names)
        typer.echo(
            f"Dry run ({est.cases_count} cases, model={model}): "
            f"est_tokens={est.est_tokens_in}+{est.est_tokens_out} | "
            f"est_target=${est.est_target_cost_usd:.4f} | "
            f"est_judge=${est.est_judge_cost_usd:.4f} | "
            f"est_total=${est.est_total_cost_usd:.4f}"
        )
        raise typer.Exit(code=EXIT_PASS)

    resolved_evaluators: list[Evaluator] = []
    for ev_name in eval_names:
        try:
            resolved_evaluators.append(get_evaluator(ev_name))
        except KeyError as exc:
            raise typer.BadParameter(f"{exc}. Available: {', '.join(list_evaluators())}") from exc

    cache = ResponseCache(cache_db)
    adapter: TargetAdapter
    if model == "mock":
        adapter = CallableAdapter(
            lambda c: c.reference or f"mock-response:{c.id}", model_id="mock", cache=cache
        )
    else:
        adapter = LiteLLMAdapter(model=model, api_base=api_base, cache=cache)

    config = RunConfig(
        dataset_path=str(dataset),
        target="mock" if model == "mock" else "litellm",
        model=model,
        evaluators=eval_names,
        judge_prompt_version=judge_prompt_version,
        concurrency=concurrency,
        max_budget_usd=max_budget_usd,
    )

    store = SQLiteStore(db)
    try:
        try:
            record = asyncio.run(
                run_evaluation(
                    dataset=loaded,
                    target=adapter,
                    evaluators=resolved_evaluators,
                    config=config,
                    store=store,
                    resume_run_id=resume_run_id,
                )
            )
        except BudgetExceededError as exc:
            typer.echo(f"Stopped: {exc}", err=True)
            raise typer.Exit(code=EXIT_ERROR) from exc
        summary = store.get_run_summary(record.id)
    finally:
        store.close()
        cache.close()

    typer.echo(
        f"Run {record.id} [{record.status}] - {summary['outputs_count']} cases | "
        f"tokens={summary['tokens_in']}+{summary['tokens_out']} | "
        f"target=${summary['target_cost_usd']:.4f} | judge=${summary['judge_cost_usd']:.4f} | "
        f"total=${record.cost_usd:.4f}"
    )
    metrics = summary["metrics"]
    if isinstance(metrics, dict):
        for name, stats in metrics.items():
            typer.echo(f"  {name}: mean={stats['mean']:.3f} (n={stats['count']})")


@app.command()
def export(
    run_id: Annotated[str, typer.Argument(help="Run ID to export.")],
    out: Annotated[Path, typer.Option("--out", "-o", help="Output JSON file.")],
    db: Annotated[Path, typer.Option("--db", help="SQLite database path.")] = Path("trusteval.db"),
) -> None:
    """Export a run's scores to a compact JSON snapshot for CI (`gate --baseline-file`)."""
    store = SQLiteStore(db)
    try:
        try:
            payload = store.export_run(run_id)
        except KeyError as exc:
            typer.echo(f"Export error: {exc}", err=True)
            raise typer.Exit(code=EXIT_ERROR) from exc
    finally:
        store.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    typer.echo(f"Exported run {run_id} ({len(payload['cases'])} cases) -> {out}")


def _gate_exit_code(decisions: list[GateDecision]) -> int:
    if any(d.status is GateStatus.FAIL for d in decisions):
        return EXIT_FAIL
    if any(d.status is GateStatus.INCONCLUSIVE for d in decisions):
        return EXIT_INCONCLUSIVE
    return EXIT_PASS


@app.command()
def gate(
    baseline: Annotated[
        str | None, typer.Option("--baseline", "-b", help="Baseline run ID.")
    ] = None,
    candidate: Annotated[
        str | None, typer.Option("--candidate", "-c", help="Candidate run ID.")
    ] = None,
    baseline_file: Annotated[
        Path | None,
        typer.Option("--baseline-file", help="Exported baseline run JSON (CI-friendly)."),
    ] = None,
    candidate_file: Annotated[
        Path | None,
        typer.Option("--candidate-file", help="Exported candidate run JSON (CI-friendly)."),
    ] = None,
    evaluators: Annotated[
        list[str] | None,
        typer.Option("--evaluator", "-e", help="Evaluator(s) to gate on (Holm-corrected)."),
    ] = None,
    db: Annotated[Path, typer.Option("--db", help="SQLite database path.")] = Path("trusteval.db"),
    alpha: Annotated[
        float,
        typer.Option("--alpha", min=0.001, max=0.25, help="Significance level."),
    ] = 0.05,
    max_regression: Annotated[
        float,
        typer.Option(
            "--max-regression",
            min=0.0,
            help="Max allowed negative delta before failing.",
        ),
    ] = 0.0,
    max_mde: Annotated[
        float,
        typer.Option(
            "--max-mde",
            min=0.0,
            help="MDE at 80%% power above which an inconclusive result is returned.",
        ),
    ] = 0.10,
    correction: Annotated[
        str,
        typer.Option("--correction", help="Multiplicity correction: 'holm' or 'none'."),
    ] = "holm",
    markdown_out: Annotated[
        Path | None,
        typer.Option("--markdown-out", help="Optional path to write PR comment Markdown."),
    ] = None,
) -> None:
    """Gate candidate vs baseline. Exit 0=PASS, 1=FAIL, 2=error, 3=INCONCLUSIVE."""
    if (baseline_file is None) != (candidate_file is None):
        typer.echo("Provide both --baseline-file and --candidate-file.", err=True)
        raise typer.Exit(code=EXIT_ERROR)
    using_files = baseline_file is not None and candidate_file is not None
    if using_files and (baseline or candidate):
        typer.echo("Use either run IDs or export files, not both.", err=True)
        raise typer.Exit(code=EXIT_ERROR)
    if not using_files and (baseline is None or candidate is None):
        typer.echo(
            "Provide --baseline and --candidate, or --baseline-file and --candidate-file.", err=True
        )
        raise typer.Exit(code=EXIT_ERROR)

    eval_names = evaluators or ["exact_match"]
    decisions: list[GateDecision] = []
    try:
        if using_files:
            assert baseline_file is not None and candidate_file is not None
            decisions = evaluate_gate_files(
                baseline_file=baseline_file,
                candidate_file=candidate_file,
                evaluators=eval_names,
                alpha=alpha,
                max_regression=max_regression,
                max_mde=max_mde,
                correction=correction,
            )
        else:
            assert baseline is not None and candidate is not None
            store = SQLiteStore(db)
            try:
                decisions = evaluate_gate_multi(
                    store,
                    baseline_run_id=baseline,
                    candidate_run_id=candidate,
                    evaluators=eval_names,
                    alpha=alpha,
                    max_regression=max_regression,
                    max_mde=max_mde,
                    correction=correction,
                )
            finally:
                store.close()
    except (ValueError, OSError, KeyError, json.JSONDecodeError) as exc:
        typer.echo(f"Gate error: {exc}", err=True)
        raise typer.Exit(code=EXIT_ERROR) from exc

    md = format_gate_markdown(decisions)
    if markdown_out is not None:
        markdown_out.parent.mkdir(parents=True, exist_ok=True)
        markdown_out.write_text(md, encoding="utf-8")
    typer.echo(md)
    code = _gate_exit_code(decisions)
    if code != EXIT_PASS:
        raise typer.Exit(code=code)
