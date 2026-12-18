"""Async evaluation runner with bounded concurrency, budget cap, and resume support."""

from __future__ import annotations

import asyncio
import hashlib
import subprocess
import uuid
from datetime import UTC, datetime

from trusteval.adapters import TargetAdapter
from trusteval.dataset import LoadedDataset
from trusteval.evaluators.base import Evaluator
from trusteval.models import Case, OutputRecord, RunConfig, RunRecord
from trusteval.store import SQLiteStore


class BudgetExceededError(RuntimeError):
    """Raised when cumulative run spend exceeds RunConfig.max_budget_usd."""


def _get_git_sha() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or None
    except Exception:
        return None


def _hash_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


async def run_evaluation(
    *,
    dataset: LoadedDataset,
    target: TargetAdapter,
    evaluators: list[Evaluator],
    config: RunConfig,
    store: SQLiteStore,
    resume_run_id: str | None = None,
) -> RunRecord:
    """Execute target + evaluators concurrently, persisting incrementally for safe resume."""
    dataset_id = store.upsert_dataset(dataset)
    config_hash = _hash_str(config.model_dump_json())

    if resume_run_id is not None:
        existing = store.get_run(resume_run_id)
        if existing is None:
            raise KeyError(f"Cannot resume unknown run_id: {resume_run_id}")
        run_id = resume_run_id
        total_cost = float(existing["cost_usd"])
        completed_ids = store.get_completed_case_ids(run_id)
        run = RunRecord(
            id=run_id,
            config_hash=str(existing["config_hash"]),
            dataset_hash=str(existing["dataset_hash"]),
            git_sha=existing.get("git_sha"),
            target=str(existing["target"]),
            model=str(existing["model"]),
            status="running",
            cost_usd=total_cost,
            started_at=datetime.fromisoformat(str(existing["started_at"])),
        )
        store.update_run_status(run_id, "running", total_cost)
    else:
        run_id = uuid.uuid4().hex[:12]
        total_cost = 0.0
        completed_ids = set()
        run = RunRecord(
            id=run_id,
            config_hash=config_hash,
            dataset_hash=dataset.content_hash,
            git_sha=_get_git_sha(),
            target=config.target,
            model=config.model,
            status="running",
            cost_usd=0.0,
            started_at=datetime.now(UTC),
        )
        store.create_run(run, dataset_id)

    pending_cases = [c for c in dataset.cases if c.id not in completed_ids]
    lock = asyncio.Lock()
    stop_event = asyncio.Event()

    queue: asyncio.Queue[Case] = asyncio.Queue()
    for c in pending_cases:
        queue.put_nowait(c)

    async def _worker() -> None:
        nonlocal total_cost
        while not stop_event.is_set():
            try:
                case = queue.get_nowait()
            except asyncio.QueueEmpty:
                break

            async with lock:
                if config.max_budget_usd > 0 and total_cost >= config.max_budget_usd:
                    stop_event.set()
                    raise BudgetExceededError(
                        f"Run {run_id} reached budget cap ${config.max_budget_usd:.4f}"
                    )

            try:
                resp = await target.generate(case)
            except Exception:
                stop_event.set()
                raise

            output_id = f"{run_id}:{case.id}"
            out_record = OutputRecord(
                id=output_id,
                run_id=run_id,
                case_id=case.id,
                output=resp.output,
                output_hash=_hash_str(resp.output),
                trace=resp.trace,
                latency_ms=resp.latency_ms,
                tokens_in=resp.tokens_in,
                tokens_out=resp.tokens_out,
                cost_usd=resp.cost_usd,
            )

            scores = []
            case_cost = resp.cost_usd
            for ev in evaluators:
                score = await asyncio.to_thread(ev.evaluate, case, resp.output, resp.trace)
                scores.append((f"{output_id}:{ev.name}:{ev.version}", score))
                case_cost += score.cost_usd

            async with lock:
                store.save_output(out_record)
                for score_id, score in scores:
                    store.save_score(score_id, output_id, score)
                total_cost += case_cost
                store.update_run_status(run_id, "running", total_cost)

            queue.task_done()

    worker_count = min(config.concurrency, len(pending_cases)) if pending_cases else 0
    try:
        if worker_count > 0:
            tasks = [asyncio.create_task(_worker()) for _ in range(worker_count)]
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
            for t in done:
                if t.exception():
                    stop_event.set()
                    for p in pending:
                        p.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
                    raise t.exception()  # type: ignore[misc]
        run.status = "completed"
        run.cost_usd = total_cost
        store.update_run_status(run_id, "completed", total_cost)
    except BudgetExceededError:
        run.status = "budget_exceeded"
        run.cost_usd = total_cost
        store.update_run_status(run_id, "budget_exceeded", total_cost)
        raise
    except Exception:
        run.status = "failed"
        run.cost_usd = total_cost
        store.update_run_status(run_id, "failed", total_cost)
        raise

    return run
