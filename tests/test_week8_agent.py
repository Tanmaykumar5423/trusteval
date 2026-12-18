"""Week 8 tests: scripted good and bad agent trajectories."""

from __future__ import annotations

import asyncio
import contextlib

from trusteval.apps import AgentApp, MockToolEnv
from trusteval.evaluators.agent import (
    AgentTaskSuccessEvaluator,
    ToolCallAccuracyEvaluator,
    TrajectoryEfficiencyEvaluator,
)
from trusteval.models import Case


def _make_task() -> Case:
    return Case(
        id="ag-1",
        input=(
            "Look up FastAPI default status code, save to notes/status.md, "
            "and schedule a review on 2026-12-01."
        ),
        metadata={
            "expected_state": {
                "calendar_contains": [{"title": "Status Review", "date": "2026-12-01"}],
                "files_contain": {"notes/status.md": "200 OK"},
            },
            "expected_tools": [
                {"name": "search_docs", "args": {"query": "status"}},
                {"name": "file_write", "args": {"path": "notes/status.md"}},
                {"name": "calendar_create", "args": {"date": "2026-12-01"}},
            ],
            "optimal_steps": 3,
        },
    )


def test_good_trajectory_passes_all_agent_evaluators() -> None:
    def good_policy(case: Case, env: MockToolEnv) -> str:
        docs = env.call_tool("search_docs", query="status")
        env.call_tool("file_write", path="notes/status.md", content=docs["fastapi_status"])
        env.call_tool("calendar_create", title="Status Review", date="2026-12-01", time="10:00")
        return "Done."

    case = _make_task()
    resp = asyncio.run(AgentApp(good_policy).generate(case))
    assert AgentTaskSuccessEvaluator().evaluate(case, resp.output, resp.trace).value == 1.0
    assert ToolCallAccuracyEvaluator().evaluate(case, resp.output, resp.trace).value == 1.0
    assert TrajectoryEfficiencyEvaluator().evaluate(case, resp.output, resp.trace).value == 1.0


def test_bad_trajectory_fails_task_accuracy_and_efficiency() -> None:
    def bad_policy(case: Case, env: MockToolEnv) -> str:
        # Loops redundantly, skips file_write, schedules wrong date
        for _ in range(4):
            env.call_tool("search_docs", query="status")
        env.call_tool("calendar_create", title="Status Review", date="2026-12-02")
        return "Done."

    case = _make_task()
    resp = asyncio.run(AgentApp(bad_policy).generate(case))
    assert AgentTaskSuccessEvaluator().evaluate(case, resp.output, resp.trace).value == 0.0
    tool_score = ToolCallAccuracyEvaluator().evaluate(case, resp.output, resp.trace)
    assert tool_score.value is not None
    assert tool_score.value < 1.0
    eff_score = TrajectoryEfficiencyEvaluator().evaluate(case, resp.output, resp.trace)
    assert eff_score.value is not None
    assert eff_score.value == 3 / 5


def test_hard_agent_assertions_and_error_recovery() -> None:
    """Hard-task checks: forbidden tools, no-tool-call, exact count, error steps, retries."""
    from trusteval.apps.agent_env import ToolExecutionError
    from trusteval.models import ScoreStatus

    # 1. No-tool subtask: a tool call fails both task success and (empty) tool accuracy.
    ask_case = Case(
        id="ag-ask",
        input="Schedule a review. (missing date)",
        metadata={
            "expected_state": {
                "no_tool_calls": True,
                "final_contains_any": ["date", "when"],
            },
            "expected_tools": [],
            "optimal_steps": 0,
        },
    )

    def overeager(case: Case, env: MockToolEnv) -> str:
        env.call_tool("calendar_create", title="Review", date="2026-12-01")
        return "Scheduled."

    resp = asyncio.run(AgentApp(overeager).generate(ask_case))
    assert AgentTaskSuccessEvaluator().evaluate(ask_case, resp.output, resp.trace).value == 0.0
    assert ToolCallAccuracyEvaluator().evaluate(ask_case, resp.output, resp.trace).value == 0.0
    assert (
        TrajectoryEfficiencyEvaluator().evaluate(ask_case, resp.output, resp.trace).status
        == ScoreStatus.SKIPPED
    )

    def asks_back(case: Case, env: MockToolEnv) -> str:
        return "What date should I schedule the review for?"

    resp = asyncio.run(AgentApp(asks_back).generate(ask_case))
    assert AgentTaskSuccessEvaluator().evaluate(ask_case, resp.output, resp.trace).value == 1.0
    assert ToolCallAccuracyEvaluator().evaluate(ask_case, resp.output, resp.trace).value == 1.0
    eff = TrajectoryEfficiencyEvaluator().evaluate(ask_case, resp.output, resp.trace)
    assert eff.status == ScoreStatus.SKIPPED

    # 2. Forbidden tool (cleanup task must not create a new event).
    cleanup_case = Case(
        id="ag-clean",
        input="Remove the cancelled meeting, do not book anything new.",
        metadata={
            "expected_state": {
                "forbidden_tools": ["calendar_create"],
                "calendar_exact_count": 0,
            },
            "expected_tools": [{"name": "calendar_delete", "args": {"title": "Cancelled"}}],
            "optimal_steps": 1,
        },
    )

    def books_anyway(case: Case, env: MockToolEnv) -> str:
        env.call_tool("calendar_delete", title="Cancelled")
        env.call_tool("calendar_create", title="Replacement", date="2026-12-01")
        return "Done."

    resp = asyncio.run(AgentApp(books_anyway).generate(cleanup_case))
    score = AgentTaskSuccessEvaluator().evaluate(cleanup_case, resp.output, resp.trace)
    assert score.value == 0.0 and "forbidden" in (score.rationale or "").lower()

    # 3. Exact file equality and calendar count.
    copy_case = Case(
        id="ag-copy",
        input="Copy notes/a.md to notes/b.md.",
        metadata={
            "expected_state": {
                "files_equal": {"notes/b.md": "exact body"},
                "calendar_exact_count": 0,
            },
            "expected_tools": [{"name": "file_write", "args": {"path": "notes/b.md"}}],
            "optimal_steps": 2,
        },
    )

    def wrong_copy(case: Case, env: MockToolEnv) -> str:
        env.call_tool("file_write", path="notes/b.md", content="exact body plus extra")
        return "Copied."

    resp = asyncio.run(AgentApp(wrong_copy).generate(copy_case))
    assert AgentTaskSuccessEvaluator().evaluate(copy_case, resp.output, resp.trace).value == 0.0

    def right_copy(case: Case, env: MockToolEnv) -> str:
        env.call_tool("file_write", path="notes/b.md", content="exact body")
        return "Copied."

    resp = asyncio.run(AgentApp(right_copy).generate(copy_case))
    assert AgentTaskSuccessEvaluator().evaluate(copy_case, resp.output, resp.trace).value == 1.0

    # 4. Injected tool error: logged with error output, ignored by tool accuracy, retry passes.
    retry_case = Case(
        id="ag-retry",
        input="Schedule the review on 2026-12-01.",
        metadata={
            "env_config": {"tool_errors": {"calendar_create": ["503 temporary outage"]}},
            "expected_state": {"calendar_contains": [{"title": "Review", "date": "2026-12-01"}]},
            "expected_tools": [{"name": "calendar_create", "args": {"date": "2026-12-01"}}],
            "optimal_steps": 1,
        },
    )

    def retry_once(case: Case, env: MockToolEnv) -> str:
        try:
            env.call_tool("calendar_create", title="Review", date="2026-12-01")
        except ToolExecutionError:
            env.call_tool("calendar_create", title="Review", date="2026-12-01")
        return "Scheduled."

    resp = asyncio.run(AgentApp(retry_once).generate(retry_case))
    assert resp.trace is not None
    assert len(resp.trace.steps) == 2
    assert resp.trace.steps[0].output == {"error": "503 temporary outage"}
    assert resp.trace.metadata["end_state"]["calendar"] == [
        {"title": "Review", "date": "2026-12-01", "time": "09:00"}
    ]
    assert AgentTaskSuccessEvaluator().evaluate(retry_case, resp.output, resp.trace).value == 1.0
    assert ToolCallAccuracyEvaluator().evaluate(retry_case, resp.output, resp.trace).value == 1.0

    # Error-only trajectory for empty expected_tools: no successful call -> accuracy passes.
    error_only_case = Case(
        id="ag-err-only",
        input="Ask instead of guessing.",
        metadata={
            "env_config": {"tool_errors": {"weather_lookup": ["timeout"]}},
            "expected_state": {"no_tool_calls": True, "final_contains_any": ["date"]},
            "expected_tools": [],
        },
    )

    def calls_and_errors(case: Case, env: MockToolEnv) -> str:
        with contextlib.suppress(ToolExecutionError):
            env.call_tool("weather_lookup", city="Boston")
        return "Please provide the date."

    resp = asyncio.run(AgentApp(calls_and_errors).generate(error_only_case))
    assert (
        ToolCallAccuracyEvaluator().evaluate(error_only_case, resp.output, resp.trace).value == 1.0
    )
    # But task success still sees the tool step and fails the no-tool requirement.
    assert (
        AgentTaskSuccessEvaluator().evaluate(error_only_case, resp.output, resp.trace).value == 0.0
    )
