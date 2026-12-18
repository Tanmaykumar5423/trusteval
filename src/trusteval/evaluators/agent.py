"""Agent evaluators: deterministic end-state task success, tool-call accuracy, and efficiency."""

from __future__ import annotations

from typing import Any

from trusteval.evaluators.base import BaseEvaluator
from trusteval.models import Case, Score, ScoreStatus, Trace


class AgentTaskSuccessEvaluator(BaseEvaluator):
    """Checks deterministic end-state assertions in `case.metadata['expected_state']`."""

    name = "agent_task_success"
    version = "0.1.0"

    def evaluate(self, case: Case, output: str, trace: Trace | None = None) -> Score:
        expected = case.metadata.get("expected_state")
        if not isinstance(expected, dict) or trace is None:
            return Score(
                evaluator=self.name,
                evaluator_version=self.version,
                status=ScoreStatus.SKIPPED,
                rationale="Missing expected_state or agent trace",
            )
        end_state: dict[str, Any] = trace.metadata.get("end_state", {})
        tool_steps = [s for s in trace.steps if s.kind == "tool_call"]

        forbidden = expected.get("forbidden_tools")
        if isinstance(forbidden, list) and forbidden:
            forbidden_set = {str(x) for x in forbidden}
            used = sorted({str(s.name) for s in tool_steps if str(s.name) in forbidden_set})
            if used:
                return Score(
                    evaluator=self.name,
                    evaluator_version=self.version,
                    value=0.0,
                    label="fail",
                    rationale=f"Used forbidden tool(s): {used}",
                )

        if expected.get("no_tool_calls") and tool_steps:
            return Score(
                evaluator=self.name,
                evaluator_version=self.version,
                value=0.0,
                label="fail",
                rationale=f"Expected no tool calls but saw {len(tool_steps)}",
            )

        final_any = expected.get("final_contains_any")
        if isinstance(final_any, list) and final_any:
            lowered = output.lower()
            if not any(str(token).lower() in lowered for token in final_any):
                return Score(
                    evaluator=self.name,
                    evaluator_version=self.version,
                    value=0.0,
                    label="fail",
                    rationale=f"Final answer did not mention any of {final_any}: {output[:160]}",
                )

        # Check expected calendar events
        for exp_evt in expected.get("calendar_contains", []):
            actual_cal = end_state.get("calendar", [])
            if not any(all(e.get(k) == v for k, v in exp_evt.items()) for e in actual_cal):
                return Score(
                    evaluator=self.name,
                    evaluator_version=self.version,
                    value=0.0,
                    label="fail",
                    rationale=f"Missing expected calendar event: {exp_evt}",
                )

        # Optional exact event count (to catch spurious extra bookings in distractor tasks)
        exact_count = expected.get("calendar_exact_count")
        if isinstance(exact_count, int):
            actual_cal = end_state.get("calendar", [])
            if len(actual_cal) != exact_count:
                return Score(
                    evaluator=self.name,
                    evaluator_version=self.version,
                    value=0.0,
                    label="fail",
                    rationale=f"Expected {exact_count} calendar events, found {len(actual_cal)}",
                )

        # Optional exact file content check (for multi-step copying tasks)
        for path, exact in expected.get("files_equal", {}).items():
            actual_files: dict[str, str] = end_state.get("files", {})
            if actual_files.get(path) != str(exact):
                return Score(
                    evaluator=self.name,
                    evaluator_version=self.version,
                    value=0.0,
                    label="fail",
                    rationale=f"File '{path}' missing or not equal to expected content",
                )

        # Check expected files and substrings
        actual_files = end_state.get("files", {})
        for path, substr in expected.get("files_contain", {}).items():
            if path not in actual_files or str(substr) not in actual_files[path]:
                return Score(
                    evaluator=self.name,
                    evaluator_version=self.version,
                    value=0.0,
                    label="fail",
                    rationale=f"File '{path}' missing or does not contain '{substr}'",
                )

        return Score(
            evaluator=self.name,
            evaluator_version=self.version,
            value=1.0,
            label="pass",
            rationale="All deterministic end-state assertions passed",
        )


class ToolCallAccuracyEvaluator(BaseEvaluator):
    """Checks whether expected tool calls and required arguments appear in trace.steps."""

    name = "agent_tool_accuracy"
    version = "0.1.0"

    def evaluate(self, case: Case, output: str, trace: Trace | None = None) -> Score:
        expected_tools = case.metadata.get("expected_tools")
        if not isinstance(expected_tools, list) or trace is None:
            return Score(
                evaluator=self.name,
                evaluator_version=self.version,
                status=ScoreStatus.SKIPPED,
                rationale="Missing expected_tools or agent trace",
            )
        # Only successful tool calls count; injected errors are in trace steps with error output.
        tool_steps = [
            s
            for s in trace.steps
            if s.kind == "tool_call" and not (isinstance(s.output, dict) and "error" in s.output)
        ]
        matched = 0
        for req in expected_tools:
            req_name = req["name"] if isinstance(req, dict) else str(req)
            req_args = req.get("args", {}) if isinstance(req, dict) else {}
            if any(
                s.name == req_name and all(s.input.get(k) == v for k, v in req_args.items())
                for s in tool_steps
            ):
                matched += 1

        # No tools expected: any successful tool call is a spurious action.
        acc = matched / len(expected_tools) if expected_tools else (1.0 if not tool_steps else 0.0)
        return Score(
            evaluator=self.name,
            evaluator_version=self.version,
            value=round(acc, 6),
            label="pass" if acc == 1.0 else "fail",
            rationale=f"Matched {matched}/{len(expected_tools)} expected tool calls"
            + (f"; {len(tool_steps)} unexpected successful call(s)" if not expected_tools else ""),
        )


class TrajectoryEfficiencyEvaluator(BaseEvaluator):
    """Scores `min(1.0, optimal_steps / actual_steps)` to penalize redundant tool loops."""

    name = "agent_efficiency"
    version = "0.1.0"

    def evaluate(self, case: Case, output: str, trace: Trace | None = None) -> Score:
        optimal = case.metadata.get("optimal_steps")
        if not isinstance(optimal, int) or optimal <= 0 or trace is None:
            return Score(
                evaluator=self.name,
                evaluator_version=self.version,
                status=ScoreStatus.SKIPPED,
                rationale="Missing optimal_steps or agent trace",
            )
        actual = sum(1 for s in trace.steps if s.kind == "tool_call")
        if actual == 0:
            return Score(
                evaluator=self.name,
                evaluator_version=self.version,
                value=0.0,
                label="fail",
                rationale="Agent made 0 tool calls",
            )
        eff = min(1.0, optimal / actual)
        return Score(
            evaluator=self.name,
            evaluator_version=self.version,
            value=round(eff, 6),
            label="pass" if eff >= 0.75 else "fail",
            rationale=f"actual_steps={actual}, optimal_steps={optimal}",
        )
