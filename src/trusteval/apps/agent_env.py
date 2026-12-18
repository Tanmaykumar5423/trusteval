"""Mock-tool agent environment (calendar, search, files) with trace capture."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from trusteval.adapters import TargetResponse
from trusteval.models import Case, Trace, TraceStep


class ToolExecutionError(RuntimeError):
    """Deterministic injected tool failure (used to test retry/recovery behavior)."""


@dataclass
class MockToolEnv:
    """Deterministic in-memory environment for calendar, search, and file operations."""

    calendar: list[dict[str, str]] = field(default_factory=list)
    files: dict[str, str] = field(default_factory=dict)
    docs: dict[str, str] = field(
        default_factory=lambda: {
            "fastapi_status": "Default FastAPI status code is 200 OK; 201 is Created.",
            "fastapi_bg": "BackgroundTasks comes from Starlette and runs after the response.",
            "trusteval_policy": "Never trust an LLM judge until you have measured it.",
        }
    )
    # Deterministic fault injection: tool name -> queue of error messages. Each call consumes
    # the next message and fails before mutating state; later calls succeed.
    tool_errors: dict[str, list[str]] = field(default_factory=dict)
    steps: list[TraceStep] = field(default_factory=list)

    def call_tool(self, name: str, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        queued = self.tool_errors.get(name)
        if queued:
            message = str(queued.pop(0))
            self.steps.append(
                TraceStep(
                    kind="tool_call",
                    name=name,
                    input=dict(kwargs),
                    output={"error": message},
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
            )
            raise ToolExecutionError(message)

        if name == "calendar_create":
            event = {
                "title": str(kwargs["title"]),
                "date": str(kwargs["date"]),
                "time": str(kwargs.get("time", "09:00")),
            }
            self.calendar.append(event)
            result: Any = {"created": event}
        elif name == "calendar_list":
            date_filter = kwargs.get("date")
            result = [e for e in self.calendar if date_filter is None or e["date"] == date_filter]
        elif name == "calendar_delete":
            date_filter = kwargs.get("date")
            title_filter = kwargs.get("title")
            keep: list[dict[str, str]] = []
            removed: list[dict[str, str]] = []
            for e in self.calendar:
                matches_date = date_filter is None or e["date"] == str(date_filter)
                matches_title = title_filter is None or e["title"] == str(title_filter)
                if matches_date and matches_title:
                    removed.append(e)
                else:
                    keep.append(e)
            self.calendar = keep
            result = {"deleted": len(removed)}
        elif name == "search_docs":
            q = str(kwargs["query"]).lower()
            result = {k: v for k, v in self.docs.items() if q in k.lower() or q in v.lower()}
        elif name == "file_write":
            path = str(kwargs["path"])
            content = str(kwargs["content"])
            self.files[path] = content
            result = {"written": path, "bytes": len(content)}
        elif name == "file_read":
            path = str(kwargs["path"])
            result = self.files.get(path)
        elif name == "weather_lookup":
            # Distractor tool: deterministic, unrelated to task end states.
            city = str(kwargs.get("city", "unknown"))
            result = {"city": city, "forecast": "Sunny, 22C"}
        else:
            raise ValueError(f"Unknown tool: {name}")

        latency_ms = (time.perf_counter() - t0) * 1000.0
        self.steps.append(
            TraceStep(
                kind="tool_call",
                name=name,
                input=dict(kwargs),
                output=result,
                latency_ms=latency_ms,
            )
        )
        return result

    def end_state(self) -> dict[str, Any]:
        return {
            "calendar": list(self.calendar),
            "files": dict(self.files),
        }


class AgentApp:
    """Wraps an agent policy `policy(case, env) -> str` and captures tool traces + end state."""

    def __init__(self, policy: Callable[[Case, MockToolEnv], str]) -> None:
        self.policy = policy

    async def generate(self, case: Case) -> TargetResponse:
        cfg = case.metadata.get("env_config")
        env_kwargs: dict[str, Any] = {}
        if isinstance(cfg, dict):
            for key in ("calendar", "files", "docs", "tool_errors"):
                if key in cfg:
                    env_kwargs[key] = cfg[key]
        env = MockToolEnv(**env_kwargs)
        t0 = time.perf_counter()
        output = self.policy(case, env)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        trace = Trace(
            steps=list(env.steps),
            metadata={"end_state": env.end_state()},
        )
        return TargetResponse(output=output, latency_ms=latency_ms, trace=trace)


TOOL_DOCS = (
    "Available tools (call one per turn):\n"
    '- calendar_create: {"title": string, "date": "YYYY-MM-DD", "time": "HH:MM" '
    "(optional, default 09:00)}\n"
    '- calendar_list: {"date": "YYYY-MM-DD" (optional)}\n'
    '- calendar_delete: {"date": "YYYY-MM-DD" (optional), "title": string (optional)} '
    "-> deletes matching events\n"
    '- search_docs: {"query": string}  -> returns matching policy docs as a dict\n'
    '- file_write: {"path": string, "content": string}\n'
    '- file_read: {"path": string}\n'
    '- weather_lookup: {"city": string}  -> unrelated distractor tool; do not call unless '
    "the task explicitly asks for weather"
)

AGENT_SYSTEM_PROMPT = (
    "You are a precise tool-using assistant. Solve the task by calling the available "
    "tools, then stop. Respond with ONLY one JSON object per turn: either "
    '{"tool": "<name>", "args": {...}} to call a tool, or {"final": "<short answer>"} '
    "when the task is complete. Do not invent tool names or arguments. "
    "Use the exact titles, dates, and paths from the task. If a tool returns an error, "
    "you may retry it once if the error looks temporary (e.g. 503). If the task is "
    "ambiguous or missing a required date, time, title, or path, do NOT guess and do NOT "
    'call a tool: finish with {"final": "..."} asking for the missing detail.\n\n' + TOOL_DOCS
)


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Parse the first JSON object in a model reply, tolerating code fences/prose."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            return None
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None


class ToolCallingLLMPolicy:
    """Real LLM tool-calling policy over MockToolEnv using a JSON tool protocol.

    `complete_fn(messages) -> str` is injected so tests can use a scripted client
    while experiments use a LiteLLM/Gemini model.
    """

    def __init__(
        self,
        complete_fn: Callable[[list[dict[str, str]]], str],
        *,
        max_steps: int = 6,
        system_prompt: str = AGENT_SYSTEM_PROMPT,
    ) -> None:
        self.complete_fn = complete_fn
        self.max_steps = max_steps
        self.system_prompt = system_prompt

    def __call__(self, case: Case, env: MockToolEnv) -> str:
        messages: list[dict[str, str]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": f"Task: {case.input}"},
        ]
        for _ in range(self.max_steps):
            reply = self.complete_fn(messages)
            data = _extract_json_object(reply)
            if data is None:
                messages.append({"role": "assistant", "content": reply})
                messages.append(
                    {
                        "role": "user",
                        "content": 'Invalid response: return ONLY JSON like {"tool": ...} or '
                        '{"final": "..."}.',
                    }
                )
                continue
            if "final" in data:
                return str(data["final"])
            tool = data.get("tool")
            args = data.get("args") or {}
            if not isinstance(tool, str) or not isinstance(args, dict):
                messages.append({"role": "assistant", "content": reply})
                messages.append(
                    {"role": "user", "content": "Error: use {'tool': name, 'args': {...}}."}
                )
                continue
            try:
                result = env.call_tool(tool, **args)
                observation = json.dumps(result, ensure_ascii=False, default=str)
            except Exception as exc:
                observation = json.dumps({"error": str(exc)})
            messages.append({"role": "assistant", "content": reply})
            messages.append({"role": "user", "content": f"Observation: {observation}"})
        return "Reached maximum steps without a final answer."
