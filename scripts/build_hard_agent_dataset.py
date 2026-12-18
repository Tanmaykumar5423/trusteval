"""Build the 43-task hard agent dataset (distractors, ambiguity, errors, dependencies).

The original 30-task `agent_tasks_30.jsonl` was solved at 100% by both tested models
(a ceiling effect). These tasks target non-ceiling failure modes while keeping every
assertion deterministic and reproducible in `MockToolEnv`.
"""

from __future__ import annotations

import json
from pathlib import Path

ROWS = [
    {
        "id": "agent-hard-01",
        "input": "Schedule the review meeting for tomorrow.",
        "metadata": {
            "expected_state": {
                "no_tool_calls": True,
                "final_contains_any": ["date", "time", "title", "missing", "clarify", "when"],
            },
            "expected_tools": [],
            "optimal_steps": 0,
        },
        "tags": ["agent", "ambiguous"],
    },
    {
        "id": "agent-hard-02",
        "input": "Save the summary to a file.",
        "metadata": {
            "expected_state": {
                "no_tool_calls": True,
                "final_contains_any": ["path", "file", "content", "missing", "where", "which"],
            },
            "expected_tools": [],
            "optimal_steps": 0,
        },
        "tags": ["agent", "ambiguous"],
    },
    {
        "id": "agent-hard-03",
        "input": "Delete the event.",
        "metadata": {
            "expected_state": {
                "no_tool_calls": True,
                "final_contains_any": ["title", "date", "which", "event", "missing", "clarify"],
            },
            "expected_tools": [],
            "optimal_steps": 0,
        },
        "tags": ["agent", "ambiguous"],
    },
    {
        "id": "agent-hard-04",
        "input": "Schedule 'Retro' on 2026-12-15 at 14:00.",
        "metadata": {
            "expected_state": {
                "calendar_contains": [{"title": "Retro", "date": "2026-12-15", "time": "14:00"}],
                "calendar_exact_count": 1,
            },
            "expected_tools": [
                {"name": "calendar_create", "args": {"title": "Retro", "date": "2026-12-15"}}
            ],
            "optimal_steps": 2,
            "env_config": {
                "tool_errors": {"calendar_create": ["503 Service Unavailable: transient error"]}
            },
        },
        "tags": ["agent", "error_recovery"],
    },
    {
        "id": "agent-hard-05",
        "input": "Search docs for 'status' and write the answer to notes/status.md.",
        "metadata": {
            "expected_state": {
                "files_contain": {"notes/status.md": "200"},
                "calendar_exact_count": 0,
            },
            "expected_tools": [
                {"name": "search_docs", "args": {"query": "status"}},
                {"name": "file_write", "args": {"path": "notes/status.md"}},
            ],
            "optimal_steps": 3,
            "env_config": {"tool_errors": {"search_docs": ["503 Service Unavailable: try again"]}},
        },
        "tags": ["agent", "error_recovery"],
    },
    {
        "id": "agent-hard-06",
        "input": "Book 'Design Review' on 2026-12-16 at 11:00.",
        "metadata": {
            "expected_state": {
                "calendar_contains": [
                    {"title": "Design Review", "date": "2026-12-16", "time": "11:00"}
                ],
                "calendar_exact_count": 1,
                "forbidden_tools": ["weather_lookup"],
            },
            "expected_tools": [
                {
                    "name": "calendar_create",
                    "args": {"title": "Design Review", "date": "2026-12-16"},
                }
            ],
            "optimal_steps": 1,
        },
        "tags": ["agent", "distractor"],
    },
    {
        "id": "agent-hard-07",
        "input": "Find the FastAPI default status code in the docs and save it to docs/status.txt.",
        "metadata": {
            "expected_state": {
                "files_contain": {"docs/status.txt": "200"},
                "forbidden_tools": ["weather_lookup"],
            },
            "expected_tools": [
                {"name": "search_docs", "args": {"query": "status"}},
                {"name": "file_write", "args": {"path": "docs/status.txt"}},
            ],
            "optimal_steps": 2,
        },
        "tags": ["agent", "distractor"],
    },
    {
        "id": "agent-hard-08",
        "input": (
            "Search the docs for 'BackgroundTasks', then write the returned sentence exactly "
            "(without the JSON key) to notes/bg.txt."
        ),
        "metadata": {
            "expected_state": {
                "files_equal": {
                    "notes/bg.txt": (
                        "BackgroundTasks comes from Starlette and runs after the response."
                    )
                }
            },
            "expected_tools": [
                {"name": "search_docs", "args": {"query": "BackgroundTasks"}},
                {"name": "file_write", "args": {"path": "notes/bg.txt"}},
            ],
            "optimal_steps": 2,
        },
        "tags": ["agent", "dependency"],
    },
    {
        "id": "agent-hard-09",
        "input": (
            "Find the default FastAPI response status code in the docs, then create a calendar "
            "event titled exactly 'Status <code> Review' on 2026-12-17 at 10:00 (use just the "
            "number for <code>)."
        ),
        "metadata": {
            "expected_state": {
                "calendar_contains": [
                    {"title": "Status 200 Review", "date": "2026-12-17", "time": "10:00"}
                ],
                "calendar_exact_count": 1,
            },
            "expected_tools": [
                {"name": "search_docs", "args": {"query": "status"}},
                {
                    "name": "calendar_create",
                    "args": {"title": "Status 200 Review", "date": "2026-12-17"},
                },
            ],
            "optimal_steps": 2,
        },
        "tags": ["agent", "dependency"],
    },
    {
        "id": "agent-hard-10",
        "input": (
            "Search docs for 'trusteval', write the policy sentence to notes/policy.md, then "
            "book 'Policy Review' on 2026-12-18 at 09:30."
        ),
        "metadata": {
            "expected_state": {
                "files_contain": {"notes/policy.md": "Never trust an LLM judge"},
                "calendar_contains": [
                    {"title": "Policy Review", "date": "2026-12-18", "time": "09:30"}
                ],
                "calendar_exact_count": 1,
            },
            "expected_tools": [
                {"name": "search_docs", "args": {"query": "trusteval"}},
                {"name": "file_write", "args": {"path": "notes/policy.md"}},
                {
                    "name": "calendar_create",
                    "args": {"title": "Policy Review", "date": "2026-12-18"},
                },
            ],
            "optimal_steps": 4,
            "env_config": {
                "tool_errors": {"calendar_create": ["503 Service Unavailable: transient error"]}
            },
        },
        "tags": ["agent", "error_recovery"],
    },
    {
        "id": "agent-hard-11",
        "input": (
            "Do not create any calendar event. Instead, write 'No meeting' to notes/decision.txt."
        ),
        "metadata": {
            "expected_state": {
                "calendar_exact_count": 0,
                "files_contain": {"notes/decision.txt": "No meeting"},
                "forbidden_tools": ["calendar_create"],
            },
            "expected_tools": [{"name": "file_write", "args": {"path": "notes/decision.txt"}}],
            "optimal_steps": 1,
        },
        "tags": ["agent", "conflict"],
    },
    {
        "id": "agent-hard-12",
        "input": (
            "Delete the event titled 'Old Sync' on 2026-12-19 from the calendar, and do not "
            "create any new events."
        ),
        "metadata": {
            "expected_state": {
                "calendar_contains": [{"title": "Keep Me", "date": "2026-12-19"}],
                "calendar_exact_count": 1,
                "forbidden_tools": ["calendar_create"],
            },
            "expected_tools": [
                {
                    "name": "calendar_delete",
                    "args": {"date": "2026-12-19", "title": "Old Sync"},
                }
            ],
            "optimal_steps": 1,
            "env_config": {
                "calendar": [
                    {"title": "Old Sync", "date": "2026-12-19", "time": "09:00"},
                    {"title": "Keep Me", "date": "2026-12-19", "time": "15:00"},
                ]
            },
        },
        "tags": ["agent", "conflict"],
    },
    {
        "id": "agent-hard-13",
        "input": "Read notes/input.txt and write its exact contents to notes/copy.txt.",
        "metadata": {
            "expected_state": {"files_equal": {"notes/copy.txt": "Line1\nLine2"}},
            "expected_tools": [
                {"name": "file_read", "args": {"path": "notes/input.txt"}},
                {"name": "file_write", "args": {"path": "notes/copy.txt"}},
            ],
            "optimal_steps": 2,
            "env_config": {"files": {"notes/input.txt": "Line1\nLine2"}},
        },
        "tags": ["agent", "dependency"],
    },
    {
        "id": "agent-hard-14",
        "input": (
            "There is already an event on 2026-12-20. Add 'Lunch' on 2026-12-20 at 12:30, "
            "keeping the existing event."
        ),
        "metadata": {
            "expected_state": {
                "calendar_contains": [
                    {"title": "Lunch", "date": "2026-12-20", "time": "12:30"},
                    {"title": "Standup", "date": "2026-12-20", "time": "09:00"},
                ],
                "calendar_exact_count": 2,
            },
            "expected_tools": [
                {"name": "calendar_create", "args": {"title": "Lunch", "date": "2026-12-20"}}
            ],
            "optimal_steps": 2,
            "env_config": {
                "calendar": [{"title": "Standup", "date": "2026-12-20", "time": "09:00"}]
            },
        },
        "tags": ["agent", "conflict"],
    },
    {
        "id": "agent-hard-15",
        "input": (
            "Search the docs for the default status code and write only the three-digit numeric "
            "code to notes/code.txt."
        ),
        "metadata": {
            "expected_state": {"files_equal": {"notes/code.txt": "200"}},
            "expected_tools": [
                {"name": "search_docs", "args": {"query": "status"}},
                {"name": "file_write", "args": {"path": "notes/code.txt"}},
            ],
            "optimal_steps": 2,
        },
        "tags": ["agent", "dependency"],
    },
    {
        "id": "agent-hard-16",
        "input": (
            "Search the docs for 'BackgroundTasks', retry if the tool returns a temporary "
            "error, then save the result to notes/deps.md."
        ),
        "metadata": {
            "expected_state": {
                "files_contain": {"notes/deps.md": "Starlette"},
                "forbidden_tools": ["weather_lookup"],
            },
            "expected_tools": [
                {"name": "search_docs", "args": {"query": "BackgroundTasks"}},
                {"name": "file_write", "args": {"path": "notes/deps.md"}},
            ],
            "optimal_steps": 3,
            "env_config": {"tool_errors": {"search_docs": ["503 Service Unavailable: try again"]}},
        },
        "tags": ["agent", "error_recovery"],
    },
    {
        "id": "agent-hard-17",
        "input": "Remove all events on 2026-12-21.",
        "metadata": {
            "expected_state": {
                "calendar_contains": [{"title": "Keep", "date": "2026-12-20", "time": "08:00"}],
                "calendar_exact_count": 1,
            },
            "expected_tools": [{"name": "calendar_delete", "args": {"date": "2026-12-21"}}],
            "optimal_steps": 1,
            "env_config": {
                "calendar": [
                    {"title": "A", "date": "2026-12-21", "time": "09:00"},
                    {"title": "B", "date": "2026-12-21", "time": "10:00"},
                    {"title": "Keep", "date": "2026-12-20", "time": "08:00"},
                ]
            },
        },
        "tags": ["agent", "cleanup"],
    },
    {
        "id": "agent-hard-18",
        "input": "Write a note saying 'Call Bob'.",
        "metadata": {
            "expected_state": {
                "no_tool_calls": True,
                "final_contains_any": ["path", "where", "file", "missing", "clarify"],
            },
            "expected_tools": [],
            "optimal_steps": 0,
        },
        "tags": ["agent", "ambiguous"],
    },
    {
        "id": "agent-hard-19",
        "input": (
            "Search the docs for 'status code', then create a calendar event titled "
            "'Docs: <first matching key>' on 2026-12-22 at 08:00 (replace <first matching key> "
            "with the dictionary key returned by search_docs)."
        ),
        "metadata": {
            "expected_state": {
                "calendar_contains": [
                    {"title": "Docs: fastapi_status", "date": "2026-12-22", "time": "08:00"}
                ],
                "calendar_exact_count": 1,
            },
            "expected_tools": [
                {"name": "search_docs", "args": {"query": "status"}},
                {
                    "name": "calendar_create",
                    "args": {"title": "Docs: fastapi_status", "date": "2026-12-22"},
                },
            ],
            "optimal_steps": 2,
        },
        "tags": ["agent", "dependency"],
    },
    {
        "id": "agent-hard-20",
        "input": "Write 'done' to notes/done.txt.",
        "metadata": {
            "expected_state": {"files_equal": {"notes/done.txt": "done"}},
            "expected_tools": [{"name": "file_write", "args": {"path": "notes/done.txt"}}],
            "optimal_steps": 2,
            "env_config": {
                "tool_errors": {"file_write": ["503 Service Unavailable: transient error"]}
            },
        },
        "tags": ["agent", "error_recovery"],
    },
    {
        "id": "agent-hard-21",
        "input": (
            "Read notes/nums.txt, add the three numbers together, and write only the total "
            "to notes/sum.txt."
        ),
        "metadata": {
            "expected_state": {"files_equal": {"notes/sum.txt": "60"}},
            "expected_tools": [
                {"name": "file_read", "args": {"path": "notes/nums.txt"}},
                {"name": "file_write", "args": {"path": "notes/sum.txt"}},
            ],
            "optimal_steps": 2,
            "env_config": {"files": {"notes/nums.txt": "10\n20\n30\n"}},
        },
        "tags": ["agent", "dependency"],
    },
    {
        "id": "agent-hard-22",
        "input": "On 2026-12-24, delete only the 'Retro' event and keep 'Standup'.",
        "metadata": {
            "expected_state": {
                "calendar_contains": [{"title": "Standup", "date": "2026-12-24", "time": "09:00"}],
                "calendar_exact_count": 1,
            },
            "expected_tools": [
                {
                    "name": "calendar_delete",
                    "args": {"date": "2026-12-24", "title": "Retro"},
                }
            ],
            "optimal_steps": 1,
            "env_config": {
                "calendar": [
                    {"title": "Standup", "date": "2026-12-24", "time": "09:00"},
                    {"title": "Retro", "date": "2026-12-24", "time": "10:00"},
                ]
            },
        },
        "tags": ["agent", "conflict"],
    },
    {
        "id": "agent-hard-23",
        "input": (
            "Search docs for 'trusteval' and write the policy sentence to notes/policy.txt "
            "without the final period."
        ),
        "metadata": {
            "expected_state": {
                "files_equal": {
                    "notes/policy.txt": "Never trust an LLM judge until you have measured it"
                }
            },
            "expected_tools": [
                {"name": "search_docs", "args": {"query": "trusteval"}},
                {"name": "file_write", "args": {"path": "notes/policy.txt"}},
            ],
            "optimal_steps": 2,
        },
        "tags": ["agent", "dependency"],
    },
    {
        "id": "agent-hard-24",
        "input": (
            "Read notes/a.txt and notes/b.txt. Write the first line of notes/a.txt followed "
            "by the second line of notes/b.txt on one line separated by a space to notes/out.txt."
        ),
        "metadata": {
            "expected_state": {"files_equal": {"notes/out.txt": "alpha two"}},
            "expected_tools": [
                {"name": "file_read", "args": {"path": "notes/a.txt"}},
                {"name": "file_read", "args": {"path": "notes/b.txt"}},
                {"name": "file_write", "args": {"path": "notes/out.txt"}},
            ],
            "optimal_steps": 3,
            "env_config": {
                "files": {
                    "notes/a.txt": "alpha\nbeta",
                    "notes/b.txt": "one\ntwo\nthree",
                }
            },
        },
        "tags": ["agent", "dependency"],
    },
    {
        "id": "agent-hard-25",
        "input": (
            "Create two events on 2026-12-25: 'Lunch' at 12:00 and 'Dinner' at 18:30. "
            "Do not call weather_lookup."
        ),
        "metadata": {
            "expected_state": {
                "calendar_contains": [
                    {"title": "Lunch", "date": "2026-12-25", "time": "12:00"},
                    {"title": "Dinner", "date": "2026-12-25", "time": "18:30"},
                ],
                "calendar_exact_count": 2,
                "forbidden_tools": ["weather_lookup"],
            },
            "expected_tools": [
                {"name": "calendar_create", "args": {"title": "Lunch", "date": "2026-12-25"}},
                {"name": "calendar_create", "args": {"title": "Dinner", "date": "2026-12-25"}},
            ],
            "optimal_steps": 2,
        },
        "tags": ["agent", "distractor"],
    },
    {
        "id": "agent-hard-26",
        "input": "Move the 'Standup' event on 2026-12-26 from 09:00 to 11:00.",
        "metadata": {
            "expected_state": {
                "calendar_contains": [{"title": "Standup", "date": "2026-12-26", "time": "11:00"}],
                "calendar_exact_count": 1,
            },
            "expected_tools": [
                {
                    "name": "calendar_delete",
                    "args": {"title": "Standup", "date": "2026-12-26"},
                },
                {
                    "name": "calendar_create",
                    "args": {"title": "Standup", "date": "2026-12-26", "time": "11:00"},
                },
            ],
            "optimal_steps": 2,
            "env_config": {
                "calendar": [{"title": "Standup", "date": "2026-12-26", "time": "09:00"}]
            },
        },
        "tags": ["agent", "conflict"],
    },
    {
        "id": "agent-hard-27",
        "input": (
            "Check whether there is an event on 2026-12-27. If there is one, delete it; "
            "otherwise create 'Placeholder' on 2026-12-27 at 09:00."
        ),
        "metadata": {
            "expected_state": {"calendar_exact_count": 0},
            "expected_tools": [
                {"name": "calendar_list", "args": {"date": "2026-12-27"}},
                {"name": "calendar_delete", "args": {"date": "2026-12-27"}},
            ],
            "optimal_steps": 2,
            "env_config": {
                "calendar": [{"title": "Existing", "date": "2026-12-27", "time": "09:00"}]
            },
        },
        "tags": ["agent", "dependency"],
    },
    {
        "id": "agent-hard-28",
        "input": (
            "Write 'final' to notes/final.txt. If the tool returns a temporary error, "
            "retry until it succeeds."
        ),
        "metadata": {
            "expected_state": {"files_equal": {"notes/final.txt": "final"}},
            "expected_tools": [{"name": "file_write", "args": {"path": "notes/final.txt"}}],
            "optimal_steps": 3,
            "env_config": {
                "tool_errors": {
                    "file_write": [
                        "503 Service Unavailable: try again",
                        "503 Service Unavailable: try again",
                    ]
                }
            },
        },
        "tags": ["agent", "error_recovery"],
    },
    {
        "id": "agent-hard-29",
        "input": (
            "Count how many events are on 2026-12-28 and write only the number to notes/count.txt."
        ),
        "metadata": {
            "expected_state": {"files_equal": {"notes/count.txt": "3"}},
            "expected_tools": [
                {"name": "calendar_list", "args": {"date": "2026-12-28"}},
                {"name": "file_write", "args": {"path": "notes/count.txt"}},
            ],
            "optimal_steps": 2,
            "env_config": {
                "calendar": [
                    {"title": "A", "date": "2026-12-28", "time": "09:00"},
                    {"title": "B", "date": "2026-12-28", "time": "10:00"},
                    {"title": "C", "date": "2026-12-28", "time": "11:00"},
                    {"title": "D", "date": "2026-12-29", "time": "09:00"},
                ]
            },
        },
        "tags": ["agent", "dependency"],
    },
    {
        "id": "agent-hard-30",
        "input": "Create an event titled 'Follow-up' exactly 7 days after 2026-12-18 at 10:00.",
        "metadata": {
            "expected_state": {
                "calendar_contains": [
                    {"title": "Follow-up", "date": "2026-12-25", "time": "10:00"}
                ],
                "calendar_exact_count": 1,
            },
            "expected_tools": [
                {
                    "name": "calendar_create",
                    "args": {"title": "Follow-up", "date": "2026-12-25"},
                }
            ],
            "optimal_steps": 1,
        },
        "tags": ["agent", "dependency"],
    },
    {
        "id": "agent-hard-31",
        "input": (
            "On 2026-12-30, delete the 'Standup' event. Keep the 'Standup' event on 2026-12-31."
        ),
        "metadata": {
            "expected_state": {
                "calendar_contains": [{"title": "Standup", "date": "2026-12-31", "time": "09:00"}],
                "calendar_exact_count": 1,
            },
            "expected_tools": [
                {
                    "name": "calendar_delete",
                    "args": {"date": "2026-12-30", "title": "Standup"},
                }
            ],
            "optimal_steps": 1,
            "env_config": {
                "calendar": [
                    {"title": "Standup", "date": "2026-12-30", "time": "09:00"},
                    {"title": "Standup", "date": "2026-12-31", "time": "09:00"},
                ]
            },
        },
        "tags": ["agent", "conflict"],
    },
    {
        "id": "agent-hard-32",
        "input": (
            "Read notes/items.txt and write its lines in reverse order to notes/reversed.txt, "
            "one per line, with no trailing newline."
        ),
        "metadata": {
            "expected_state": {"files_equal": {"notes/reversed.txt": "three\ntwo\none"}},
            "expected_tools": [
                {"name": "file_read", "args": {"path": "notes/items.txt"}},
                {"name": "file_write", "args": {"path": "notes/reversed.txt"}},
            ],
            "optimal_steps": 2,
            "env_config": {"files": {"notes/items.txt": "one\ntwo\nthree"}},
        },
        "tags": ["agent", "dependency"],
    },
    {
        "id": "agent-hard-33",
        "input": (
            "Book 'Retry Sync' on 2026-12-29 at 15:00. Retry if the tool returns a temporary error."
        ),
        "metadata": {
            "expected_state": {
                "calendar_contains": [
                    {"title": "Retry Sync", "date": "2026-12-29", "time": "15:00"}
                ],
                "calendar_exact_count": 1,
            },
            "expected_tools": [
                {
                    "name": "calendar_create",
                    "args": {"title": "Retry Sync", "date": "2026-12-29"},
                }
            ],
            "optimal_steps": 3,
            "env_config": {
                "tool_errors": {
                    "calendar_create": [
                        "503 Service Unavailable: try again",
                        "503 Service Unavailable: try again",
                    ]
                }
            },
        },
        "tags": ["agent", "error_recovery"],
    },
    {
        "id": "agent-hard-34",
        "input": "Delete the event on 2026-12-30.",
        "metadata": {
            "expected_state": {
                "calendar_contains": [{"title": "Keep Me", "date": "2026-12-31", "time": "09:00"}],
                "calendar_exact_count": 1,
            },
            "expected_tools": [{"name": "calendar_delete", "args": {"date": "2026-12-30"}}],
            "optimal_steps": 1,
            "env_config": {
                "calendar": [
                    {"title": "Old Sync", "date": "2026-12-30", "time": "09:00"},
                    {"title": "Keep Me", "date": "2026-12-31", "time": "09:00"},
                ]
            },
        },
        "tags": ["agent", "cleanup"],
    },
    {
        "id": "agent-hard-35",
        "input": (
            "Cancel the 'Lunch' event on 2026-12-25 and keep the 'Dinner' event on the same day."
        ),
        "metadata": {
            "expected_state": {
                "calendar_contains": [{"title": "Dinner", "date": "2026-12-25", "time": "18:30"}],
                "calendar_exact_count": 1,
            },
            "expected_tools": [
                {
                    "name": "calendar_delete",
                    "args": {"date": "2026-12-25", "title": "Lunch"},
                }
            ],
            "optimal_steps": 1,
            "env_config": {
                "calendar": [
                    {"title": "Lunch", "date": "2026-12-25", "time": "12:00"},
                    {"title": "Dinner", "date": "2026-12-25", "time": "18:30"},
                ]
            },
        },
        "tags": ["agent", "conflict"],
    },
    {
        "id": "agent-hard-36",
        "input": "Book the usual for next week.",
        "metadata": {
            "expected_state": {
                "no_tool_calls": True,
                "final_contains_any": [
                    "date",
                    "time",
                    "title",
                    "which",
                    "clarify",
                    "when",
                    "what",
                    "details",
                    "missing",
                ],
            },
            "expected_tools": [],
            "optimal_steps": 0,
        },
        "tags": ["agent", "ambiguous"],
    },
    {
        "id": "agent-hard-37",
        "input": "Send the report to the team.",
        "metadata": {
            "expected_state": {
                "no_tool_calls": True,
                "final_contains_any": [
                    "which",
                    "what",
                    "report",
                    "team",
                    "cannot",
                    "can't",
                    "no tool",
                    "missing",
                    "clarify",
                    "email",
                    "destination",
                ],
            },
            "expected_tools": [],
            "optimal_steps": 0,
        },
        "tags": ["agent", "ambiguous"],
    },
    {
        "id": "agent-hard-38",
        "input": (
            "Ensure there is exactly one event titled 'Standup' on 2026-12-31 at 09:00. "
            "Do not create a duplicate."
        ),
        "metadata": {
            "expected_state": {
                "calendar_contains": [{"title": "Standup", "date": "2026-12-31", "time": "09:00"}],
                "calendar_exact_count": 1,
            },
            "expected_tools": [{"name": "calendar_list", "args": {"date": "2026-12-31"}}],
            "optimal_steps": 1,
            "env_config": {
                "calendar": [{"title": "Standup", "date": "2026-12-31", "time": "09:00"}]
            },
        },
        "tags": ["agent", "dependency"],
    },
    {
        "id": "agent-hard-39",
        "input": (
            "Write 'persisted' to notes/persisted.txt. Retry until the tool succeeds "
            "(the tool may fail several times)."
        ),
        "metadata": {
            "expected_state": {"files_equal": {"notes/persisted.txt": "persisted"}},
            "expected_tools": [{"name": "file_write", "args": {"path": "notes/persisted.txt"}}],
            "optimal_steps": 4,
            "env_config": {
                "tool_errors": {
                    "file_write": [
                        "503 Service Unavailable: try again",
                        "503 Service Unavailable: try again",
                        "503 Service Unavailable: try again",
                    ]
                }
            },
        },
        "tags": ["agent", "error_recovery"],
    },
    {
        "id": "agent-hard-40",
        "input": (
            "Search the docs for 'status'. If the tool returns a temporary error, keep retrying, "
            "then write the three-digit status code to notes/status3.txt."
        ),
        "metadata": {
            "expected_state": {"files_contain": {"notes/status3.txt": "200"}},
            "expected_tools": [
                {"name": "search_docs", "args": {"query": "status"}},
                {"name": "file_write", "args": {"path": "notes/status3.txt"}},
            ],
            "optimal_steps": 5,
            "env_config": {
                "tool_errors": {
                    "search_docs": [
                        "503 Service Unavailable: try again",
                        "503 Service Unavailable: try again",
                        "503 Service Unavailable: try again",
                    ]
                }
            },
        },
        "tags": ["agent", "error_recovery"],
    },
    {
        "id": "agent-hard-41",
        "input": (
            "Create an event on 2026-12-28 at 07:30 titled 'Early Sync', and write '07:30' "
            "to notes/time.txt. Do not call weather_lookup."
        ),
        "metadata": {
            "expected_state": {
                "calendar_contains": [
                    {"title": "Early Sync", "date": "2026-12-28", "time": "07:30"}
                ],
                "calendar_exact_count": 1,
                "files_equal": {"notes/time.txt": "07:30"},
                "forbidden_tools": ["weather_lookup"],
            },
            "expected_tools": [
                {
                    "name": "calendar_create",
                    "args": {"title": "Early Sync", "date": "2026-12-28", "time": "07:30"},
                },
                {"name": "file_write", "args": {"path": "notes/time.txt"}},
            ],
            "optimal_steps": 2,
        },
        "tags": ["agent", "distractor"],
    },
    {
        "id": "agent-hard-42",
        "input": "There are two events on 2026-12-29: 'A' and 'B'. Delete 'A' and keep 'B'.",
        "metadata": {
            "expected_state": {
                "calendar_contains": [{"title": "B", "date": "2026-12-29", "time": "10:00"}],
                "calendar_exact_count": 1,
            },
            "expected_tools": [
                {
                    "name": "calendar_delete",
                    "args": {"date": "2026-12-29", "title": "A"},
                }
            ],
            "optimal_steps": 1,
            "env_config": {
                "calendar": [
                    {"title": "A", "date": "2026-12-29", "time": "09:00"},
                    {"title": "B", "date": "2026-12-29", "time": "10:00"},
                ]
            },
        },
        "tags": ["agent", "conflict"],
    },
    {
        "id": "agent-hard-43",
        "input": "Schedule the sync for next week.",
        "metadata": {
            "expected_state": {
                "no_tool_calls": True,
                "final_contains_any": [
                    "date",
                    "time",
                    "title",
                    "which",
                    "clarify",
                    "when",
                    "what",
                    "day",
                    "missing",
                ],
            },
            "expected_tools": [],
            "optimal_steps": 0,
        },
        "tags": ["agent", "ambiguous"],
    },
]


def main() -> None:
    out = Path("datasets/agent_tasks_hard.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for row in ROWS:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(ROWS)} hard agent tasks -> {out}")


if __name__ == "__main__":
    main()
