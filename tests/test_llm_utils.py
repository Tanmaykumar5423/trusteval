"""Tests for the live-experiment LLM helpers in ``scripts/_llm_utils.py``."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "_llm_utils.py"
_SPEC = importlib.util.spec_from_file_location("_llm_utils_under_test", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
llm_utils: ModuleType = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(llm_utils)


def test_retry_after_seconds_reads_gemini_hint() -> None:
    exc = RuntimeError("Quota exceeded. Please retry in 12.5s.")
    assert llm_utils._retry_after_seconds(exc) == 12.5


def test_retry_after_seconds_reads_retry_delay_field() -> None:
    exc = RuntimeError('{"retryDelay": "7s", "status": "RESOURCE_EXHAUSTED"}')
    assert llm_utils._retry_after_seconds(exc) == 7.0


def test_retry_after_seconds_returns_none_without_hint() -> None:
    assert llm_utils._retry_after_seconds(RuntimeError("plain failure")) is None


def test_is_daily_quota_detects_per_day_limit() -> None:
    exc = RuntimeError("Generate content requests per day limit exceeded on Free Tier.")
    assert llm_utils._is_daily_quota(exc) is True


def test_is_daily_quota_ignores_minute_limit() -> None:
    exc = RuntimeError("Quota exceeded for metric: generate_content_free_tier_requests")
    assert llm_utils._is_daily_quota(exc) is False
