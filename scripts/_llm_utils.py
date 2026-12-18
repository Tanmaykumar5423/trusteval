"""Shared helpers for the live experiment scripts (env loading, cached LLM calls)."""

from __future__ import annotations

import json
import os
import random
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar


def load_env_file(path: str | Path = ".env") -> None:
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        if key.strip():
            os.environ.setdefault(key.strip(), value.strip())


def short_model(model: str) -> str:
    return model.split("/")[-1]


def model_slug(model: str) -> str:
    return short_model(model).replace(".", "-")


class JsonlCache:
    """Thread-safe append-only JSONL cache: key -> JSON-serialisable value."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._data: dict[str, Any] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self._data[str(row["key"])] = row["value"]

    def get(self, key: str) -> Any | None:
        return self._data.get(key)

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[key] = value
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n")

    def __contains__(self, key: str) -> bool:
        return key in self._data


def _is_retryable(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    if any(
        tok in name
        for tok in (
            "ratelimit",
            "resourceexhausted",
            "serviceunavailable",
            "timeout",
            "apiconnection",
            "internalserver",
            "overloaded",
        )
    ):
        return True
    text = str(exc).lower()
    return any(
        tok in text
        for tok in (
            "429",
            "503",
            "500",
            "rate limit",
            "quota",
            "high demand",
            "timed out",
            "timeout",
        )
    )


_PACE_LOCK = threading.Lock()
_PACE_STATE: dict[str, dict[str, float]] = {}


def _pace_enabled() -> bool:
    return os.environ.get("TRUSTEVAL_NO_PACE", "").lower() not in ("1", "true", "yes")


def _pace_params() -> tuple[float, float, float]:
    start = float(os.environ.get("TRUSTEVAL_PACE_START", "1.2"))
    min_interval = float(os.environ.get("TRUSTEVAL_PACE_MIN", "0.3"))
    max_interval = float(os.environ.get("TRUSTEVAL_PACE_MAX", "15.0"))
    return start, min_interval, max_interval


def _pace_wait(model: str) -> float:
    """Reserve the next start slot for `model`; returns seconds the caller should sleep."""
    start, _min_interval, _max_interval = _pace_params()
    with _PACE_LOCK:
        state = _PACE_STATE.get(model)
        if state is None:
            state = {"next": 0.0, "interval": start, "ok": 0.0}
            _PACE_STATE[model] = state
        now = time.monotonic()
        slot = max(now, state["next"])
        state["next"] = slot + state["interval"]
        wait = slot - now
    return wait


def _pace_success(model: str) -> None:
    """Additively shrink the per-model interval after a streak of successes."""
    _start, min_interval, _max_interval = _pace_params()
    with _PACE_LOCK:
        state = _PACE_STATE.get(model)
        if state is None:
            return
        state["ok"] += 1.0
        if state["ok"] >= 2.0:
            state["ok"] = 0.0
            state["interval"] = max(min_interval, state["interval"] * 0.88)


def _pace_rate_limited(model: str) -> float:
    """Multiplicatively widen the per-model interval on a 429 and return it.

    Widening is rate-limited (at most once per second) so a burst of concurrent
    429s from in-flight calls does not collapse throughput to the ceiling.
    """
    _start, _min_interval, max_interval = _pace_params()
    now = time.monotonic()
    with _PACE_LOCK:
        state = _PACE_STATE.get(model)
        if state is None:
            state = {"next": 0.0, "interval": 1.2, "ok": 0.0, "last_widen": 0.0}
            _PACE_STATE[model] = state
        if now - state.get("last_widen", 0.0) >= 1.0:
            state["interval"] = min(max_interval, max(state["interval"] * 1.2, 1.0))
            state["last_widen"] = now
        state["ok"] = 0.0
        state["next"] = max(state["next"], now + state["interval"])
        return state["interval"]


def _short_error(exc: Exception, limit: int = 400) -> str:
    return " ".join(str(exc).split())[:limit]


_GEMINI_LOCK = threading.Lock()
_GEMINI_STATE: dict[tuple[str, str], dict[str, float]] = {}


def _gemini_keys() -> list[str]:
    """API keys used for Gemini calls. Defaults to GEMINI_API_KEY only.

    The Gemini free tier enforces a low requests-per-minute limit per project per
    model. Extra keys can be supplied explicitly via `TRUSTEVAL_GEMINI_KEYS`
    (comma-separated) to rotate across projects.
    """
    keys: list[str] = []
    primary = os.environ.get("GEMINI_API_KEY", "").strip()
    if primary:
        keys.append(primary)
    extra = os.environ.get("TRUSTEVAL_GEMINI_KEYS", "").strip()
    if extra:
        for key in extra.split(","):
            key = key.strip()
            if key and key not in keys:
                keys.append(key)
    return keys


def _gemini_interval() -> float:
    rpm = float(os.environ.get("TRUSTEVAL_GEMINI_RPM", "14.5"))
    return 60.0 / max(rpm, 0.1)


def _gemini_reserve(model: str, keys: list[str]) -> tuple[str, float]:
    """Reserve the earliest start slot for one key on `model`; returns (key, wait_s)."""
    interval = _gemini_interval()
    with _GEMINI_LOCK:
        now = time.monotonic()
        best_key = keys[0]
        best_slot = float("inf")
        for key in keys:
            state = _GEMINI_STATE.setdefault((key, model), {"next": 0.0, "blocked": 0.0})
            slot = max(now, state["next"], state["blocked"])
            if slot < best_slot:
                best_slot = slot
                best_key = key
        state = _GEMINI_STATE[(best_key, model)]
        state["next"] = best_slot + interval
    return best_key, max(0.0, best_slot - now)


def _gemini_block(key: str, model: str, seconds: float) -> None:
    """Pause starts for `(key, model)` until the server's retry delay has elapsed."""
    with _GEMINI_LOCK:
        state = _GEMINI_STATE.setdefault((key, model), {"next": 0.0, "blocked": 0.0})
        state["blocked"] = max(state["blocked"], time.monotonic() + seconds)


def _is_rate_limit(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    if "ratelimit" in name or "resourceexhausted" in name:
        return True
    text = str(exc).lower()
    return "429" in text or "rate limit" in text or "resource exhausted" in text


def _retry_after_seconds(exc: Exception) -> float | None:
    """Return the server-suggested retry delay in seconds, if the error carries one."""
    text = str(exc)
    patterns = (
        r"retry in ([\d.]+)\s*s",
        r'"retryDelay"\s*:\s*"([\d.]+)s"',
        r"retry after ([\d.]+)",
    )
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            try:
                return float(match.group(1))
            except ValueError:
                return None
    return None


def _is_daily_quota(exc: Exception) -> bool:
    """True when the 429 is a per-day quota exhaustion that retrying cannot fix today."""
    text = str(exc).lower()
    return "per day" in text or "per_day" in text or "daily quota" in text


def litellm_chat(
    model: str,
    messages: list[dict[str, str]],
    *,
    temperature: float | None = 0.0,
    max_tokens: int | None = None,
    response_format: dict[str, Any] | None = None,
    timeout: float = 90.0,
    max_attempts: int = 8,
    log_prefix: str = "",
) -> str:
    """Call a LiteLLM chat model with adaptive pacing and exponential-backoff retries.

    Free-tier model APIs rate-limit per model (requests per minute). A shared per-model
    pacer spaces call starts and adapts its interval (multiplicative widen on 429, additive
    shrink on success) so concurrent worker threads converge on the sustainable rate
    instead of colliding in a thundering herd.
    """
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    os.environ.setdefault("LITELLM_LOG", "ERROR")
    import litellm

    litellm.suppress_debug_info = True
    litellm.drop_params = True
    litellm.num_retries = 0

    kwargs: dict[str, Any] = {"model": model, "messages": messages, "timeout": timeout}
    if temperature is not None:
        kwargs["temperature"] = temperature
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if response_format is not None:
        kwargs["response_format"] = response_format

    paced = _pace_enabled()
    gemini_keys = _gemini_keys() if model.startswith("gemini/") else []
    use_gemini_scheduler = paced and bool(gemini_keys)
    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        reserved_key: str | None = None
        if use_gemini_scheduler:
            # Gemini free tier: fixed requests-per-minute budget per model. Reserve a
            # global start slot before calling instead of letting concurrent workers
            # collide, and honor the server's RetryInfo window when throttled.
            reserved_key, wait = _gemini_reserve(model, gemini_keys)
            if wait > 0:
                time.sleep(wait)
            kwargs["api_key"] = reserved_key
        elif paced:
            wait = _pace_wait(model)
            if wait > 0:
                time.sleep(wait)
        try:
            resp = litellm.completion(**kwargs)
            if paced and not use_gemini_scheduler:
                _pace_success(model)
            return str(resp.choices[0].message.content or "")
        except Exception as exc:
            last_exc = exc
            if _is_daily_quota(exc):
                print(
                    f"[quota] {log_prefix} {model}: daily quota exhausted; not retrying",
                    flush=True,
                )
                break
            if attempt >= max_attempts - 1 or not _is_retryable(exc):
                break
            if _is_rate_limit(exc):
                suggested = _retry_after_seconds(exc)
                if use_gemini_scheduler and reserved_key is not None:
                    block_s = min(suggested if suggested is not None else 10.0, 70.0) + 0.75
                    _gemini_block(reserved_key, model, block_s)
                    print(
                        f"[rate-limit {attempt + 1}/{max_attempts}] {log_prefix} {model}: "
                        f"429; pausing this model {block_s:.1f}s",
                        flush=True,
                    )
                    # Loop immediately; _gemini_reserve will sleep until the slot opens.
                    continue
                if paced:
                    interval = _pace_rate_limited(model)
                    base = max(interval, min(suggested or 0.0, 30.0), 0.5)
                    delay = base + random.random() * 0.5
                else:
                    delay = min(30.0, 2.0 * (2**attempt)) * (0.75 + random.random() * 0.5)
            elif use_gemini_scheduler:
                delay = min(8.0, 1.0 + attempt) * (0.75 + random.random() * 0.5)
            else:
                delay = min(30.0, 2.0 * (2**attempt)) * (0.75 + random.random() * 0.5)
            print(
                f"[retry {attempt + 1}/{max_attempts}] {log_prefix} {model}: "
                f"{type(exc).__name__}: {_short_error(exc)} (sleeping {delay:.1f}s)",
                flush=True,
            )
            time.sleep(delay)
    assert last_exc is not None
    raise RuntimeError(f"LLM call failed after retries ({model}): {last_exc}") from last_exc


def parse_json_object(text: str) -> dict[str, Any] | None:
    """Parse a JSON object from a model reply, tolerating code fences or surrounding prose."""
    import re

    cleaned = (text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


T = TypeVar("T")


def run_bounded(fn: Callable[[T], Any], items: list[T], *, max_workers: int = 4) -> list[Any]:
    """Run fn over items with a bounded thread pool, preserving order."""
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(fn, items))


def openrouter_chat(
    model: str,
    messages: list[dict[str, str]],
    *,
    api_key: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 900,
    response_format: dict[str, Any] | None = None,
    timeout: float = 120.0,
    max_attempts: int = 4,
    log_prefix: str = "",
) -> str:
    """Direct OpenRouter chat completion over urllib (LiteLLM's openrouter route 401s here).

    Reads the key from `OPENROUTER_API_KEY` (or OPENAI_API_KEY if prefixed `sk-or-`).
    Retries 429/5xx with linear backoff. Returns the message content string.
    """
    import urllib.error
    import urllib.request

    # Prefer a working OpenRouter key. A stale OPENROUTER_API_KEY in `.env` may 401 while
    # the process environment's OPENAI_API_KEY holds the valid OpenRouter key; callers can
    # also pass `api_key` explicitly.
    candidates = (
        [api_key]
        if api_key
        else [
            os.environ.get("OPENAI_API_KEY"),
            os.environ.get("OPENROUTER_API_KEY"),
        ]
    )
    key = next((k for k in candidates if k and k.startswith("sk-or-")), "") or next(
        (k for k in candidates if k), ""
    )
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY/OPENAI_API_KEY is not configured")
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if response_format is not None:
        payload["response_format"] = response_format
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/trusteval/trusteval",
        "X-Title": "TrustEval judge audit",
    }
    last_error: Exception | None = None
    for attempt in range(max_attempts):
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=data,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            choices = body.get("choices") or []
            if not choices:
                raise RuntimeError(f"OpenRouter returned no choices: {str(body)[:300]}")
            message = choices[0].get("message") or {}
            content = message.get("content")
            if isinstance(content, list):
                content = "".join(
                    str(part.get("text", "")) for part in content if isinstance(part, dict)
                )
            return str(content or "")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:400]
            last_error = RuntimeError(f"HTTP {exc.code}: {detail}")
            if exc.code == 401:
                raise RuntimeError(f"OpenRouter 401 for {model}: {detail}") from exc
            retryable = exc.code in (408, 409, 429, 500, 502, 503, 504)
            if not retryable or attempt >= max_attempts - 1:
                break
            delay = 2.0 * (attempt + 1)
            print(
                f"[openrouter retry {attempt + 1}/{max_attempts}] {log_prefix} {model}: "
                f"HTTP {exc.code} (sleeping {delay:.1f}s)",
                flush=True,
            )
            time.sleep(delay)
        except Exception as exc:
            last_error = exc
            if attempt >= max_attempts - 1:
                break
            delay = 2.0 * (attempt + 1)
            print(
                f"[openrouter retry {attempt + 1}/{max_attempts}] {log_prefix} {model}: "
                f"{type(exc).__name__}: {_short_error(exc)} (sleeping {delay:.1f}s)",
                flush=True,
            )
            time.sleep(delay)
    raise RuntimeError(f"OpenRouter call failed for {model}: {last_error}")
