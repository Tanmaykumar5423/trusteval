"""Target adapters with exponential-backoff retries, rate-limit handling, and caching."""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol

from trusteval.cache import CachedResponse, ResponseCache, make_cache_key
from trusteval.models import Case, Trace


@dataclass
class TargetResponse:
    """Normalized response from any evaluation target."""

    output: str
    latency_ms: float
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    cached: bool = False
    trace: Trace | None = None


class TargetAdapter(Protocol):
    """Protocol for calling an LLM, HTTP endpoint, or local RAG/agent."""

    async def generate(self, case: Case) -> TargetResponse: ...


def _invoke_callable(fn: Callable[[Case], Any], case: Case) -> Any:
    return fn(case)


def _is_retryable(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if status in (429, 500, 502, 503, 504):
        return True
    name = type(exc).__name__.lower()
    return any(tok in name for tok in ("ratelimit", "timeout", "serviceunavailable", "connection"))


async def call_with_retry(
    fn: Callable[[], Awaitable[TargetResponse]],
    *,
    max_retries: int = 3,
    base_delay_s: float = 0.25,
) -> TargetResponse:
    """Execute an async target call with exponential backoff on rate limits and timeouts."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return await fn()
        except Exception as exc:
            last_exc = exc
            if attempt >= max_retries or not _is_retryable(exc):
                raise
            await asyncio.sleep(base_delay_s * (2**attempt))
    assert last_exc is not None
    raise last_exc


class LiteLLMAdapter:
    """Calls any hosted or local (Ollama) model via LiteLLM with caching and retries."""

    def __init__(
        self,
        model: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        api_base: str | None = None,
        cache: ResponseCache | None = None,
        max_retries: int = 3,
    ) -> None:
        self.model = model
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_base = api_base
        self.cache = cache
        self.max_retries = max_retries

    async def generate(self, case: Case) -> TargetResponse:
        cache_key: str | None = None
        if self.cache is not None:
            cache_key = make_cache_key(
                model=self.model,
                prompt=self.system_prompt or "",
                input_text=case.input,
                params={"temperature": self.temperature, "max_tokens": self.max_tokens},
            )
            hit = self.cache.get(cache_key)
            if hit is not None:
                return TargetResponse(
                    output=hit.output,
                    latency_ms=0.0,
                    tokens_in=hit.tokens_in,
                    tokens_out=hit.tokens_out,
                    cost_usd=0.0,
                    cached=True,
                )

        import os

        os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        import litellm

        litellm.drop_params = True
        messages: list[dict[str, str]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": case.input})

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "drop_params": True,
        }
        if self.max_tokens is not None:
            kwargs["max_tokens"] = self.max_tokens
        if self.api_base is not None:
            kwargs["api_base"] = self.api_base

        async def _once() -> TargetResponse:
            t0 = time.perf_counter()
            resp = await litellm.acompletion(**kwargs)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            content = resp.choices[0].message.content or ""
            usage = getattr(resp, "usage", None)
            tokens_in = int(getattr(usage, "prompt_tokens", 0) or 0)
            tokens_out = int(getattr(usage, "completion_tokens", 0) or 0)
            cost_usd = float(resp._hidden_params.get("response_cost", 0.0) or 0.0)
            return TargetResponse(
                output=content,
                latency_ms=latency_ms,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cost_usd=cost_usd,
            )

        result = await call_with_retry(_once, max_retries=self.max_retries)
        if self.cache is not None and cache_key is not None:
            self.cache.put(
                cache_key,
                model=self.model,
                value=CachedResponse(
                    output=result.output,
                    tokens_in=result.tokens_in,
                    tokens_out=result.tokens_out,
                    cost_usd=result.cost_usd,
                ),
            )
        return result


class CallableAdapter:
    """Wraps a sync or async Python function with optional caching and retries."""

    def __init__(
        self,
        fn: Callable[[Case], str | TargetResponse | Awaitable[str | TargetResponse]],
        *,
        model_id: str = "callable",
        config_hash: str | None = None,
        cache: ResponseCache | None = None,
        max_retries: int = 3,
        retry_delay_s: float = 0.05,
    ) -> None:
        self._fn = fn
        self.model_id = model_id if config_hash is None else f"{model_id}:{config_hash}"
        self.config_hash = config_hash
        self.cache = cache
        if self.cache is not None and model_id == "callable" and config_hash is None:
            raise ValueError("CallableAdapter cache requires an explicit model_id or config_hash")
        self.max_retries = max_retries
        self.retry_delay_s = retry_delay_s

    async def generate(self, case: Case) -> TargetResponse:
        cache_key: str | None = None
        if self.cache is not None:
            cache_key = make_cache_key(
                model=self.model_id,
                prompt="",
                input_text=case.input,
                params={},
            )
            hit = self.cache.get(cache_key)
            if hit is not None:
                return TargetResponse(
                    output=hit.output,
                    latency_ms=0.0,
                    tokens_in=hit.tokens_in,
                    tokens_out=hit.tokens_out,
                    cost_usd=0.0,
                    cached=True,
                )

        async def _once() -> TargetResponse:
            t0 = time.perf_counter()
            if inspect.iscoroutinefunction(self._fn):
                result = self._fn(case)
            else:
                result = await asyncio.to_thread(_invoke_callable, self._fn, case)
            if inspect.isawaitable(result):
                result = await result
            latency_ms = (time.perf_counter() - t0) * 1000.0
            if isinstance(result, TargetResponse):
                return result
            return TargetResponse(output=str(result), latency_ms=latency_ms)

        resp = await call_with_retry(
            _once, max_retries=self.max_retries, base_delay_s=self.retry_delay_s
        )
        if self.cache is not None and cache_key is not None:
            self.cache.put(
                cache_key,
                model=self.model_id,
                value=CachedResponse(
                    output=resp.output,
                    tokens_in=resp.tokens_in,
                    tokens_out=resp.tokens_out,
                    cost_usd=resp.cost_usd,
                ),
            )
        return resp
