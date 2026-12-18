"""Content-addressed LLM response cache backed by SQLite."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CachedResponse:
    """Cached model output and usage metadata."""

    output: str
    tokens_in: int
    tokens_out: int
    cost_usd: float


def make_cache_key(
    *,
    model: str,
    prompt: str,
    input_text: str,
    params: dict[str, Any] | None = None,
) -> str:
    """Compute deterministic SHA-256 key from (model, prompt, params, input)."""
    payload = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "params": params or {},
            "input": input_text,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ResponseCache:
    """Persistent SQLite cache so identical requests make 0 repeat API calls."""

    def __init__(self, db_path: str | Path = "trusteval_cache.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS response_cache (
                cache_key TEXT PRIMARY KEY,
                model TEXT NOT NULL,
                output TEXT NOT NULL,
                tokens_in INTEGER NOT NULL DEFAULT 0,
                tokens_out INTEGER NOT NULL DEFAULT 0,
                cost_usd REAL NOT NULL DEFAULT 0.0,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        self._conn.commit()

    def get(self, cache_key: str) -> CachedResponse | None:
        row = self._conn.execute(
            "SELECT output, tokens_in, tokens_out, cost_usd "
            "FROM response_cache WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        if row is None:
            return None
        return CachedResponse(
            output=str(row["output"]),
            tokens_in=int(row["tokens_in"]),
            tokens_out=int(row["tokens_out"]),
            cost_usd=float(row["cost_usd"]),
        )

    def put(self, cache_key: str, *, model: str, value: CachedResponse) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO response_cache (
                    cache_key, model, output, tokens_in, tokens_out, cost_usd
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    cache_key,
                    model,
                    value.output,
                    value.tokens_in,
                    value.tokens_out,
                    value.cost_usd,
                ),
            )

    def close(self) -> None:
        self._conn.close()
