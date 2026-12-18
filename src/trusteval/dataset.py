"""Dataset loader with schema validation, deduplication, and stable content hashing."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from trusteval.models import Case


@dataclass(frozen=True)
class LoadedDataset:
    """Validated dataset plus its stable content hash."""

    name: str
    version: str
    content_hash: str
    cases: list[Case]


def compute_cases_hash(cases: list[Case]) -> str:
    """Compute a deterministic SHA-256 hash over canonicalized case payloads."""
    hasher = hashlib.sha256()
    for case in cases:
        canonical = json.dumps(case.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
        hasher.update(canonical.encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def load_dataset(
    path: str | Path,
    *,
    name: str | None = None,
    version: str = "1.0.0",
) -> LoadedDataset:
    """Load and validate a JSONL dataset file, rejecting invalid rows and duplicate IDs."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix != ".jsonl":
        raise ValueError(f"Unsupported dataset format '{suffix}'. Expected .jsonl")

    cases: list[Case] = []
    seen_ids: set[str] = set()

    with file_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                payload: dict[str, Any] = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {file_path}: {exc}") from exc

            try:
                case = Case.model_validate(payload)
            except Exception as exc:
                raise ValueError(f"Schema validation failed on line {line_no}: {exc}") from exc

            if case.id in seen_ids:
                raise ValueError(f"Duplicate case id '{case.id}' on line {line_no}")
            seen_ids.add(case.id)
            cases.append(case)

    if not cases:
        raise ValueError(f"Dataset {file_path} contains no cases")

    return LoadedDataset(
        name=name or file_path.stem,
        version=version,
        content_hash=compute_cases_hash(cases),
        cases=cases,
    )
