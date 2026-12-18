"""Import public human-judgment datasets (e.g. MT-Bench) into TrustEval HumanLabel records."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from trusteval.models import HumanLabel


def _hash_pair(a: str, b: str) -> str:
    return hashlib.sha256(f"{a}\n---\n{b}".encode()).hexdigest()


def import_mt_bench_judgments(path: str | Path, *, limit: int | None = None) -> list[HumanLabel]:
    """Parse MT-Bench human-judgment JSONL rows into normalized HumanLabel objects."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Judgment file not found: {file_path}")

    labels: list[HumanLabel] = []
    with file_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh, start=1):
            if limit is not None and len(labels) >= limit:
                break
            stripped = line.strip()
            if not stripped:
                continue
            row: dict[str, Any] = json.loads(stripped)

            question_id = str(row.get("question_id", idx))
            winner = str(row.get("winner", "")).strip()
            if not winner:
                continue
            # Normalize MT-Bench winner labels (model_a -> A, model_b -> B, tie -> tie)
            mapping = {"model_a": "A", "model_b": "B", "tie": "tie", "tie (bothbad)": "tie"}
            norm_winner = mapping.get(winner.lower(), winner)
            model_a = str(row.get("model_a", ""))
            model_b = str(row.get("model_b", ""))
            annotator = str(row.get("judge", "mt_bench_human"))
            turn = row.get("turn", 1)

            labels.append(
                HumanLabel(
                    id=f"mtb-{question_id}-{turn}-{idx}",
                    case_id=f"mtbench:{question_id}:t{turn}",
                    output_hash=_hash_pair(model_a, model_b),
                    annotator=annotator,
                    label=norm_winner,
                    score={"A": 1.0, "B": 0.0, "tie": 0.5}.get(norm_winner),
                    notes=f"{model_a} vs {model_b}",
                )
            )
    return labels
