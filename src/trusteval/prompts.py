"""Versioned judge prompt registry so prompt versions are pinned per run (ADR 0003)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class JudgePromptTemplate:
    """Immutable, content-hashed judge prompt template."""

    name: str
    version: str
    template: str

    @property
    def content_hash(self) -> str:
        raw = f"{self.name}:{self.version}:{self.template}".encode()
        return hashlib.sha256(raw).hexdigest()[:16]


RUBRIC_V1 = JudgePromptTemplate(
    name="rubric",
    version="v1",
    template=(
        "Evaluate the assistant output against the input and reference.\n"
        'Return ONLY valid JSON with keys: "score" (1-5), "label" ("pass"|"fail"), "rationale".\n\n'
        "Input: {input}\nReference: {reference}\nOutput: {output}\n"
    ),
)

PAIRWISE_V1 = JudgePromptTemplate(
    name="pairwise",
    version="v1",
    template=(
        "Compare Response A and Response B for the given input.\n"
        'Return ONLY valid JSON with keys: "winner" ("A"|"B"|"tie"), "rationale".\n\n'
        "Input: {input}\nReference: {reference}\n\n"
        "Response A:\n{output_a}\n\nResponse B:\n{output_b}\n"
    ),
)

PROMPT_REGISTRY: dict[tuple[str, str], JudgePromptTemplate] = {
    (RUBRIC_V1.name, RUBRIC_V1.version): RUBRIC_V1,
    (PAIRWISE_V1.name, PAIRWISE_V1.version): PAIRWISE_V1,
}


def get_judge_prompt(name: str, version: str = "v1") -> JudgePromptTemplate:
    """Retrieve a pinned judge prompt template by (name, version)."""
    tmpl = PROMPT_REGISTRY.get((name, version))
    if tmpl is None:
        available = ", ".join(f"{n}:{v}" for n, v in sorted(PROMPT_REGISTRY))
        raise KeyError(f"Unknown judge prompt '{name}:{version}'. Available: {available}")
    return tmpl
