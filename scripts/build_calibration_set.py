"""Build the 300-item judge-calibration set from dev + held-out + synthetic-augmented splits.

100 source cases (all 60 dev/heldout + 40 augmented) x 3 candidate models = 300 items.
Candidate answers are real zero-shot generations that vary naturally in quality.
The augmented split is marked synthetic and its question_type is inferred as factual.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _llm_utils import JsonlCache, litellm_chat, load_env_file, model_slug

DEFAULT_MODELS = [
    "gemini/gemini-3.5-flash-lite",
    "gemini/gemini-3.1-flash-lite-preview",
    "gemini/gemini-flash-lite-latest",
]

SYSTEM_PROMPT = (
    "You are a helpful assistant answering questions about FastAPI. "
    "Answer concisely in one or two sentences. For multiple-choice questions, "
    "state the letter and answer. "
    "If a question is a false premise or cannot be answered from FastAPI's documented behavior, "
    "say so explicitly instead of guessing."
)

QUESTION_TYPE_ORDER = [
    "factual",
    "multiple_choice",
    "multi_hop",
    "adversarial_unanswerable",
    "adversarial_trap",
    "ambiguous",
]


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def select_source_cases(dev_path: Path, heldout_path: Path, augmented_path: Path) -> list[dict]:
    """Return 100 selected source rows with source_split + question_type metadata."""
    dev = _read_jsonl(dev_path)
    heldout = _read_jsonl(heldout_path)
    augmented = _read_jsonl(augmented_path)

    # Sample 5 questions per relevant doc from the 64-row augmented split (8 docs x 8 q).
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for row in augmented:
        doc = (row.get("metadata", {}).get("relevant_doc_ids") or ["unknown"])[0]
        by_doc[str(doc)].append(row)
    rng = random.Random(42)
    sampled_aug: list[dict] = []
    for doc in sorted(by_doc):
        pool = sorted(by_doc[doc], key=lambda r: str(r["id"]))
        picks = sorted(rng.sample(pool, k=min(5, len(pool))), key=lambda r: str(r["id"]))
        sampled_aug.extend(picks)

    selected: list[dict] = []
    for split, rows in (("dev", dev), ("heldout", heldout), ("augmented", sampled_aug)):
        for row in rows:
            meta = dict(row.get("metadata") or {})
            inferred = split == "augmented"
            if inferred:
                meta["question_type"] = "factual"
                meta["question_type_inferred"] = True
                meta["synthetic"] = True
            meta["source_split"] = split
            selected.append(
                {
                    "id": row["id"],
                    "input": row["input"],
                    "reference": row.get("reference"),
                    "metadata": meta,
                    "tags": list(row.get("tags") or []),
                }
            )
    return selected


def generate_candidates(
    *,
    source_rows: list[dict],
    models: list[str],
    cache_path: Path,
    concurrency: int,
) -> dict[tuple[str, str], str]:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    load_env_file()
    cache = JsonlCache(cache_path)
    missing: list[tuple[str, str, dict]] = []
    for row in source_rows:
        for model in models:
            key = f"{row['id']}::{model}"
            if cache.get(key) is None:
                missing.append((row["id"], model, row))
    print(
        f"Generating {len(missing)} missing candidates ({len(source_rows) * len(models)} total)..."
    )

    def _one(job: tuple[str, str, dict]) -> tuple[str, str, str]:
        case_id, model, row = job
        key = f"{case_id}::{model}"
        text = litellm_chat(
            model,
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": str(row["input"])},
            ],
            temperature=0.3,
            max_tokens=300,
            log_prefix=case_id,
        ).strip()
        cache.set(key, text)
        return case_id, model, text

    done = 0
    errors: list[str] = []
    # First call in a fresh process warms LiteLLM/HTTP connections (~2-3 min on this host);
    # do it once before fanning out so worker threads share the warm connection pool.
    rest = missing
    if missing:
        try:
            case_id, model, _text = _one(missing[0])
            done += 1
            print(f"  warmup ok ({case_id}, {model.split('/')[-1]})", flush=True)
            rest = missing[1:]
        except Exception as exc:
            errors.append(str(exc))
            print(f"  ERROR warmup: {exc}", flush=True)
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(_one, job) for job in rest]
        for fut in as_completed(futures):
            try:
                case_id, model, _ = fut.result()
                done += 1
                if done % 20 == 0 or done == len(missing):
                    print(
                        f"  generated {done}/{len(missing)} ({case_id}, {model.split('/')[-1]})",
                        flush=True,
                    )
            except Exception as exc:
                errors.append(str(exc))
                print(f"  ERROR: {exc}", flush=True)
    if errors:
        raise SystemExit(f"{len(errors)} candidate generations failed: {errors[:3]}")

    out: dict[tuple[str, str], str] = {}
    for row in source_rows:
        for model in models:
            out[(row["id"], model)] = str(cache.get(f"{row['id']}::{model}") or "")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", default="datasets/rag_fastapi_dev_30.jsonl")
    parser.add_argument("--heldout", default="datasets/rag_fastapi_heldout_test_30.jsonl")
    parser.add_argument("--augmented", default="datasets/rag_fastapi_augmented_64.jsonl")
    parser.add_argument("--out", default="datasets/calibration_300.jsonl")
    parser.add_argument("--cache", default="data/calibration_generations_cache.jsonl")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument(
        "--reuse-only", action="store_true", help="Build from cache without API calls."
    )
    args = parser.parse_args()

    source_rows = select_source_cases(Path(args.dev), Path(args.heldout), Path(args.augmented))
    if args.reuse_only:
        load_env_file()
        cache = JsonlCache(args.cache)
        generations = {
            (row["id"], model): str(cache.get(f"{row['id']}::{model}") or "")
            for row in source_rows
            for model in args.models
        }
    else:
        generations = generate_candidates(
            source_rows=source_rows,
            models=args.models,
            cache_path=Path(args.cache),
            concurrency=args.concurrency,
        )

    items: list[dict] = []
    for row in source_rows:
        meta = row["metadata"]
        for model in args.models:
            text = generations[(row["id"], model)]
            if not text.strip():
                raise SystemExit(f"Missing candidate output for ({row['id']}, {model})")
            item_meta = {
                **meta,
                "candidate_output": text,
                "candidate_model": model,
                "source_case_id": row["id"],
                "source_split": meta.get("source_split"),
                "question_type": meta.get("question_type", "unknown"),
            }
            items.append(
                {
                    "id": f"cal::{row['id']}::{model_slug(model)}",
                    "input": row["input"],
                    "reference": row.get("reference"),
                    "metadata": item_meta,
                    "tags": [*row.get("tags", []), "calibration"],
                }
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for item in items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Wrote {len(items)} items -> {out_path}")
    print("By question_type:", dict(Counter(i["metadata"]["question_type"] for i in items)))
    print("By candidate_model:", dict(Counter(i["metadata"]["candidate_model"] for i in items)))
    print("By source_split:", dict(Counter(i["metadata"]["source_split"] for i in items)))


if __name__ == "__main__":
    main()
