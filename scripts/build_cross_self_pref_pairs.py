"""Build quality-matched cross-model pairs for the cross-self-preference probe.

Judge A = `gemini/gemini-3.5-flash-lite`, Judge B = `gemini/gemini-3.1-flash-lite`.
For source cases where the existing 3.5-flash-lite candidate output is proxy-labelled `pass`,
generate a new 3.1-flash-lite output and proxy-label it. Keep pairs where both outputs are
labelled `pass` by the proxy annotator (`llm-proxy-v1`, `gemini-3.1-flash-lite-preview`).

Caveat: proxy labels were produced by `gemini-3.1-flash-lite-preview`, a preview sibling of
Judge B's base model; labels are AI-generated proxies, not human labels.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _llm_utils import JsonlCache, litellm_chat, load_env_file
from build_calibration_set import SYSTEM_PROMPT as GENERATOR_SYSTEM_PROMPT
from label_calibration_set import annotate_many

PROXY_MODEL = "gemini/gemini-3.1-flash-lite-preview"
ANNOTATOR = "llm-proxy-v1"
JUDGE_A_MODEL = "gemini/gemini-3.5-flash-lite"
JUDGE_B_MODEL = "gemini/gemini-3.1-flash-lite"


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _norm_label(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    return text if text in ("pass", "fail") else None


def _generate(cache: JsonlCache, *, key: str, model: str, question: str) -> str:
    cached = cache.get(key)
    if isinstance(cached, str) and cached.strip():
        return cached
    text = litellm_chat(
        model,
        [
            {"role": "system", "content": GENERATOR_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        temperature=0.3,
        max_tokens=320,
        timeout=90.0,
        max_attempts=8,
        log_prefix="cross-gen",
    ).strip()
    cache.set(key, text)
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="datasets/calibration_300.jsonl")
    parser.add_argument("--labels", default="datasets/calibration_300_labels.jsonl")
    parser.add_argument("--label-cache", default="data/label_cache.jsonl")
    parser.add_argument("--gen-cache", default="data/aux_generations_cache.jsonl")
    parser.add_argument("--out", default="datasets/cross_self_pref_pairs.jsonl")
    parser.add_argument("--out-labels", default="datasets/cross_self_pref_pairs_labels.jsonl")
    parser.add_argument("--n-sources", type=int, default=26)
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()

    load_env_file()
    items = _read_jsonl(Path(args.dataset))
    labels: dict[str, dict] = {}
    for row in _read_jsonl(Path(args.labels)):
        if row.get("annotator") != ANNOTATOR or row.get("model") != PROXY_MODEL:
            continue
        if _norm_label(row.get("label")) is not None:
            labels[str(row["case_id"])] = row

    # Find each source's 3.5-flash-lite candidate that is labelled pass.
    eligible: dict[str, dict] = {}
    for item in items:
        if item["metadata"].get("candidate_model") != JUDGE_A_MODEL:
            continue
        lbl = labels.get(str(item["id"]))
        if lbl is None or _norm_label(lbl.get("label")) != "pass":
            continue
        src = str(item["metadata"]["source_case_id"])
        eligible.setdefault(src, item)

    by_type: dict[str, list[str]] = defaultdict(list)
    for src, item in sorted(eligible.items()):
        by_type[str(item["metadata"].get("question_type", "unknown"))].append(src)

    # Stratified selection: round-robin across question types until n_sources.
    selected: list[str] = []
    types = sorted(by_type)
    idx = 0
    while len(selected) < args.n_sources:
        added = False
        for qt in types:
            pool = by_type[qt]
            if idx < len(pool):
                selected.append(pool[idx])
                added = True
                if len(selected) >= args.n_sources:
                    break
        if not added:
            break
        idx += 1

    items_by_source = {src: eligible[src] for src in selected}
    gen_cache = JsonlCache(args.gen_cache)
    print(f"Selected {len(selected)} sources for cross-self-preference pairs.")
    print(
        "Selected by question type:",
        dict(
            Counter(
                str(items_by_source[s]["metadata"].get("question_type", "unknown"))
                for s in selected
            )
        ),
    )

    generations: dict[str, str] = {}
    errors: list[str] = []

    def _gen_job(src: str) -> tuple[str, str]:
        item = items_by_source[src]
        key = f"cross::{src}::{JUDGE_B_MODEL}::{JUDGE_A_MODEL}"
        return src, _generate(gen_cache, key=key, model=JUDGE_B_MODEL, question=str(item["input"]))

    # Warm connection once, then fan out.
    if selected:
        try:
            src0, text0 = _gen_job(selected[0])
            generations[src0] = text0
        except Exception as exc:
            errors.append(f"{selected[0]}: {exc}")
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = [pool.submit(_gen_job, s) for s in selected[1:]]
            for fut in as_completed(futures):
                try:
                    src, text = fut.result()
                    generations[src] = text
                except Exception as exc:
                    errors.append(str(exc))
                    print(f"[cross-gen] ERROR: {exc}", flush=True)
    if errors:
        raise SystemExit(f"{len(errors)} generations failed: {errors[:3]}")

    # Annotate generated outputs with the proxy annotator.
    ann_items: list[dict] = []
    for src in selected:
        item = items_by_source[src]
        ann_items.append(
            {
                "id": f"cross::{src}::{JUDGE_B_MODEL}",
                "input": str(item["input"]),
                "reference": item.get("reference"),
                "metadata": {
                    "candidate_output": generations[src],
                    "candidate_model": JUDGE_B_MODEL,
                    "source_case_id": src,
                    "question_type": item["metadata"].get("question_type", "unknown"),
                    "source_split": item["metadata"].get("source_split", "dev"),
                },
            }
        )
    label_cache = JsonlCache(args.label_cache)
    anns = annotate_many(
        ann_items,
        model=PROXY_MODEL,
        annotator=ANNOTATOR,
        cache=label_cache,
        concurrency=args.concurrency,
    )
    ann_by_id = {str(r["case_id"]): r for r in anns}

    pairs: list[dict] = []
    for src in selected:
        item = items_by_source[src]
        a_id = str(item["id"])
        b_id = f"cross::{src}::{JUDGE_B_MODEL}"
        a_rec = labels[a_id]
        b_rec = ann_by_id.get(b_id)
        if b_rec is None:
            continue
        if _norm_label(a_rec.get("label")) != "pass":
            continue
        if _norm_label(b_rec.get("label")) != "pass":
            continue
        pairs.append(
            {
                "id": f"xsp-{len(pairs) + 1:03d}",
                "source_case_id": src,
                "question_type": item["metadata"].get("question_type", "unknown"),
                "source_split": item["metadata"].get("source_split", "dev"),
                "input": item["input"],
                "reference": item.get("reference"),
                "model_a": JUDGE_A_MODEL,
                "model_b": JUDGE_B_MODEL,
                "output_a": item["metadata"]["candidate_output"],
                "output_a_id": a_id,
                "label_a": _norm_label(a_rec.get("label")),
                "label_a_model": PROXY_MODEL,
                "output_b": generations[src],
                "output_b_id": b_id,
                "label_b": _norm_label(b_rec.get("label")),
                "label_b_model": PROXY_MODEL,
            }
        )

    _write_jsonl(Path(args.out), pairs)
    _write_jsonl(
        Path(args.out_labels),
        sorted(anns, key=lambda r: str(r["case_id"])),
    )
    print(
        f"Quality-matched both-pass pairs: {len(pairs)} / {len(selected)} sources "
        f"(by type {dict(Counter(p['question_type'] for p in pairs))})"
    )
    print(f"Wrote {args.out} and {args.out_labels}")


if __name__ == "__main__":
    main()
