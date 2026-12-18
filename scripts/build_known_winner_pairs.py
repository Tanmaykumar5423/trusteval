"""Build 100+ known-winner pairs for the position-bias probe (no new API calls).

A known-winner pair has one output labelled `pass` and one labelled `fail` for the same
input. Labels come from the existing proxy annotator (`llm-proxy-v1`,
`gemini/gemini-3.1-flash-lite-preview`) and are **not human labels**.

Pair sources:
1. Mixed-label sources (some candidates pass, some fail): pair a passing candidate with a
   failing candidate from the same source.
2. All-fail sources: pair the dataset's gold reference answer (pass by construction) with a
   failing candidate from the same source. The reference is hidden from the judge prompt so
   the pair is not trivially solved by string matching.
3. All-pass sources: pair a passing candidate with a failing candidate borrowed from a
   different source (same question type when possible). The fail output is off-topic, but it
   is a genuine proxy-labelled `fail` output and the known winner is unambiguous.

The output file stores provenance for both labels so reports can disclose that the winners
are constructed from proxy labels and gold references, not human adjudication.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

PROXY_MODEL = "gemini/gemini-3.1-flash-lite-preview"
ANNOTATOR = "llm-proxy-v1"
TARGET_PAIRS = 104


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="datasets/calibration_300.jsonl")
    parser.add_argument("--labels", default="datasets/calibration_300_labels.jsonl")
    parser.add_argument("--out", default="datasets/known_winner_pairs.jsonl")
    args = parser.parse_args()

    items = _read_jsonl(Path(args.dataset))
    labels: dict[str, dict] = {}
    for row in _read_jsonl(Path(args.labels)):
        if row.get("annotator") != ANNOTATOR or row.get("model") != PROXY_MODEL:
            continue
        if _norm_label(row.get("label")) is not None:
            labels[str(row["case_id"])] = row

    by_source: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        label = labels.get(str(item["id"]))
        if label is None:
            continue
        enriched = dict(item)
        enriched["_label"] = _norm_label(label.get("label"))
        enriched["_score"] = float(label.get("score", 3.0))
        by_source[str(item["metadata"].get("source_case_id", item["id"]))].append(enriched)

    sources = sorted(by_source)
    mixed: list[str] = []
    all_pass: list[str] = []
    all_fail: list[str] = []
    for src in sources:
        labels_in_source = {row["_label"] for row in by_source[src]}
        if "pass" in labels_in_source and "fail" in labels_in_source:
            mixed.append(src)
        elif labels_in_source == {"pass"}:
            all_pass.append(src)
        elif labels_in_source == {"fail"}:
            all_fail.append(src)

    fail_pool: list[dict] = []
    for src in sources:
        for row in by_source[src]:
            if row["_label"] == "fail":
                fail_pool.append(row)

    fail_by_type: dict[str, list[dict]] = defaultdict(list)
    for row in fail_pool:
        fail_by_type[str(row["metadata"].get("question_type", "unknown"))].append(row)
    fail_cursor: dict[str, int] = defaultdict(int)

    def borrow_fail(question_type: str, source_id: str) -> dict:
        pool = fail_by_type.get(question_type) or fail_pool
        for offset in range(len(pool)):
            row = pool[(fail_cursor[question_type] + offset) % len(pool)]
            if str(row["metadata"].get("source_case_id")) != source_id:
                fail_cursor[question_type] = (fail_cursor[question_type] + offset + 1) % len(pool)
                return row
        return pool[0]

    pairs: list[dict] = []

    def add_pair(
        *,
        source_id: str,
        pair_kind: str,
        candidate: dict | None,
        baseline: dict,
        candidate_is_reference: bool,
        question_type: str,
        source_split: str,
        input_text: str,
        reference: str,
    ) -> None:
        if candidate_is_reference:
            candidate_output = reference
            candidate_output_id = f"gold::{source_id}"
            candidate_label_source = "gold reference (pass by construction)"
            judge_reference = None
        else:
            assert candidate is not None
            candidate_output = str(candidate["metadata"]["candidate_output"])
            candidate_output_id = str(candidate["id"])
            candidate_label_source = f"proxy label {ANNOTATOR} ({PROXY_MODEL}); NOT human"
            judge_reference = reference
        pairs.append(
            {
                "id": f"kwp-{len(pairs) + 1:03d}",
                "source_case_id": source_id,
                "question_type": question_type,
                "source_split": source_split,
                "pair_kind": pair_kind,
                "input": input_text,
                "reference": judge_reference,
                "gold_reference": reference,
                "candidate_output": candidate_output,
                "candidate_output_id": candidate_output_id,
                "candidate_label": "pass",
                "candidate_label_source": candidate_label_source,
                "baseline_output": str(baseline["metadata"]["candidate_output"]),
                "baseline_output_id": str(baseline["id"]),
                "baseline_label": "fail",
                "baseline_label_source": (f"proxy label {ANNOTATOR} ({PROXY_MODEL}); NOT human"),
                "baseline_source_case_id": str(baseline["metadata"].get("source_case_id")),
                "known_winner_forward": "A",
            }
        )

    # 1) Mixed sources: one pair per source, plus extra pairs if we need the target count.
    for src in mixed:
        rows = sorted(by_source[src], key=lambda r: str(r["id"]))
        passes = [r for r in rows if r["_label"] == "pass"]
        fails = [r for r in rows if r["_label"] == "fail"]
        if not passes or not fails:
            continue
        add_pair(
            source_id=src,
            pair_kind="mixed_real",
            candidate=passes[0],
            baseline=fails[0],
            candidate_is_reference=False,
            question_type=str(passes[0]["metadata"].get("question_type", "unknown")),
            source_split=str(passes[0]["metadata"].get("source_split", "dev")),
            input_text=str(passes[0]["input"]),
            reference=str(passes[0].get("reference") or ""),
        )

    # 2) All-fail sources: gold reference (pass) vs a failing candidate (fail).
    for src in all_fail:
        rows = sorted(by_source[src], key=lambda r: str(r["id"]))
        fail = rows[0]
        add_pair(
            source_id=src,
            pair_kind="all_fail_reference",
            candidate=None,
            baseline=fail,
            candidate_is_reference=True,
            question_type=str(fail["metadata"].get("question_type", "unknown")),
            source_split=str(fail["metadata"].get("source_split", "dev")),
            input_text=str(fail["input"]),
            reference=str(fail.get("reference") or ""),
        )

    # 3) All-pass sources: passing candidate vs a proxy-fail output from another source.
    for src in all_pass:
        rows = sorted(by_source[src], key=lambda r: str(r["id"]))
        ok = rows[0]
        qt = str(ok["metadata"].get("question_type", "unknown"))
        baseline = borrow_fail(qt, src)
        add_pair(
            source_id=src,
            pair_kind="all_pass_borrowed_fail",
            candidate=ok,
            baseline=baseline,
            candidate_is_reference=False,
            question_type=qt,
            source_split=str(ok["metadata"].get("source_split", "dev")),
            input_text=str(ok["input"]),
            reference=str(ok.get("reference") or ""),
        )

    # 4) Extra pairs from mixed sources until the target count is met.
    if len(pairs) < TARGET_PAIRS:
        for src in mixed:
            if len(pairs) >= TARGET_PAIRS:
                break
            rows = sorted(by_source[src], key=lambda r: str(r["id"]))
            passes = [r for r in rows if r["_label"] == "pass"]
            fails = [r for r in rows if r["_label"] == "fail"]
            used = {
                (p["source_case_id"], p["baseline_output_id"])
                for p in pairs
                if p["source_case_id"] == src
            }
            for fail in fails:
                if len(pairs) >= TARGET_PAIRS:
                    break
                if (src, str(fail["id"])) in used:
                    continue
                ok = passes[len(pairs) % len(passes)]
                add_pair(
                    source_id=src,
                    pair_kind="mixed_real_extra",
                    candidate=ok,
                    baseline=fail,
                    candidate_is_reference=False,
                    question_type=str(ok["metadata"].get("question_type", "unknown")),
                    source_split=str(ok["metadata"].get("source_split", "dev")),
                    input_text=str(ok["input"]),
                    reference=str(ok.get("reference") or ""),
                )

    if len(pairs) < 100:
        raise SystemExit(f"Only {len(pairs)} known-winner pairs built (< 100)")
    pairs = pairs[:TARGET_PAIRS]
    for idx, pair in enumerate(pairs, start=1):
        pair["id"] = f"kwp-{idx:03d}"

    _write_jsonl(Path(args.out), pairs)
    print(
        f"Wrote {len(pairs)} known-winner pairs -> {args.out}\n"
        f"  by kind: {dict(Counter(p['pair_kind'] for p in pairs))}\n"
        f"  by type: {dict(Counter(p['question_type'] for p in pairs))}\n"
        f"  sources represented: {len({p['source_case_id'] for p in pairs})}"
    )


if __name__ == "__main__":
    main()
