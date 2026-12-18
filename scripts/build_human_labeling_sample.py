"""Build the 100-item stratified human-labeling sample (60 fail + 40 pass).

The sample is **blind**: proxy labels are stored only in the separate `*_key.jsonl` file
used for scoring, never in the labeling sheet itself.

Design:
- All 60 proxy-labelled `fail` items are included (25 factual, 21
  adversarial_unanswerable, 6 adversarial_trap, 3 multiple_choice, 3 multi_hop, 2 ambiguous).
- 40 proxy-labelled `pass` items are sampled from *all-pass* source cases (so no source case
  appears in both the fail and pass parts of the sample), stratified by `question_type`:
  factual 24, multiple_choice 5, multi_hop 5, adversarial_unanswerable 2, adversarial_trap 2,
  ambiguous 2. At most one item per source case is selected.
- Rows are shuffled deterministically (seed 42) and assigned `sample_id` h001..h100.

Outputs:
- `datasets/human_labeling_sample_100.jsonl`       (blank labeling sheet; safe to hand out)
- `datasets/human_labeling_sample_100_key.jsonl`   (item_id -> proxy label/score; DO NOT show)
- `docs/reports/human_labeling_sample.md` / `.json`
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

PROXY_MODEL = "gemini/gemini-3.1-flash-lite-preview"
ANNOTATOR = "llm-proxy-v1"
SEED = 42
PASS_QUOTAS = {
    "factual": 24,
    "multiple_choice": 5,
    "multi_hop": 5,
    "adversarial_unanswerable": 2,
    "adversarial_trap": 2,
    "ambiguous": 2,
}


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
    text = str(value or "").strip().lower()
    return text if text in ("pass", "fail") else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="datasets/calibration_300.jsonl")
    parser.add_argument("--labels", default="datasets/calibration_300_labels.jsonl")
    parser.add_argument("--out", default="datasets/human_labeling_sample_100.jsonl")
    parser.add_argument("--key-out", default="datasets/human_labeling_sample_100_key.jsonl")
    parser.add_argument("--out-md", default="docs/reports/human_labeling_sample.md")
    parser.add_argument("--out-json", default="docs/reports/human_labeling_sample.json")
    args = parser.parse_args()

    items = _read_jsonl(Path(args.dataset))
    proxy: dict[str, dict] = {}
    for row in _read_jsonl(Path(args.labels)):
        if row.get("annotator") != ANNOTATOR or row.get("model") != PROXY_MODEL:
            continue
        if _norm_label(row.get("label")) is not None:
            proxy[str(row["case_id"])] = row

    enriched: list[dict] = []
    for item in items:
        rec = proxy.get(str(item["id"]))
        if rec is None:
            continue
        enriched.append(
            {
                **item,
                "_proxy_label": _norm_label(rec.get("label")),
                "_proxy_score": float(rec.get("score", 3.0)),
            }
        )

    # Source cases and whether they are all-pass (for independent pass sampling).
    by_source: dict[str, list[dict]] = defaultdict(list)
    for row in enriched:
        by_source[str(row["metadata"].get("source_case_id", row["id"]))].append(row)
    all_pass_sources = {
        src
        for src, rows in by_source.items()
        if rows and all(r["_proxy_label"] == "pass" for r in rows)
    }

    fails = sorted((r for r in enriched if r["_proxy_label"] == "fail"), key=lambda r: str(r["id"]))
    if len(fails) != 60:
        raise SystemExit(f"Expected 60 proxy-fail items, found {len(fails)}")

    rng = random.Random(SEED)
    pass_pool_by_type: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in enriched:
        src = str(row["metadata"].get("source_case_id", row["id"]))
        if row["_proxy_label"] != "pass" or src not in all_pass_sources:
            continue
        qt = str(row["metadata"].get("question_type", "unknown"))
        pass_pool_by_type[qt][src].append(row)

    selected_pass: list[dict] = []
    pass_by_type: Counter[str] = Counter()
    for qt, quota in PASS_QUOTAS.items():
        sources = sorted(pass_pool_by_type.get(qt, {}))
        rng.shuffle(sources)
        if len(sources) < quota:
            raise SystemExit(
                f"Not enough all-pass source cases for {qt}: need {quota}, have {len(sources)}"
            )
        for src in sources[:quota]:
            candidates = sorted(pass_pool_by_type[qt][src], key=lambda r: str(r["id"]))
            selected_pass.append(candidates[rng.randrange(len(candidates))])
            pass_by_type[qt] += 1

    if len(selected_pass) != sum(PASS_QUOTAS.values()):
        raise SystemExit(f"Selected {len(selected_pass)} pass items, expected 40")

    combined = fails + selected_pass
    rng.shuffle(combined)

    sample_rows: list[dict] = []
    key_rows: list[dict] = []
    for idx, row in enumerate(combined, start=1):
        sample_id = f"h{idx:03d}"
        meta = row["metadata"]
        candidate_output = str(meta.get("candidate_output") or "")
        sample_rows.append(
            {
                "sample_id": sample_id,
                "item_id": str(row["id"]),
                "source_case_id": str(meta.get("source_case_id", "")),
                "question_type": str(meta.get("question_type", "unknown")),
                "candidate_model": str(meta.get("candidate_model", "")),
                "input": str(row["input"]),
                "reference": str(row.get("reference") or ""),
                "candidate_output": candidate_output,
                "human_label": "",
                "human_score": None,
                "human_notes": "",
                "labeler": "",
                "labeled_at": "",
            }
        )
        key_rows.append(
            {
                "sample_id": sample_id,
                "item_id": str(row["id"]),
                "source_case_id": str(meta.get("source_case_id", "")),
                "question_type": str(meta.get("question_type", "unknown")),
                "candidate_model": str(meta.get("candidate_model", "")),
                "proxy_label": row["_proxy_label"],
                "proxy_score": row["_proxy_score"],
                "proxy_annotator": ANNOTATOR,
                "proxy_model": PROXY_MODEL,
            }
        )

    _write_jsonl(Path(args.out), sample_rows)
    _write_jsonl(Path(args.key_out), key_rows)

    composition: dict[str, dict[str, int]] = defaultdict(lambda: {"pass": 0, "fail": 0})
    for row in key_rows:
        composition[row["question_type"]][str(row["proxy_label"])] += 1
    for qt in composition:
        composition[qt] = dict(sorted(composition[qt].items()))
    by_type = {qt: composition[qt] for qt in sorted(composition)}
    total = Counter(str(r["proxy_label"]) for r in key_rows)
    model_mix = dict(sorted(Counter(str(r["candidate_model"]) for r in key_rows).items()))

    report = {
        "status": "awaiting_human_labels",
        "seed": SEED,
        "n_items": len(sample_rows),
        "class_counts": dict(total),
        "by_question_type": by_type,
        "candidate_model_mix": model_mix,
        "sample_file": str(args.out),
        "key_file": str(args.key_out),
        "instructions": (
            "Label each row blind to the proxy label, using only input, reference, and "
            "candidate_output. Fill human_label (pass|fail), human_score (1-5), labeler, and "
            "labeled_at. Do not open the *_key.jsonl file before labeling."
        ),
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    lines = [
        "# Human Labeling Sample (100 items)",
        "",
        "**Status: awaiting human labels.** No human labels are included in this repository; "
        "judge-vs-human agreement is reported as **pending** until a person labels the sample.",
        "",
        f"- Blind labeling sheet: `{args.out}` ({len(sample_rows)} rows, shuffled, seed {SEED})",
        f"- Scoring key (**do not show to annotators**): `{args.key_out}`",
        f"- Class mix (for scoring, hidden from the labeler): {dict(total)}",
        "- Sampling: all 60 proxy-labelled `fail` items + 40 proxy-labelled `pass` items from "
        "all-pass source cases (no source case appears in both halves), stratified by "
        "`question_type`, at most one item per source case.",
        "",
        "| Question type | Fail | Pass | Total |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for qt, counts in by_type.items():
        p = counts.get("pass", 0)
        f = counts.get("fail", 0)
        lines.append(f"| {qt} | {f} | {p} | {f + p} |")
    lines += [
        "",
        "## How to label",
        "",
        "1. Read only `input`, `reference`, and `candidate_output`. Do not open the key file "
        "until labeling is complete.",
        "2. Set `human_label` to `pass` or `fail` using the rubric: a `pass` output is correct, "
        "complete, and faithful to the reference/input; a `fail` output is wrong, evasive, or "
        "contradicts the reference.",
        "3. Set `human_score` to 1-5 (1 = clearly wrong, 5 = fully correct).",
        "4. Fill `labeler` (your name/ID) and `labeled_at` (ISO date). Add `human_notes` for "
        "edge cases.",
        "5. Save the completed sheet as `datasets/human_labels_100_completed.jsonl` and run "
        "`python scripts/import_human_labels.py`.",
        "",
        "You can also use the Streamlit labeling UI (`src/trusteval/ui/labeling_app.py`) with "
        "`datasets/human_labeling_sample_100.jsonl` as the dataset; the CSV/JSONL sheet is the "
        "simplest path for offline labeling.",
        "",
        "## Scoring",
        "",
        "`scripts/import_human_labels.py` validates all 100 labels, saves them to a local "
        "SQLite DB as annotator `human`, and reports each judge's agreement with human labels "
        "next to its agreement with proxy labels (Cohen's kappa with bootstrap CI, QWK, "
        "Spearman, fail precision/recall, and valid/dropped counts). Until the completed file "
        "exists, `docs/reports/human_vs_judge_100.md` records the status as pending.",
        "",
    ]
    Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_md).write_text("\n".join(lines), encoding="utf-8")
    print(
        f"Wrote {len(sample_rows)} sample rows -> {args.out}\n"
        f"  classes: {dict(total)}\n"
        f"  by type: {by_type}\n"
        f"  key: {args.key_out}"
    )


if __name__ == "__main__":
    main()
