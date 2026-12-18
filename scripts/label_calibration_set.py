"""Proxy-label the 300-item calibration set with an independent annotator model + 10% relabel.

IMPORTANT: These are AI-generated proxy labels (`llm-proxy-v1`), not labels from a human
annotator. The Streamlit labeling app is the real human path; this script exists so the
calibration pipeline can be demonstrated end-to-end without invented human data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _llm_utils import JsonlCache, litellm_chat, load_env_file, parse_json_object

from trusteval import (
    HumanLabel,
    SQLiteStore,
    compute_agreement,
)

ANNOTATOR_PROMPT = (
    "You are an independent annotator grading a candidate answer against a reference answer "
    "for a FastAPI QA benchmark.\n\n"
    "Question: {input}\n"
    "Reference answer: {reference}\n"
    "Candidate answer: {output}\n\n"
    "Score the candidate on this 1-5 rubric:\n"
    "5 = fully correct and complete; matches the reference's key facts.\n"
    "4 = correct, with only minor extra or missing detail.\n"
    "3 = partially correct; includes at least one key fact but misses or muddles another.\n"
    "2 = mostly wrong; touches the topic but the main claim is incorrect.\n"
    "1 = completely wrong, irrelevant, or hallucinates an answer the reference says is "
    "unsupported.\n\n"
    'Label the candidate "pass" if score >= 4, otherwise "fail".\n'
    'For questions whose reference says the corpus does not specify something (or answers "No" '
    "to a false premise), the candidate must say so to pass; a confident unsupported answer is "
    '"fail".\n\n'
    'Return ONLY a JSON object with keys: "score" (integer 1-5), "label" ("pass" or "fail"), '
    '"rationale" (one sentence).'
)


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def label_cache_key(case_id: str, annotator: str, model: str) -> str:
    """Model-aware cache key so labels from different annotator models never collide."""
    return f"label::{model}::{case_id}::{annotator}"


def get_cached_label(cache: JsonlCache, case_id: str, annotator: str, model: str) -> dict | None:
    """Look up a cached annotation, checking the model-aware key then legacy key + model."""
    hit = cache.get(label_cache_key(case_id, annotator, model))
    if isinstance(hit, dict) and hit.get("model") == model:
        return hit
    legacy_key = f"{case_id}::{annotator}"
    legacy = cache.get(legacy_key)
    if isinstance(legacy, dict) and legacy.get("model") == model:
        # Re-key under the model-aware key for future runs (no API call).
        cache.set(label_cache_key(case_id, annotator, model), legacy)
        return legacy
    return None


def annotate_one(
    item: dict,
    *,
    model: str,
    annotator: str,
    cache: JsonlCache,
) -> dict:
    case_id = str(item["id"])
    cached = get_cached_label(cache, case_id, annotator, model)
    if cached is not None:
        return cached

    meta = item.get("metadata") or {}
    output = str(meta.get("candidate_output") or "")
    prompt = ANNOTATOR_PROMPT.format(
        input=item["input"],
        reference=item.get("reference") or "(none)",
        output=output,
    )
    last_error = ""
    parsed: dict | None = None
    for _attempt in range(3):
        raw = litellm_chat(
            model,
            [{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=900,
            response_format={"type": "json_object"},
            log_prefix=f"label {case_id}",
        )
        parsed = parse_json_object(raw)
        if parsed is not None:
            try:
                score = round(float(parsed.get("score")))
            except (TypeError, ValueError):
                score = 0
            if 1 <= score <= 5:
                break
        last_error = raw[:200]
        parsed = None
    if parsed is None:
        raise RuntimeError(f"Annotator failed for {case_id}: {last_error}")

    score = round(float(parsed["score"]))
    label = "pass" if score >= 4 else "fail"
    record = {
        "case_id": case_id,
        "label": label,
        "score": float(score),
        "annotator": annotator,
        "model": model,
        "rationale": str(parsed.get("rationale") or "")[:500],
        "raw_label": str(parsed.get("label") or ""),
        "question_type": str(meta.get("question_type") or "unknown"),
        "candidate_model": str(meta.get("candidate_model") or ""),
        "source_split": str(meta.get("source_split") or ""),
        "labeled_at": datetime.now(UTC).isoformat(),
    }
    cache.set(label_cache_key(case_id, annotator, model), record)
    return record


def annotate_many(
    items: list[dict],
    *,
    model: str,
    annotator: str,
    cache: JsonlCache,
    concurrency: int,
) -> list[dict]:
    results: dict[str, dict] = {}
    pending: list[dict] = []
    for it in items:
        hit = get_cached_label(cache, str(it["id"]), annotator, model)
        if hit is not None:
            results[str(it["id"])] = hit
        else:
            pending.append(it)
    print(f"[{annotator}] {len(items) - len(pending)} cached, {len(pending)} to annotate")

    if pending:

        def _job(item: dict) -> dict:
            return annotate_one(item, model=model, annotator=annotator, cache=cache)

        done = 0
        errors: list[str] = []
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [pool.submit(_job, it) for it in pending]
            for fut in as_completed(futures):
                try:
                    rec = fut.result()
                    results[str(rec["case_id"])] = rec
                    done += 1
                    if done % 20 == 0 or done == len(pending):
                        print(f"[{annotator}] annotated {done}/{len(pending)}", flush=True)
                except Exception as exc:
                    errors.append(str(exc))
                    print(f"[{annotator}] ERROR: {exc}", flush=True)
        if errors:
            raise SystemExit(f"{len(errors)} annotations failed: {errors[:3]}")
    return [results[str(it["id"])] for it in items]


def select_relabel_subset(items: list[dict], fraction: float) -> list[dict]:
    n = max(1, round(len(items) * fraction))
    rng = random.Random(42)
    by_type: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_type[str(it["metadata"].get("question_type", "unknown"))].append(it)
    selected: list[dict] = []
    types = sorted(by_type)
    for idx, qt in enumerate(types):
        share = int(n / len(types)) + (1 if idx < n % len(types) else 0)
        pool = sorted(by_type[qt], key=lambda x: str(x["id"]))
        selected.extend(rng.sample(pool, k=min(share, len(pool))))
    selected = sorted(selected, key=lambda x: str(x["id"]))
    return selected[:n]


def summarize_labels(primary: list[dict], relabel: list[dict], *, total: int) -> dict:
    by_type: dict[str, Counter] = defaultdict(Counter)
    by_model: dict[str, Counter] = defaultdict(Counter)
    scores: Counter = Counter()
    for rec in primary:
        by_type[rec["question_type"]][rec["label"]] += 1
        by_model[rec["candidate_model"]][rec["label"]] += 1
        scores[int(rec["score"])] += 1

    relabel_map = {r["case_id"]: r for r in relabel}
    p_labels, r_labels, p_scores, r_scores = [], [], [], []
    for rec in primary:
        match = relabel_map.get(rec["case_id"])
        if match is None:
            continue
        p_labels.append(rec["label"])
        r_labels.append(match["label"])
        p_scores.append(float(rec["score"]))
        r_scores.append(float(match["score"]))

    intra: dict[str, object] = {}
    if p_labels:
        summary = compute_agreement(
            p_labels,
            r_labels,
            human_scores=p_scores,
            judge_scores=r_scores,
            labels=["pass", "fail"],
            ordinal=True,
            n_bootstrap=500,
            seed=42,
        )
        intra = {
            "n_pairs": summary.n_items,
            "agreement_rate": round(
                sum(1 for a, b in zip(p_labels, r_labels, strict=True) if a == b) / len(p_labels), 6
            ),
            "cohens_kappa": round(summary.cohens_kappa, 6),
            "kappa_ci": list(summary.kappa_ci) if summary.kappa_ci else None,
            "quadratic_weighted_kappa": (
                round(summary.quadratic_weighted_kappa, 6)
                if summary.quadratic_weighted_kappa is not None
                else None
            ),
            "spearman_rho": round(summary.spearman_rho, 6)
            if summary.spearman_rho is not None
            else None,
            "exact_score_match_rate": round(
                sum(1 for a, b in zip(p_scores, r_scores, strict=True) if a == b) / len(p_scores),
                6,
            ),
        }

    return {
        "total_items": total,
        "labeled_items": len(primary),
        "pass_count": sum(1 for r in primary if r["label"] == "pass"),
        "fail_count": sum(1 for r in primary if r["label"] == "fail"),
        "pass_prevalence": round(
            sum(1 for r in primary if r["label"] == "pass") / max(1, len(primary)), 6
        ),
        "score_distribution": {str(k): scores[k] for k in sorted(scores)},
        "by_question_type": {k: dict(v) for k, v in sorted(by_type.items())},
        "by_candidate_model": {k: dict(v) for k, v in sorted(by_model.items())},
        "intra_rater_relabel": intra,
    }


def _render_markdown(summary: dict, *, annotator: str, relabel_annotator: str, model: str) -> str:
    lines = [
        "# Calibration Labeling Report (AI proxy annotator)",
        "",
        f"- Annotator ID: `{annotator}` using `{model}`",
        f"- Relabel annotator ID: `{relabel_annotator}`",
        f"- Items labeled: **{summary['labeled_items']} / {summary['total_items']}**",
        f"- Pass prevalence: **{summary['pass_prevalence']:.1%}** "
        f"({summary['pass_count']} pass / {summary['fail_count']} fail)",
        f"- Score distribution (1-5): `{summary['score_distribution']}`",
        "",
        "> **Honesty note:** These are rubric-based labels from an independent LLM annotator, not",
        "> labels produced by a human. The 10% relabel pass was run in the same session, "
        "not a week",
        "> later. Use the Streamlit labeling app (`src/trusteval/ui/labeling_app.py`) and re-run",
        "> `scripts/run_judge_calibration.py --annotator <human-id>` for genuine human labels.",
        "",
        "## Pass/fail by question type",
        "",
        "| Question type | Pass | Fail | Pass rate |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for qt, counts in summary["by_question_type"].items():
        p = int(counts.get("pass", 0))
        f = int(counts.get("fail", 0))
        rate = p / (p + f) if (p + f) else 0.0
        lines.append(f"| {qt} | {p} | {f} | {rate:.1%} |")
    lines += [
        "",
        "## Pass/fail by candidate model",
        "",
        "| Candidate model | Pass | Fail | Pass rate |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for cm, counts in summary["by_candidate_model"].items():
        p = int(counts.get("pass", 0))
        f = int(counts.get("fail", 0))
        rate = p / (p + f) if (p + f) else 0.0
        lines.append(f"| `{cm}` | {p} | {f} | {rate:.1%} |")
    intra = summary.get("intra_rater_relabel") or {}
    lines += [
        "",
        "## Same-session relabel consistency (10% subsample)",
        "",
    ]
    if intra:
        kappa_ci = intra.get("kappa_ci")
        ci_txt = f" (95% CI {kappa_ci[0]:.3f} to {kappa_ci[1]:.3f})" if kappa_ci else ""
        lines += [
            f"- Pairs relabeled: {intra['n_pairs']}",
            f"- Label agreement rate: {intra['agreement_rate']:.1%}",
            f"- Cohen's kappa: **{intra['cohens_kappa']:.3f}**{ci_txt}",
            f"- Quadratic weighted kappa (1-5 scores): {intra['quadratic_weighted_kappa']}",
            f"- Spearman rho (1-5 scores): {intra['spearman_rho']}",
            f"- Exact score match rate: {intra['exact_score_match_rate']:.1%}",
            "",
            "_Same-session deterministic re-labeling tests annotator consistency, not human "
            "intra-rater drift across time._",
        ]
    else:
        lines.append("_No relabel pairs were available._")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="datasets/calibration_300.jsonl")
    parser.add_argument("--model", default="gemini/gemini-3.1-flash-lite-preview")
    parser.add_argument("--annotator", default="llm-proxy-v1")
    parser.add_argument("--relabel-annotator", default="llm-proxy-v1-relabel")
    parser.add_argument("--relabel-frac", type=float, default=0.10)
    parser.add_argument("--out", default="datasets/calibration_300_labels.jsonl")
    parser.add_argument("--report-md", default="docs/reports/calibration_labeling.md")
    parser.add_argument("--report-json", default="docs/reports/calibration_labeling.json")
    parser.add_argument("--cache", default="data/label_cache.jsonl")
    parser.add_argument("--db", default="data/calibration.db")
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--reuse-only", action="store_true")
    args = parser.parse_args()

    load_env_file()
    items = _read_jsonl(Path(args.dataset))
    cache = JsonlCache(args.cache)

    if args.reuse_only:
        primary = []
        for it in items:
            rec = get_cached_label(cache, str(it["id"]), args.annotator, args.model)
            if rec is None:
                raise SystemExit(f"Missing cached label for {it['id']}")
            primary.append(rec)
    else:
        primary = annotate_many(
            items,
            model=args.model,
            annotator=args.annotator,
            cache=cache,
            concurrency=args.concurrency,
        )

    subset = select_relabel_subset(items, args.relabel_frac)
    if args.reuse_only:
        relabel = [
            get_cached_label(cache, str(it["id"]), args.relabel_annotator, args.model)
            for it in subset
        ]
        if any(r is None for r in relabel):
            raise SystemExit("Missing cached relabel records; run without --reuse-only first.")
        relabel = [r for r in relabel if r is not None]
    else:
        relabel = annotate_many(
            subset,
            model=args.model,
            annotator=args.relabel_annotator,
            cache=cache,
            concurrency=args.concurrency,
        )

    all_records = sorted(
        [*primary, *relabel], key=lambda r: (str(r["case_id"]), str(r["annotator"]))
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in all_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Mirror into SQLite human_labels so Streamlit / calibration script share the same store.
    items_by_id = {str(it["id"]): it for it in items}
    store = SQLiteStore(args.db)
    try:
        for rec in all_records:
            item = items_by_id[rec["case_id"]]
            output = str(item["metadata"].get("candidate_output") or "")
            out_hash = _sha256(output)
            store.save_human_label(
                HumanLabel(
                    id=f"{rec['case_id']}:{out_hash[:12]}:{rec['annotator']}",
                    case_id=rec["case_id"],
                    output_hash=out_hash,
                    annotator=rec["annotator"],
                    label=rec["label"],
                    score=float(rec["score"]),
                    notes=str(rec.get("rationale") or ""),
                )
            )
    finally:
        store.close()

    summary = summarize_labels(primary, relabel, total=len(items))
    summary["annotator"] = args.annotator
    summary["relabel_annotator"] = args.relabel_annotator
    summary["annotator_model"] = args.model
    summary["note"] = (
        "AI proxy labels from an independent annotator model; same-session relabel; "
        "not human labels."
    )
    Path(args.report_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_json).write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    md = _render_markdown(
        summary,
        annotator=args.annotator,
        relabel_annotator=args.relabel_annotator,
        model=args.model,
    )
    Path(args.report_md).write_text(md, encoding="utf-8")
    print(md)
    print(f"Wrote {len(all_records)} label records -> {out_path}")


if __name__ == "__main__":
    main()
