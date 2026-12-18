"""Exploratory non-Gemini judge check via OpenRouter's free Nemotron model.

This is **not** a replacement for the 300-item Gemini calibration. It is a small
cross-family sanity check: 30 calibration items (20 proxy-pass, 10 proxy-fail) are judged
by `nvidia/nemotron-3.5-lightning:free` through OpenRouter's OpenAI-compatible endpoint,
then compared against the same AI proxy labels (`llm-proxy-v1`,
`gemini/gemini-3.1-flash-lite-preview`; NOT human labels).

Outputs:
- `data/openrouter_cache.jsonl` (per-item cached raw replies)
- `docs/reports/non_gemini_check.md`
- `docs/reports/non_gemini_check.json`

The free endpoint is rate-limited; failures are reported as parse/request failures, not
silently converted to `fail` labels.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _llm_utils import JsonlCache, load_env_file, openrouter_chat, parse_json_object

from trusteval import compute_agreement

PROXY_MODEL = "gemini/gemini-3.1-flash-lite-preview"
ANNOTATOR = "llm-proxy-v1"
NON_GEMINI_MODEL = "nvidia/nemotron-3.5-lightning:free"
RUBRIC_TEMPLATE = (
    "Evaluate the assistant output against the input and reference.\n"
    'Return ONLY valid JSON with keys: "score" (1-5), "label" ("pass"|"fail"), "rationale" '
    "(at most 15 words). Keep the answer short; do not include any other text.\n\n"
    "Input: {input}\nReference: {reference}\nOutput: {output}\n"
)


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _norm_label(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    return text if text in ("pass", "fail") else None


def _remaining_quota(api_key: str) -> dict[str, object]:
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/key",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        data = payload.get("data") or {}
        return {
            "limit_remaining": data.get("limit_remaining"),
            "usage": data.get("usage"),
            "limit": data.get("limit"),
            "is_free_tier": data.get("is_free_tier"),
        }
    except Exception as exc:  # pragma: no cover - network diagnostic
        return {"error": str(exc)}


def _select_items(
    items: list[dict], labels: dict[str, str], n_pass: int, n_fail: int
) -> list[dict]:
    by_type_label: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for item in items:
        cid = str(item["id"])
        label = labels.get(cid)
        if label is None:
            continue
        qt = str(item["metadata"].get("question_type", "unknown"))
        by_type_label[(qt, label)].append(item)
    for key in by_type_label:
        by_type_label[key].sort(key=lambda r: str(r["id"]))

    selected: list[dict] = []
    # Round-robin across question types for each class.
    for label, want in (("fail", n_fail), ("pass", n_pass)):
        types = sorted(qt for qt, lbl in by_type_label if lbl == label)
        idx = 0
        taken = 0
        while taken < want:
            added = False
            for qt in types:
                pool = by_type_label[(qt, label)]
                if idx < len(pool):
                    selected.append(pool[idx])
                    taken += 1
                    added = True
                    if taken >= want:
                        break
            if not added:
                break
            idx += 1
    order = {str(r["id"]): i for i, r in enumerate(items)}
    selected.sort(key=lambda r: order[str(r["id"])])
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="datasets/calibration_300.jsonl")
    parser.add_argument("--labels", default="datasets/calibration_300_labels.jsonl")
    parser.add_argument("--cache", default="data/openrouter_cache.jsonl")
    parser.add_argument("--model", default=NON_GEMINI_MODEL)
    parser.add_argument("--n-pass", type=int, default=20)
    parser.add_argument("--n-fail", type=int, default=10)
    parser.add_argument("--out", default="docs/reports/non_gemini_check.md")
    parser.add_argument("--json-out", default="docs/reports/non_gemini_check.json")
    parser.add_argument(
        "--retry-errors",
        action="store_true",
        help="Re-call the API for cached request/parse errors (default: replay cache only).",
    )
    args = parser.parse_args()

    load_env_file()
    # `.env` here contains a stale OPENROUTER_API_KEY (401); the valid key is in the
    # process environment's OPENAI_API_KEY (also exposed as ANTHROPIC_API_KEY). Prefer
    # OPENAI_API_KEY and fail clearly if it is missing.
    api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENROUTER_API_KEY") or ""

    items = _read_jsonl(Path(args.dataset))
    primary_labels: dict[str, dict] = {}
    for row in _read_jsonl(Path(args.labels)):
        if row.get("annotator") != ANNOTATOR or row.get("model") != PROXY_MODEL:
            continue
        if _norm_label(row.get("label")) is not None:
            primary_labels[str(row["case_id"])] = row
    label_by_id = {cid: _norm_label(rec.get("label")) for cid, rec in primary_labels.items()}

    selected = _select_items(items, label_by_id, args.n_pass, args.n_fail)
    if len(selected) < args.n_pass + args.n_fail:
        raise SystemExit(
            f"Only selected {len(selected)} items (wanted {args.n_pass + args.n_fail})"
        )
    type_counts = Counter(str(i["metadata"].get("question_type", "unknown")) for i in selected)
    print(
        f"Selected {len(selected)} items: "
        f"{dict(Counter(label_by_id[str(i['id'])] for i in selected))}; "
        f"types {dict(type_counts)}",
        flush=True,
    )

    cache = JsonlCache(args.cache)
    records: list[dict] = []
    n_calls = 0
    n_api_attempts = 0
    n_cache_hits = 0
    n_failures = 0
    for idx, item in enumerate(selected, start=1):
        cid = str(item["id"])
        meta = item["metadata"]
        prompt = RUBRIC_TEMPLATE.format(
            input=item["input"],
            reference=item.get("reference") or "",
            output=meta.get("candidate_output") or "",
        )
        key = f"non-gemini::{args.model}::{cid}"
        cached = cache.get(key)
        replay = isinstance(cached, dict) and (
            cached.get("status") == "ok" or not args.retry_errors
        )
        if replay:
            rec = cached
            n_cache_hits += 1
        else:
            if not api_key.startswith("sk-or-"):
                raise SystemExit(
                    "No valid OpenRouter key in OPENAI_API_KEY/OPENROUTER_API_KEY; "
                    "cache replay is available without a key for the recorded items."
                )
            n_api_attempts += 1

            def _extract_judgment(raw: str) -> tuple[dict[str, object] | None, str]:
                """Parse JSON, falling back to regex when truncated by the token limit."""
                parsed = parse_json_object(raw)
                if parsed is not None:
                    return parsed, "ok"
                label_match = re.search(
                    r'"label"\s*:\s*"(pass|fail)"', raw or "", flags=re.IGNORECASE
                )
                score_match = re.search(r'"score"\s*:\s*([1-5](?:\.\d+)?)', raw or "")
                if label_match:
                    return (
                        {
                            "label": label_match.group(1).lower(),
                            "score": float(score_match.group(1)) if score_match else None,
                            "rationale": "(salvaged from truncated JSON)",
                        },
                        "ok_salvaged",
                    )
                return None, "parse_error"

            rec = {"case_id": cid, "model": args.model, "requested_at": time.time()}
            try:
                text = openrouter_chat(
                    args.model,
                    [{"role": "user", "content": prompt}],
                    api_key=api_key,
                    temperature=0.0,
                    max_tokens=4096,
                    response_format={"type": "json_object"},
                    timeout=240.0,
                    max_attempts=4,
                    log_prefix=f"non-gemini {idx}/{len(selected)}",
                )
                n_calls += 1
                parsed, parse_status = _extract_judgment(text)
                label = _norm_label((parsed or {}).get("label"))
                score = (parsed or {}).get("score")
                try:
                    score_val = float(score) if score is not None else None
                except (TypeError, ValueError):
                    score_val = None
                rec.update(
                    {
                        "raw_text": text[:4000],
                        "label": label,
                        "score": score_val,
                        "rationale": str((parsed or {}).get("rationale") or "")[:800],
                        "status": "ok" if label is not None else parse_status,
                    }
                )
            except Exception as exc:
                n_failures += 1
                rec.update({"status": "request_error", "error": str(exc)[:800]})
            # Persist successes and failures so the report rebuilds from cache with zero calls.
            if rec.get("status") == "ok" and rec.get("label") is not None:
                pass
            elif rec.get("status") == "ok":
                rec["status"] = "parse_error"
            cache.set(key, rec)
        records.append(rec)
        status = rec.get("status")
        lbl = rec.get("label")
        print(
            f"  [{idx:02d}/{len(selected)}] {cid}: status={status} label={lbl} "
            f"proxy={label_by_id.get(cid)}",
            flush=True,
        )

    human_labels: list[str] = []
    human_scores: list[float] = []
    judge_labels: list[str] = []
    judge_scores: list[float] = []
    dropped = 0
    for rec in records:
        cid = str(rec["case_id"])
        pred = _norm_label(rec.get("label"))
        if rec.get("status") != "ok" or pred is None:
            dropped += 1
            continue
        human_labels.append(str(label_by_id[cid]))
        human_scores.append(float(primary_labels[cid].get("score", 3.0)))
        judge_labels.append(pred)
        judge_scores.append(float(rec.get("score") or 3.0))

    agreement = None
    if human_labels:
        agreement = compute_agreement(
            human_labels,
            judge_labels,
            human_scores=human_scores,
            judge_scores=judge_scores,
            labels=["pass", "fail"],
            n_dropped=dropped,
            parse_failure_rate=dropped / len(records) if records else 0.0,
            n_bootstrap=1000,
        )
    n_request_errors = sum(1 for rec in records if rec.get("status") == "request_error")
    n_parse_errors = sum(1 for rec in records if rec.get("status") == "parse_error")
    quota = _remaining_quota(api_key) if n_api_attempts > 0 and api_key else None
    if quota is not None:
        print(f"OpenRouter quota after run: {quota}", flush=True)

    payload: dict[str, object] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model,
        "endpoint": "openrouter.ai/api/v1/chat/completions",
        "dataset": args.dataset,
        "n_requested": len(selected),
        "n_calls_made": n_calls,
        "n_api_attempts": n_api_attempts,
        "n_cache_hits": n_cache_hits,
        "n_request_errors": n_request_errors,
        "n_parse_errors": n_parse_errors,
        "n_valid": len(human_labels),
        "n_dropped": dropped,
        "parse_failure_rate": dropped / len(records) if records else 0.0,
        "label_provenance": (f"proxy labels {ANNOTATOR} ({PROXY_MODEL}); NOT human labels"),
        "quota_after": quota,
        "selected_by_class": dict(Counter(label_by_id[str(i["id"])] for i in selected)),
        "selected_by_type": dict(
            Counter(str(i["metadata"].get("question_type", "unknown")) for i in selected)
        ),
        "judge_label_counts": dict(Counter(judge_labels)),
        "agreement": (
            {
                "cohens_kappa": agreement.cohens_kappa,
                "kappa_ci": list(agreement.kappa_ci) if agreement.kappa_ci else None,
                "weighted_kappa": agreement.quadratic_weighted_kappa,
                "spearman": agreement.spearman_rho,
                "accuracy": sum(h == j for h, j in zip(human_labels, judge_labels, strict=True))
                / len(human_labels),
                "confusion_matrix": agreement.confusion_matrix,
                "labels": agreement.labels,
                "fail_prevalence": agreement.fail_prevalence,
                "fail_precision": agreement.fail_precision,
                "fail_recall": agreement.fail_recall,
                "judge_fail_rate": agreement.judge_fail_rate,
            }
            if agreement is not None
            else None
        ),
        "records": records,
    }
    out_json = Path(args.json_out)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# Exploratory Non-Gemini Judge Check (Nemotron via OpenRouter)",
        "",
        "**Status: exploratory, 30 items, not the primary calibration.** The primary "
        "300-item calibration uses Gemini judges. This check adds one non-Gemini model family "
        "(`nvidia/nemotron-3.5-lightning:free`, free OpenRouter endpoint) to test whether "
        "agreement patterns replicate outside Gemini on a small stratified sample.",
        "",
        f"- Model: `{args.model}` via `{payload['endpoint']}` (direct HTTP)",
        f"- Items: {len(selected)} stratified ({payload['selected_by_class']})",
        f"- Type mix: {payload['selected_by_type']}",
        f"- Reference labels: **{payload['label_provenance']}**",
        f"- Valid judgments: {len(human_labels)} / {len(selected)}; dropped: {dropped} "
        f"({payload['parse_failure_rate']:.1%}: {n_request_errors} request error(s), "
        f"{n_parse_errors} parse error(s))",
        f"- Cache hits: {n_cache_hits}; fresh API calls attempted: {n_api_attempts} "
        f"(succeeded: {n_calls})",
        *([f"- OpenRouter quota after: {quota}"] if quota is not None else []),
        "",
    ]
    if agreement is not None:
        acc = payload["agreement"]["accuracy"]  # type: ignore[index]
        kappa = agreement.cohens_kappa
        ci = agreement.kappa_ci
        ci_txt = f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else ""
        fp = agreement.fail_precision
        fr = agreement.fail_recall
        lines += [
            "## Agreement with proxy labels (NOT human labels)",
            "",
            "| Metric | Value |",
            "| :--- | :--- |",
            f"| Valid items | {len(human_labels)} |",
            f"| Accuracy | {acc:.3f} |",
            f"| Cohen's kappa (95% CI) | {kappa:.3f}{ci_txt} |",
            f"| Proxy fail prevalence | {agreement.fail_prevalence:.3f} |"
            if agreement.fail_prevalence is not None
            else "| Proxy fail prevalence | n/a |",
            f"| Fail precision / recall | {fp:.3f} / {fr:.3f} |"
            if fp is not None and fr is not None
            else "| Fail precision / recall | n/a |",
            f"| Judge fail rate | {agreement.judge_fail_rate:.3f} |"
            if agreement.judge_fail_rate is not None
            else "| Judge fail rate | n/a |",
            f"| Confusion matrix | `{agreement.confusion_matrix}` (labels `{agreement.labels}`) |",
            "",
        ]
    else:
        lines += ["No valid non-Gemini judgments were returned; see JSON for errors.", ""]
    lines += [
        "## Caveats",
        "",
        "- This is a **cross-family sanity check on 30 items**, not a substitute for the "
        "300-item calibration; CIs are wide and the sample is deliberately balanced "
        f"({args.n_fail} proxy-fail, {args.n_pass} proxy-pass) rather than prevalence-weighted.",
        "- The reference labels are AI proxy labels from "
        f"`{PROXY_MODEL}` (`{ANNOTATOR}`), not human labels; agreement with them measures "
        "whether two AI annotators agree, not human-judge reliability.",
        "- The OpenRouter free endpoint is rate-limited; request/parse failures are counted "
        "as dropped items, not relabelled `fail`.",
        "- The prompt is the same rubric v1 template used by the Gemini judge; the free model "
        "is not fine-tuned for JSON output, so parse failures can occur.",
        "",
        f"Per-item replies and errors are in `{args.json_out}` and `{args.cache}`.",
        "",
    ]
    out_md = Path(args.out)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_md} and {out_json}", flush=True)


if __name__ == "__main__":
    main()
