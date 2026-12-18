"""Import completed human labels and compare judge-vs-human with judge-vs-proxy agreement.

We do not fabricate human labels. If `datasets/human_labels_100_completed.jsonl` is
missing or incomplete, this script writes an honest **pending** report and exits 0 so
documentation generation can proceed. Once a human annotator fills all 100 rows, the
script validates them, saves them to SQLite as `annotator=human`, and reports:

- Human vs each judge: Cohen's kappa (95% bootstrap CI), QWK, Spearman, fail P/R,
  valid/dropped counts.
- Proxy vs each judge (from `docs/reports/judge_comparison.json`) side by side.
- Human vs proxy label agreement (inter-annotator check on the same 100 items).

Outputs: `docs/reports/human_vs_judge_100.md` and `.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

from trusteval import SQLiteStore, compute_agreement
from trusteval.models import HumanLabel

ANNOTATOR_PROXY = "llm-proxy-v1"


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _norm_label(value: object) -> str | None:
    text = str(value or "").strip().lower()
    return text if text in ("pass", "fail") else None


def _hash_output(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", default="datasets/human_labeling_sample_100.jsonl")
    parser.add_argument("--key", default="datasets/human_labeling_sample_100_key.jsonl")
    parser.add_argument("--labels", default="datasets/human_labels_100_completed.jsonl")
    parser.add_argument("--judge-json", default="docs/reports/judge_comparison.json")
    parser.add_argument("--db", default="data/human_labels.db")
    parser.add_argument("--out", default="docs/reports/human_vs_judge_100.md")
    parser.add_argument("--json-out", default="docs/reports/human_vs_judge_100.json")
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    args = parser.parse_args()

    key_rows = _read_jsonl(Path(args.key))
    key_by_item = {str(r["item_id"]): r for r in key_rows}
    expected = len(key_rows)

    completed_rows: list[dict] = []
    labels_path = Path(args.labels)
    if labels_path.exists():
        for row in _read_jsonl(labels_path):
            item_id = str(row.get("item_id") or "")
            if item_id not in key_by_item:
                continue
            label = _norm_label(row.get("human_label"))
            try:
                score = float(row.get("human_score"))
            except (TypeError, ValueError):
                score = None
            if label is None or score is None or not (1.0 <= score <= 5.0):
                continue
            completed_rows.append({**row, "human_label": label, "human_score": score})

    valid_by_item = {str(r["item_id"]): r for r in completed_rows}
    n_valid = len(valid_by_item)
    status = "complete" if n_valid == expected else "pending"
    missing = sorted(set(key_by_item) - set(valid_by_item))

    judge_payload: dict = {}
    judge_path = Path(args.judge_json)
    if judge_path.exists():
        try:
            judge_payload = json.loads(judge_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            judge_payload = {}

    result: dict[str, object] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": status,
        "n_expected": expected,
        "n_valid_human_labels": n_valid,
        "n_missing_or_invalid": len(missing),
        "sample_file": args.sample,
        "labels_file": str(args.labels),
        "note": (
            "Human labels are supplied by a human annotator; they are never synthesized. "
            "When status is pending, judge-vs-human agreement is not reported as a number."
        ),
    }

    if status != "complete":
        result["missing_item_ids"] = missing
        result["human_label_class_counts"] = dict(
            Counter(str(r["human_label"]) for r in valid_by_item.values())
        )
        lines = [
            "# Judge vs Human Agreement (100-item stratified sample)",
            "",
            f"**Status: PENDING — {n_valid}/{expected} valid human labels supplied.**",
            "",
            "No human labels have been fabricated or synthesized. Judge-vs-human agreement "
            "will be computed once a human annotator completes "
            f"`{args.labels}` using the blind sheet `{args.sample}`.",
            "",
            f"- Expected items: {expected} (60 proxy-fail + 40 proxy-pass, stratified by "
            "`question_type`)",
            f"- Valid completed items found: {n_valid}",
            f"- Missing or invalid items: {len(missing)}",
            "",
            "## What will be reported once labels exist",
            "",
            "For each judge, alongside the existing judge-vs-proxy result:",
            "- Cohen's kappa with 95% bootstrap CI (judge vs human)",
            "- Quadratic weighted kappa and Spearman rho on the 1-5 scores",
            "- Fail-class prevalence, precision, and recall",
            "- Valid items, dropped judge calls, and parse-failure rate",
            "",
            "Run `python scripts/import_human_labels.py` after completing the sheet; labels "
            "are stored locally in SQLite (not committed) and the report is regenerated.",
            "",
        ]
        out_md = Path(args.out)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text("\n".join(lines), encoding="utf-8")
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"Human labels PENDING ({n_valid}/{expected}); wrote {args.out}")
        return

    # Complete: save to SQLite and compute agreement.
    sample_by_item = {str(r["item_id"]): r for r in _read_jsonl(Path(args.sample))}
    store = SQLiteStore(args.db)
    try:
        for item_id, row in sorted(valid_by_item.items()):
            sample_row = sample_by_item.get(item_id)
            output = str(sample_row.get("candidate_output", "")) if sample_row else ""
            annotator = str(row.get("labeler") or "human")
            store.save_human_label(
                HumanLabel(
                    id=f"{item_id}:{_hash_output(output)[:12]}:{annotator}",
                    case_id=item_id,
                    output_hash=_hash_output(output),
                    annotator=annotator,
                    label=str(row["human_label"]),
                    score=float(row["human_score"]),
                    notes=str(row.get("human_notes") or "") or None,
                )
            )
    finally:
        store.close()

    ordered_items = sorted(valid_by_item)
    human_labels = [str(valid_by_item[i]["human_label"]) for i in ordered_items]
    human_scores = [float(valid_by_item[i]["human_score"]) for i in ordered_items]
    proxy_labels = [str(key_by_item[i]["proxy_label"]) for i in ordered_items]
    proxy_scores = [float(key_by_item[i]["proxy_score"]) for i in ordered_items]

    proxy_vs_human = compute_agreement(
        proxy_labels,
        human_labels,
        human_scores=proxy_scores,
        judge_scores=human_scores,
        labels=["pass", "fail"],
        ordinal=True,
        n_bootstrap=args.n_bootstrap,
    )

    def _agreement_dict(agr) -> dict[str, object]:
        return {
            "n_items": agr.n_items,
            "n_dropped": agr.n_dropped,
            "parse_failure_rate": agr.parse_failure_rate,
            "cohens_kappa": agr.cohens_kappa,
            "kappa_ci": list(agr.kappa_ci) if agr.kappa_ci else None,
            "quadratic_weighted_kappa": agr.quadratic_weighted_kappa,
            "qwk_ci": list(agr.qwk_ci) if agr.qwk_ci else None,
            "spearman": agr.spearman_rho,
            "spearman_ci": list(agr.spearman_ci) if agr.spearman_ci else None,
            "fail_prevalence": agr.fail_prevalence,
            "fail_precision": agr.fail_precision,
            "fail_recall": agr.fail_recall,
            "confusion_matrix": agr.confusion_matrix,
            "labels": agr.labels,
        }

    result["proxy_vs_human"] = _agreement_dict(proxy_vs_human)
    result["proxy_vs_human"]["accuracy"] = sum(
        p == h for p, h in zip(proxy_labels, human_labels, strict=True)
    ) / len(human_labels)
    result["judges"] = []
    rows_by_model = {
        str(r.get("model") or ""): r for r in judge_payload.get("rows", []) if isinstance(r, dict)
    }
    for extra in judge_payload.get("judges", []):
        model = str(extra.get("model") or "")
        predictions = extra.get("predictions") or {}
        j_labels: list[str] = []
        j_scores: list[float] = []
        h_labels: list[str] = []
        h_scores: list[float] = []
        for item_id in ordered_items:
            pred = predictions.get(item_id)
            if not isinstance(pred, dict):
                continue
            lbl = _norm_label(pred.get("label"))
            if lbl is None:
                continue
            j_labels.append(lbl)
            j_scores.append(float(pred.get("score", 3.0)))
            h_labels.append(str(valid_by_item[item_id]["human_label"]))
            h_scores.append(float(valid_by_item[item_id]["human_score"]))
        if j_labels:
            agr = compute_agreement(
                h_labels,
                j_labels,
                human_scores=h_scores,
                judge_scores=j_scores,
                labels=["pass", "fail"],
                ordinal=True,
                n_dropped=expected - len(j_labels),
                parse_failure_rate=(expected - len(j_labels)) / expected,
                n_bootstrap=args.n_bootstrap,
            )
            agreement_vs_human = _agreement_dict(agr)
            agreement_vs_human["accuracy"] = sum(
                h == j for h, j in zip(h_labels, j_labels, strict=True)
            ) / len(h_labels)
        else:
            agreement_vs_human = None
        row = rows_by_model.get(model, {})
        kappa_ci = extra.get("kappa_ci")
        qwk_ci = extra.get("qwk_ci")
        spearman_ci = extra.get("spearman_ci")
        result["judges"].append(
            {
                "model": model,
                "human_vs_judge": agreement_vs_human,
                "judge_vs_proxy": {
                    "cohens_kappa": row.get("cohens_kappa"),
                    "kappa_ci": kappa_ci,
                    "quadratic_weighted_kappa": row.get("weighted_kappa"),
                    "qwk_ci": qwk_ci,
                    "spearman": row.get("spearman"),
                    "spearman_ci": spearman_ci,
                    "fail_precision": row.get("fail_precision", extra.get("fail_precision")),
                    "fail_recall": row.get("fail_recall", extra.get("fail_recall")),
                    "valid_items": extra.get("valid_items", row.get("n_items")),
                    "dropped": extra.get("dropped", row.get("n_dropped")),
                    "failure_rate": extra.get("failure_rate", row.get("parse_failure_rate")),
                },
            }
        )

    def _fmt_ci(point, ci) -> str:
        if point is None:
            return "n/a"
        if not ci:
            return f"{point:.3f}"
        return f"{point:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"

    def _fmt_pr(metrics: dict) -> str:
        precision = metrics.get("fail_precision")
        recall = metrics.get("fail_recall")
        p_txt = f"{precision:.3f}" if isinstance(precision, (int, float)) else "n/a"
        r_txt = f"{recall:.3f}" if isinstance(recall, (int, float)) else "n/a"
        return f"{p_txt} / {r_txt}"

    lines = [
        "# Judge vs Human Agreement (100-item stratified sample)",
        "",
        f"**Status: COMPLETE — {n_valid}/{expected} human labels imported.**",
        "",
        f"- Sample: `{args.sample}` (blind); key: `{args.key}`; labels: `{args.labels}`",
        f"- Human label mix: {dict(Counter(human_labels))}",
        f"- Proxy-vs-human label agreement: κ = "
        f"{_fmt_ci(proxy_vs_human.cohens_kappa, proxy_vs_human.kappa_ci)}; "
        f"QWK = {_fmt_ci(proxy_vs_human.quadratic_weighted_kappa, proxy_vs_human.qwk_ci)}",
        "",
        "## Judge agreement: human labels vs proxy labels (same 100 items)",
        "",
        "| Judge | Human: κ (95% CI) | Human: QWK | Human: Spearman | Human: fail P / R | "
        "Proxy: κ (95% CI) | Proxy: QWK | Proxy: Spearman | Proxy: fail P / R |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    judges_rows = result["judges"]
    assert isinstance(judges_rows, list)
    for row in judges_rows:
        hv = row["human_vs_judge"] or {}
        jp = row["judge_vs_proxy"]
        lines.append(
            f"| `{row['model']}` | "
            f"{_fmt_ci(hv.get('cohens_kappa'), hv.get('kappa_ci'))} | "
            f"{_fmt_ci(hv.get('quadratic_weighted_kappa'), hv.get('qwk_ci'))} | "
            f"{_fmt_ci(hv.get('spearman'), hv.get('spearman_ci'))} | "
            f"{_fmt_pr(hv)} | "
            f"{_fmt_ci(jp.get('cohens_kappa'), jp.get('kappa_ci'))} | "
            f"{_fmt_ci(jp.get('quadratic_weighted_kappa'), jp.get('qwk_ci'))} | "
            f"{_fmt_ci(jp.get('spearman'), jp.get('spearman_ci'))} | "
            f"{_fmt_pr(jp)} |"
        )
    lines += [
        "",
        "## Caveats",
        "",
        "- Human labels come from the annotator(s) recorded in the completed sheet; this is a "
        "100-item stratified sample (60 proxy-fail, 40 proxy-pass), balanced rather than "
        "prevalence-weighted, so fail-class precision/recall and kappa reflect this mix.",
        "- Judge-vs-human and judge-vs-proxy are computed on the same 100 items; differences "
        "between them estimate annotator disagreement rather than judge accuracy on a "
        "human-verified gold set.",
        "- The proxy labels remain AI-generated (`llm-proxy-v1`, "
        "`gemini/gemini-3.1-flash-lite-preview`); they are not human ground truth.",
        "",
    ]
    out_md = Path(args.out)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json_out).write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Human labels complete ({n_valid}/{expected}); wrote {args.out}")


if __name__ == "__main__":
    main()
