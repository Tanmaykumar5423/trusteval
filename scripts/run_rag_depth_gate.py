"""Run the regression gate on the held-out RAG configs (llm_top2 vs llm_top4).

Uses the per-case scores already produced by `scripts/run_case_studies.py --only rag`
(`docs/reports/rag_case_study.json`), so this makes **no** LLM calls. Candidate is
`llm_top4`, baseline is `llm_top2`; positive delta means top4 is better.

Outputs:
- `docs/reports/rag_depth_gate.md`
- `docs/reports/rag_depth_gate.json`
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from trusteval import evaluate_gate_maps, format_gate_markdown
from trusteval.gate import GateStatus

EVALUATORS = ["exact_match", "token_f1", "ndcg_at_k"]


def _score_map(config: dict) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for row in config["cases"]:
        out[str(row["case_id"])] = {
            ev: float(row[ev]) for ev in EVALUATORS if row.get(ev) is not None
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rag-json", default="docs/reports/rag_case_study.json")
    parser.add_argument("--baseline", default="llm_top2")
    parser.add_argument("--candidate", default="llm_top4")
    parser.add_argument("--max-mde", type=float, default=0.10)
    parser.add_argument("--n-resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="docs/reports/rag_depth_gate.md")
    parser.add_argument("--json-out", default="docs/reports/rag_depth_gate.json")
    args = parser.parse_args()

    payload = json.loads(Path(args.rag_json).read_text(encoding="utf-8"))
    by_name = {str(c["name"]): c for c in payload["configs"]}
    if args.baseline not in by_name or args.candidate not in by_name:
        raise SystemExit(
            f"Need configs {args.baseline} and {args.candidate} in {args.rag_json}; "
            f"found {sorted(by_name)}"
        )
    base_cfg = by_name[args.baseline]
    cand_cfg = by_name[args.candidate]
    base_map = _score_map(base_cfg)
    cand_map = _score_map(cand_cfg)

    decisions = evaluate_gate_maps(
        base_map,
        cand_map,
        evaluators=EVALUATORS,
        max_mde=args.max_mde,
        correction="holm",
        n_resamples=args.n_resamples,
        seed=args.seed,
    )

    def overall(decisions: list) -> str:
        if any(d.status is GateStatus.FAIL for d in decisions):
            return "FAIL"
        if any(d.status is GateStatus.INCONCLUSIVE for d in decisions):
            return "INCONCLUSIVE"
        return "PASS"

    def _decision(d) -> dict:
        c = d.comparison
        return {
            "evaluator": d.evaluator,
            "status": str(d.status),
            "reason": d.reason,
            "baseline_mean": c.mean_baseline,
            "candidate_mean": c.mean_candidate,
            "delta": c.delta,
            "ci_low": c.ci_low,
            "ci_high": c.ci_high,
            "p_value": c.p_value,
            "p_value_adjusted": d.p_value_adjusted,
            "mde_80": c.mde_80,
            "n_resamples": c.n_resamples,
            "p_value_floor": c.p_value_floor,
        }

    summary = [_decision(d) for d in decisions]
    result = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": args.rag_json,
        "baseline": args.baseline,
        "candidate": args.candidate,
        "n_cases": len(base_map),
        "max_mde": args.max_mde,
        "n_resamples": args.n_resamples,
        "seed": args.seed,
        "overall_status": overall(decisions),
        "decisions": summary,
        "markdown": format_gate_markdown(decisions),
    }
    out_json = Path(args.json_out)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# RAG Retrieval-Depth Gate: `llm_top2` vs `llm_top4`",
        "",
        f"- Source per-case scores: `{args.rag_json}` (no new LLM calls)",
        f"- Baseline: `{args.baseline}`; candidate: `{args.candidate}` "
        "(positive delta = more retrieved context is better)",
        f"- Held-out cases: {len(base_map)}; gate `max_mde={args.max_mde}`, "
        f"Holm correction, {args.n_resamples} permutation resamples",
        "",
        format_gate_markdown(decisions).rstrip(),
        "",
        "## Reading",
        "",
        "- The `token_f1` difference between top-2 and top-4 retrieval is small and the gate "
        "is intentionally strict (`max_mde=0.10`). A non-significant or underpowered result "
        "is expected: this is a real gate invocation on a real paired comparison, not a "
        "claim that deeper retrieval helps.",
        "- Do **not** compare the extractive baseline's low TokenF1 to the LLM generators as "
        "evidence that generation helps: TokenF1 penalizes long extracted spans, so the "
        "extractive-vs-LLM gap mixes format with quality. Compare like with like "
        "(`llm_top2` vs `llm_top4`) and read nDCG/recall separately for retrieval.",
        "",
    ]
    out_md = Path(args.out)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"RAG depth gate overall={result['overall_status']}")
    for d in summary:
        print(
            f"  {d['evaluator']}: delta={d['delta']:.4f} "
            f"CI=[{d['ci_low']:.4f},{d['ci_high']:.4f}] p={d['p_value']:.5f} "
            f"holm_p={d['p_value_adjusted']:.5f} MDE={d['mde_80']:.4f} -> {d['status']}"
        )
    print(f"Wrote {out_md} and {out_json}")


if __name__ == "__main__":
    main()
