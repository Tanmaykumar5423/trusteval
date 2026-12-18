"""Simulated A/A false-positive check for the paired regression gate.

An A/A test runs the same configuration twice and should almost never FAIL. A live
temperature>0 A/A campaign (50-100 reruns) costs many LLM calls; this script instead runs
a **null simulation** using observed per-case scores from the held-out RAG baseline
(`llm_top4`): each trial permutes the per-case scores across cases (preserving each
evaluator's marginal score distribution) and asks the gate whether the permuted
"candidate" differs from the baseline. Because the candidate is exchangeable with the
baseline, any FAIL is a false positive.

This complements, and does not replace, live A/A reruns. Outputs:
- `docs/reports/aa_simulation.md`
- `docs/reports/aa_simulation.json`
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

from trusteval import evaluate_gate_maps, wilson_interval
from trusteval.gate import GateStatus

EVALUATORS = ["exact_match", "token_f1"]


def _score_map(config: dict) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for row in config["cases"]:
        out[str(row["case_id"])] = {
            ev: float(row[ev]) for ev in EVALUATORS if row.get(ev) is not None
        }
    return out


def _overall(decisions: list) -> str:
    if any(d.status is GateStatus.FAIL for d in decisions):
        return "FAIL"
    if any(d.status is GateStatus.INCONCLUSIVE for d in decisions):
        return "INCONCLUSIVE"
    return "PASS"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rag-json", default="docs/reports/rag_case_study.json")
    parser.add_argument("--config", default="llm_top4")
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--max-mde", type=float, default=0.10)
    parser.add_argument("--n-resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--out", default="docs/reports/aa_simulation.md")
    parser.add_argument("--json-out", default="docs/reports/aa_simulation.json")
    args = parser.parse_args()

    payload = json.loads(Path(args.rag_json).read_text(encoding="utf-8"))
    by_name = {str(c["name"]): c for c in payload["configs"]}
    if args.config not in by_name:
        raise SystemExit(f"Config {args.config} not found in {args.rag_json}")
    base_map = _score_map(by_name[args.config])
    case_ids = sorted(base_map)
    rng = random.Random(args.seed)

    status_counts: Counter[str] = Counter()
    evaluator_fail_counts: Counter[str] = Counter()
    first_failures: list[dict] = []
    t0 = time.time()
    for trial in range(args.trials):
        cand_map: dict[str, dict[str, float]] = {}
        for ev in EVALUATORS:
            values = [base_map[cid][ev] for cid in case_ids]
            shuffled = list(values)
            rng.shuffle(shuffled)
            for cid, value in zip(case_ids, shuffled, strict=True):
                cand_map.setdefault(cid, {})[ev] = value
        decisions = evaluate_gate_maps(
            base_map,
            cand_map,
            evaluators=EVALUATORS,
            max_mde=args.max_mde,
            correction="holm",
            n_resamples=args.n_resamples,
            seed=args.seed + trial,
        )
        status = _overall(decisions)
        status_counts[status] += 1
        for d in decisions:
            if d.status is GateStatus.FAIL:
                evaluator_fail_counts[d.evaluator] += 1
        if status == "FAIL" and len(first_failures) < 5:
            first_failures.append(
                {
                    "trial": trial,
                    "decisions": [
                        {
                            "evaluator": d.evaluator,
                            "status": str(d.status),
                            "delta": d.comparison.delta,
                            "p_value": d.comparison.p_value,
                            "p_value_adjusted": d.p_value_adjusted,
                            "ci_low": d.comparison.ci_low,
                            "ci_high": d.comparison.ci_high,
                        }
                        for d in decisions
                    ],
                }
            )
    elapsed = time.time() - t0

    n_fail = status_counts.get("FAIL", 0)
    fp_ci = wilson_interval(n_fail, args.trials) if args.trials else None
    result = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": args.rag_json,
        "config": args.config,
        "n_cases": len(case_ids),
        "trials": args.trials,
        "max_mde": args.max_mde,
        "n_resamples": args.n_resamples,
        "seed": args.seed,
        "elapsed_s": round(elapsed, 2),
        "evaluators": EVALUATORS,
        "status_counts": dict(status_counts),
        "false_positive_rate": n_fail / args.trials if args.trials else 0.0,
        "false_positive_ci": list(fp_ci) if fp_ci else None,
        "evaluator_fail_counts": dict(evaluator_fail_counts),
        "first_failures": first_failures,
        "method": (
            "Each trial independently permutes observed per-case baseline scores across cases "
            "within each evaluator, then runs the paired permutation gate (Holm correction, "
            "max_mde). Permutation makes candidate exchangeable with baseline under the null."
        ),
        "limitations": (
            "This is a null simulation, not a live temperature>0 A/A campaign. It reuses "
            "observed score variation and does not capture new stochastic generations."
        ),
    }
    out_json = Path(args.json_out)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    ci_txt = f"[{fp_ci[0]:.3f}, {fp_ci[1]:.3f}]" if fp_ci else "n/a"
    lines = [
        "# A/A Null Simulation for the Regression Gate",
        "",
        f"- Source per-case scores: `{args.rag_json}` (`{args.config}`, {len(case_ids)} cases)",
        f"- Trials: {args.trials}; evaluators: {', '.join(EVALUATORS)}; "
        f"gate `max_mde={args.max_mde}`",
        f"- Permutation resamples per gate test: {args.n_resamples}; Holm correction; "
        f"elapsed {elapsed:.1f}s",
        "- Method: each trial permutes observed baseline scores across cases within each "
        "evaluator, making candidate exchangeable with baseline under the null; any FAIL is "
        "a false positive.",
        "",
        "## Results",
        "",
        "| Over | Count | Rate |",
        "| :--- | ---: | ---: |",
        f"| FAIL (false positive) | {n_fail} | {n_fail / args.trials:.1%} |"
        if args.trials
        else "| FAIL (false positive) | 0 | 0.0% |",
        f"| PASS | {status_counts.get('PASS', 0)} | "
        f"{status_counts.get('PASS', 0) / args.trials:.1%} |"
        if args.trials
        else "| PASS | 0 | 0.0% |",
        f"| INCONCLUSIVE | {status_counts.get('INCONCLUSIVE', 0)} | "
        f"{status_counts.get('INCONCLUSIVE', 0) / args.trials:.1%} |"
        if args.trials
        else "| INCONCLUSIVE | 0 | 0.0% |",
        "",
        f"- False-positive rate: **{n_fail / args.trials:.1%}** (Wilson 95% CI {ci_txt}) "
        if args.trials
        else "- False-positive rate: n/a",
        f"- Per-evaluator FAIL counts: `{dict(evaluator_fail_counts)}`",
        f"- Target: false-positive rate <= 5% (G4). "
        f"{'Within target.' if n_fail / args.trials <= 0.05 else 'Above target; investigate.'}"
        if args.trials
        else "- Target: false-positive rate <= 5% (G4).",
        "",
        "## Limitations",
        "",
        "- This is a **null simulation**, not 50-100 live temperature>0 A/A reruns. It uses "
        "the observed per-case score distribution from a single cached baseline run and "
        "permutes scores across cases, so it does not capture fresh stochastic generation.",
        "- A live A/A campaign remains the stronger check; the simulation is cheap, "
        "reproducible, and tests the gate's false-positive calibration on realistic scores.",
        "",
    ]
    out_md = Path(args.out)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(
        f"A/A simulation: {dict(status_counts)}; false-positive rate={n_fail / args.trials:.1%} "
        f"(CI {ci_txt}); wrote {out_md} and {out_json}"
    )


if __name__ == "__main__":
    main()
