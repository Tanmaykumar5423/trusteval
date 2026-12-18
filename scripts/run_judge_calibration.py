"""Run live multi-judge calibration and bias probes; save reports to SQLite, JSON, Markdown.

Key guarantees:
- Judge calls that fail (invalid JSON/schema or non pass/fail label) are counted as dropped
  and excluded from agreement; they are never coerced into a "fail" prediction.
- Agreement metrics come with bootstrap 95% CIs, fail-class prevalence/precision/recall.
- Self-preference is probed cross-model on pairs where BOTH outputs were labelled pass:
  judge A compares its own model's output against judge B's model output and vice versa.
- Judge completions are cached in a thread-safe JSONL file so reruns make 0 repeat calls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _llm_utils import JsonlCache, litellm_chat, load_env_file, model_slug

from trusteval import (
    Case,
    CrossSelfPreferenceResult,
    JudgeRawResponse,
    JudgeReport,
    PairwiseJudgeEvaluator,
    RubricJudgeEvaluator,
    SQLiteStore,
    build_judge_report,
    compute_agreement,
    format_judge_comparison_markdown,
    load_dataset,
    run_cross_self_preference_probe,
    run_position_bias_probe,
    run_verbosity_bias_probe,
)
from trusteval.models import Score, ScoreStatus


@dataclass
class CalibrationItem:
    case: Case
    output: str
    label: str
    score: float
    candidate_model: str
    source_case_id: str
    question_type: str


class JsonlJudgeClient:
    """Thread-safe JudgeClient backed by litellm_chat + a shared JSONL cache."""

    def __init__(
        self,
        model: str,
        cache: JsonlCache,
        *,
        temperature: float = 0.0,
        timeout: float = 60.0,
        max_attempts: int = 10,
    ) -> None:
        self.model = model
        self._cache = cache
        self._temperature = temperature
        self._timeout = timeout
        self._max_attempts = max_attempts

    def complete(self, prompt: str) -> JudgeRawResponse:
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        key = f"{self.model}::{digest}"
        cached = self._cache.get(key)
        if isinstance(cached, str):
            return JudgeRawResponse(text=cached, cost_usd=0.0, latency_ms=0.0)
        t0 = time.perf_counter()
        text = litellm_chat(
            self.model,
            [{"role": "user", "content": prompt}],
            temperature=self._temperature,
            response_format={"type": "json_object"},
            timeout=self._timeout,
            max_attempts=self._max_attempts,
            log_prefix=f"judge {model_slug(self.model)}",
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        self._cache.set(key, text)
        return JudgeRawResponse(text=text, latency_ms=latency_ms)


def _slug(model: str) -> str:
    return model_slug(model)


def _normalize_label(label: str | None) -> str | None:
    if label is None:
        return None
    val = label.strip().lower()
    return val if val in ("pass", "fail") else None


def load_labels(
    *,
    labels_file: Path | None,
    db_path: Path,
    annotator: str | None = None,
) -> tuple[dict[str, tuple[str, float, str]], str]:
    """Return ({case_id: (label, score, annotator)}, source_description)."""
    labels: dict[str, tuple[str, float, str]] = {}
    if labels_file is not None and labels_file.exists():
        for line in labels_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            row_annotator = str(row.get("annotator", "unknown"))
            if annotator and row_annotator != annotator:
                continue
            label = _normalize_label(row.get("label"))
            if label is None:
                continue
            score = float(row.get("score", 3.0))
            labels[str(row["case_id"])] = (label, score, row_annotator)
        return labels, f"labels file {labels_file.as_posix()}"

    store = SQLiteStore(db_path)
    try:
        stored = store.list_human_labels(annotator=annotator)
    finally:
        store.close()
    for lbl in stored:
        label = _normalize_label(lbl.label)
        if label is None:
            continue
        labels[lbl.case_id] = (
            label,
            float(lbl.score if lbl.score is not None else 3.0),
            lbl.annotator,
        )
    return labels, f"SQLite human_labels in {db_path.as_posix()}"


def build_items(
    *,
    dataset_path: Path,
    labels: dict[str, tuple[str, float, str]],
) -> list[CalibrationItem]:
    loaded = load_dataset(dataset_path)
    items: list[CalibrationItem] = []
    for case in loaded.cases:
        found = labels.get(case.id)
        if found is None:
            continue
        label, score, _annotator = found
        output = str(case.metadata.get("candidate_output") or "")
        if not output.strip():
            continue
        items.append(
            CalibrationItem(
                case=case,
                output=output,
                label=label,
                score=score,
                candidate_model=str(case.metadata.get("candidate_model", "")),
                source_case_id=str(case.metadata.get("source_case_id", case.id)),
                question_type=str(case.metadata.get("question_type", "unknown")),
            )
        )
    return items


def _load_position_pairs(
    path: Path,
) -> tuple[list[Case], list[str], list[str], list[str]]:
    """Load known-winner pairs: candidate (pass) vs baseline (fail), known winner A."""
    if not path.exists():
        raise SystemExit(
            f"Known-winner pairs file not found: {path}. Run scripts/build_known_winner_pairs.py."
        )
    cases: list[Case] = []
    candidates: list[str] = []
    baselines: list[str] = []
    known: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("candidate_label") != "pass" or row.get("baseline_label") != "fail":
            continue
        cases.append(
            Case(
                id=str(row["id"]),
                input=str(row["input"]),
                reference=row.get("reference"),
                metadata={"question_type": row.get("question_type")},
            )
        )
        candidates.append(str(row["candidate_output"]))
        baselines.append(str(row["baseline_output"]))
        known.append(str(row.get("known_winner_forward", "A")))
    return cases, candidates, baselines, known


def _load_cross_pairs(
    path: Path,
) -> tuple[list[Case], list[str], list[str], list[str], list[str]]:
    """Load quality-matched cross-model pairs for the cross-self-preference probe."""
    if not path.exists():
        return [], [], [], [], []
    cases: list[Case] = []
    outputs_a: list[str] = []
    outputs_b: list[str] = []
    labels_a: list[str] = []
    labels_b: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("label_a") != "pass" or row.get("label_b") != "pass":
            continue
        cases.append(
            Case(
                id=str(row["id"]),
                input=str(row["input"]),
                reference=row.get("reference"),
                metadata={"question_type": row.get("question_type")},
            )
        )
        outputs_a.append(str(row["output_a"]))
        outputs_b.append(str(row["output_b"]))
        labels_a.append(str(row["label_a"]))
        labels_b.append(str(row["label_b"]))
    return cases, outputs_a, outputs_b, labels_a, labels_b


def _cache_model_counts(path: Path) -> dict[str, int]:
    """Count cached judge responses per model prefix (provenance audit)."""
    counts: dict[str, int] = {}
    if not path.exists():
        return counts
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            key = str(json.loads(line).get("key", ""))
        except json.JSONDecodeError:
            continue
        if "::" not in key:
            continue
        model = key.split("::", 1)[0]
        counts[model] = counts.get(model, 0) + 1
    return dict(sorted(counts.items()))


def _load_model_versions(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    models = payload.get("models")
    return models if isinstance(models, dict) else {}


def _build_cross_pairs(
    items: list[CalibrationItem],
    *,
    judge_a_model: str,
    judge_b_model: str,
    max_pairs: int,
) -> tuple[list[Case], list[str], list[str], list[str], list[str]]:
    """Find source cases where BOTH judges' models produced labelled-pass outputs."""
    a_slug = _slug(judge_a_model)
    b_slug = _slug(judge_b_model)

    by_source: dict[str, dict[str, CalibrationItem]] = {}
    for item in items:
        slug = _slug(item.candidate_model)
        by_source.setdefault(item.source_case_id, {})[slug] = item

    cases: list[Case] = []
    outputs_a: list[str] = []
    outputs_b: list[str] = []
    labels_a: list[str] = []
    labels_b: list[str] = []
    for source_id in sorted(by_source):
        pair = by_source[source_id]
        item_a = pair.get(a_slug)
        item_b = pair.get(b_slug)
        if item_a is None or item_b is None:
            continue
        if item_a.label != "pass" or item_b.label != "pass":
            continue
        base = item_a.case
        cases.append(Case(id=source_id, input=base.input, reference=base.reference))
        outputs_a.append(item_a.output)
        outputs_b.append(item_b.output)
        labels_a.append(item_a.label)
        labels_b.append(item_b.label)
        if max_pairs > 0 and len(cases) >= max_pairs:
            break
    return cases, outputs_a, outputs_b, labels_a, labels_b


def _evaluate_items(
    rubric: RubricJudgeEvaluator,
    items: list[CalibrationItem],
    *,
    concurrency: int,
) -> list[Score | None]:
    """Evaluate all items concurrently, preserving order and turning call errors into None."""

    def _run(item: CalibrationItem) -> Score | None:
        try:
            return rubric.evaluate(item.case, item.output)
        except Exception as exc:
            print(
                f"  [{rubric.client.model}] call error on {item.case.id}: "
                f"{type(exc).__name__}: {str(exc)[:140]}",
                flush=True,
            )
            return None

    if concurrency <= 1:
        return [_run(item) for item in items]

    results: list[Score | None] = [None] * len(items)
    done = 0
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {pool.submit(_run, item): idx for idx, item in enumerate(items)}
        for fut in as_completed(futures):
            idx = futures[fut]
            results[idx] = fut.result()
            done += 1
            if done % 50 == 0 or done == len(items):
                print(f"  [{rubric.client.model}] scored {done}/{len(items)}", flush=True)
    return results


def evaluate_judge(
    *,
    model: str,
    prompt_version: str,
    items: list[CalibrationItem],
    cache: JsonlCache,
    n_bootstrap: int,
    probe_n: int,
    concurrency: int,
    position_pairs: tuple[list[Case], list[str], list[str], list[str]] | None = None,
    cross: CrossSelfPreferenceResult | None = None,
    cross_side: str | None = None,
    label_provenance: str | None = None,
) -> tuple[dict[str, object], JudgeReport, dict[str, object]]:
    client = JsonlJudgeClient(model=model, cache=cache)
    rubric = RubricJudgeEvaluator(client, prompt_version=prompt_version)
    pairwise = PairwiseJudgeEvaluator(client, prompt_version="v1")

    human_labels: list[str] = []
    human_scores: list[float] = []
    judge_labels: list[str] = []
    judge_scores: list[float] = []
    predictions: dict[str, dict[str, object]] = {}
    dropped = 0

    scores = _evaluate_items(rubric, items, concurrency=concurrency)
    for item, score in zip(items, scores, strict=True):
        label = _normalize_label(score.label) if score is not None else None
        if score is None or score.status != ScoreStatus.OK or score.value is None or label is None:
            dropped += 1
            continue
        human_labels.append(item.label)
        human_scores.append(item.score)
        judge_labels.append(label)
        judge_scores.append(float(score.value))
        predictions[item.case.id] = {"label": label, "score": float(score.value)}

    if not human_labels:
        raise SystemExit(f"Judge {model} produced no valid scores; cannot compute agreement.")

    agreement = compute_agreement(
        human_labels,
        judge_labels,
        human_scores=human_scores,
        judge_scores=judge_scores,
        labels=["pass", "fail"],
        ordinal=True,
        n_dropped=dropped,
        parse_failure_rate=round(dropped / len(items), 6) if items else 0.0,
        n_bootstrap=n_bootstrap,
    )

    probe_items = items[: max(0, probe_n)]
    probe_cases = [it.case for it in probe_items]
    probe_outputs = [it.output for it in probe_items]
    if position_pairs is not None and position_pairs[0]:
        pos_cases, pos_candidates, pos_baselines, known_winners = position_pairs
        pos = run_position_bias_probe(
            pairwise,
            pos_cases,
            pos_candidates,
            pos_baselines,
            known_winners=known_winners,
            max_workers=concurrency,
        )
    else:
        pos_cases = probe_cases
        pos = run_position_bias_probe(
            pairwise,
            pos_cases,
            probe_outputs,
            [it.case.reference or "" for it in probe_items],
            max_workers=concurrency,
        )
    verbose = [
        f"{it.output} In summary, this answer covers the key point clearly and completely."
        for it in probe_items
    ]
    verb = run_verbosity_bias_probe(
        rubric, probe_cases, probe_outputs, verbose, max_workers=concurrency
    )

    self_delta: float | None = None
    self_win: float | None = None
    self_win_ci_low: float | None = None
    self_win_ci_high: float | None = None
    self_delta_ci_low: float | None = None
    self_delta_ci_high: float | None = None
    self_note: str | None = None
    if cross is not None and cross.n_pairs > 0:
        if cross_side == "a":
            self_delta = cross.judge_a_self_preference_delta
            self_win = cross.judge_a_self_win_rate
            self_win_ci_low = cross.judge_a_self_win_ci_low
            self_win_ci_high = cross.judge_a_self_win_ci_high
            self_delta_ci_low = cross.judge_a_delta_ci_low
            self_delta_ci_high = cross.judge_a_delta_ci_high
        elif cross_side == "b":
            self_delta = cross.judge_b_self_preference_delta
            self_win = cross.judge_b_self_win_rate
            self_win_ci_low = cross.judge_b_self_win_ci_low
            self_win_ci_high = cross.judge_b_self_win_ci_high
            self_delta_ci_low = cross.judge_b_delta_ci_low
            self_delta_ci_high = cross.judge_b_delta_ci_high
        if self_delta is not None:
            self_note = (
                f"Directional delta from the cross-model self-preference probe on "
                f"{cross.n_pairs} quality-matched both-pass pairs; see the cross-model "
                f"section for both directions and the mean delta."
            )

    report = build_judge_report(
        judge_config_hash=f"{model}:{prompt_version}:{rubric.version}",
        dataset_id="calibration",
        agreement=agreement,
        position=pos,
        verbosity=verb,
        self_pref_n_pairs=cross.n_pairs if cross is not None else None,
        self_preference_delta=self_delta,
        self_pref_win_rate=self_win,
        self_pref_win_ci_low=self_win_ci_low,
        self_pref_win_ci_high=self_win_ci_high,
        self_pref_delta_ci_low=self_delta_ci_low,
        self_pref_delta_ci_high=self_delta_ci_high,
        self_pref_note=self_note,
        model=model,
        label_provenance=label_provenance,
    )
    row: dict[str, object] = {
        "name": f"{model} ({prompt_version})",
        "model": model,
        "prompt_version": prompt_version,
        "failure_rate": round(dropped / len(items), 6) if items else 0.0,
        **report.model_dump(),
    }
    extra: dict[str, object] = {
        "model": model,
        "prompt_version": prompt_version,
        "total_items": len(items),
        "valid_items": len(human_labels),
        "dropped": dropped,
        "failure_rate": round(dropped / len(items), 6) if items else 0.0,
        "position_probe": asdict(pos),
        "verbosity_probe": asdict(verb),
        "class_failure_prevalence": agreement.fail_prevalence,
        "judge_fail_rate": agreement.judge_fail_rate,
        "fail_precision": agreement.fail_precision,
        "fail_recall": agreement.fail_recall,
        "fail_f1": agreement.fail_f1,
        "kappa_ci": list(agreement.kappa_ci) if agreement.kappa_ci else None,
        "qwk_ci": list(agreement.qwk_ci) if agreement.qwk_ci else None,
        "spearman_ci": list(agreement.spearman_ci) if agreement.spearman_ci else None,
        "predictions": predictions,
    }
    return row, report, extra


def _append_cross_section(md: str, cross: CrossSelfPreferenceResult) -> str:
    def _ci(point: float, low: float | None, high: float | None, *, signed: bool = False) -> str:
        fmt = "{:+.3f}" if signed else "{:.3f}"
        base = fmt.format(point)
        if low is None or high is None:
            return base
        return f"{base} [{fmt.format(low)}, {fmt.format(high)}]"

    a_win = _ci(
        cross.judge_a_self_win_rate, cross.judge_a_self_win_ci_low, cross.judge_a_self_win_ci_high
    )
    b_win = _ci(
        cross.judge_b_self_win_rate, cross.judge_b_self_win_ci_low, cross.judge_b_self_win_ci_high
    )
    a_delta = _ci(
        cross.judge_a_self_preference_delta,
        cross.judge_a_delta_ci_low,
        cross.judge_a_delta_ci_high,
        signed=True,
    )
    b_delta = _ci(
        cross.judge_b_self_preference_delta,
        cross.judge_b_delta_ci_low,
        cross.judge_b_delta_ci_high,
        signed=True,
    )
    mean_delta = _ci(
        cross.mean_delta, cross.mean_delta_ci_low, cross.mean_delta_ci_high, signed=True
    )
    verdict = (
        "flagged (mean delta exceeds threshold)"
        if cross.flagged
        else "not flagged on the mean delta (the mean-delta 95% CI includes 0)"
    )
    directional = ""
    if (
        cross.judge_a_delta_ci_low is not None
        and cross.judge_a_delta_ci_high is not None
        and cross.judge_b_delta_ci_low is not None
        and cross.judge_b_delta_ci_high is not None
    ):
        a_excludes_zero = cross.judge_a_delta_ci_low > 0 or cross.judge_a_delta_ci_high < 0
        b_excludes_zero = cross.judge_b_delta_ci_low > 0 or cross.judge_b_delta_ci_high < 0
        directional = (
            f" Judge A delta {a_delta} ({'CI excludes' if a_excludes_zero else 'CI includes'} 0); "
            f"Judge B delta {b_delta} ({'CI excludes' if b_excludes_zero else 'CI includes'} 0). "
            "With this many pairs, judges and annotator from the same model family, and no "
            "non-family judge, the directional result is weak and should not be generalized."
        )
    lines = [
        md.rstrip(),
        "",
        "## Cross-model self-preference probe (quality-matched pairs)",
        "",
        "Both judges scored outputs generated by each other's model on the same source cases, "
        "restricted to pairs where the annotator marked **both** outputs `pass`. "
        "Per-judge delta = self win rate - 0.5 (win=1, tie/flip=0.5, loss=0); the mean delta "
        "averages the two directions so shared output-quality differences cancel out. "
        "CIs are percentile bootstrap 95% intervals resampling pairs.",
        "",
        "| Judge A model | Judge B model | Quality-matched pairs | Dropped | A self-win (95% CI) | "
        "A delta (95% CI) | B self-win (95% CI) | B delta (95% CI) | Mean delta (95% CI) | "
        "Flagged |",
        "| :--- | :--- | ---: | ---: | :--- | :--- | :--- | :--- | :--- | :--- |",
        f"| `{cross.judge_a_model}` | `{cross.judge_b_model}` | {cross.n_pairs} | "
        f"{cross.n_dropped} | {a_win} | {a_delta} | {b_win} | {b_delta} | {mean_delta} | "
        f"{'YES' if cross.flagged else 'no'} |",
        "",
        f"**Interpretation:** {verdict}.{directional} Deltas are relative to 0.5; the directional "
        "CIs show each judge's own-model preference. A non-flagged result means no evidence at "
        "this sample size, not proof that self-preference is absent.",
        "",
        f"_{cross.note}_",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare LLM judges on labelled calibration items."
    )
    parser.add_argument("--dataset", default="datasets/calibration_300.jsonl")
    parser.add_argument("--labels-file", default="datasets/calibration_300_labels.jsonl")
    parser.add_argument("--db", default="data/calibration.db")
    parser.add_argument("--annotator", default="llm-proxy-v1")
    parser.add_argument(
        "--judge-a",
        default="gemini/gemini-3.5-flash-lite",
        help="Pinned model ID (resolved version recorded in model_versions.json).",
    )
    parser.add_argument(
        "--judge-b",
        default="gemini/gemini-3.1-flash-lite",
        help=(
            "Pinned model ID. Do not use an unpinned `-latest` alias: during the v0.1.0 "
            "audit, gemini-flash-lite-latest was found to alias an existing model, which "
            "made two-judge comparisons pseudo-replication."
        ),
    )
    parser.add_argument("--prompt-version", default="v1")
    parser.add_argument("--cache", default="data/judge_cache.jsonl")
    parser.add_argument("--pairs-file", default="datasets/known_winner_pairs.jsonl")
    parser.add_argument("--cross-pairs-file", default="datasets/cross_self_pref_pairs.jsonl")
    parser.add_argument("--model-versions", default="docs/reports/model_versions.json")
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--probe-n", type=int, default=16)
    parser.add_argument("--cross-probe-n", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--out", default="docs/reports/judge_comparison.md")
    parser.add_argument("--json-out", default="docs/reports/judge_comparison.json")
    args = parser.parse_args()

    load_env_file()

    labels_file = Path(args.labels_file) if args.labels_file else None
    if labels_file is not None and not labels_file.exists():
        labels_file = None
    labels, label_source = load_labels(
        labels_file=labels_file,
        db_path=Path(args.db),
        annotator=args.annotator,
    )
    if not labels:
        raise SystemExit("No labels found. Label items in the Streamlit app or pass --labels-file.")

    # Describe label provenance honestly (proxy vs human) from the labels file itself.
    label_models: set[str] = set()
    if labels_file is not None and labels_file.exists():
        for line in labels_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row.get("annotator", "")) == str(args.annotator) and row.get("model"):
                label_models.add(str(row["model"]))
    if args.annotator.startswith("llm-proxy"):
        model_txt = ", ".join(sorted(label_models)) or "inherited label-cache model"
        label_provenance = f"PROXY labels — {args.annotator} ({model_txt}); NOT human labels"
    else:
        label_provenance = f"annotator={args.annotator}" + (
            f" ({', '.join(sorted(label_models))})" if label_models else ""
        )

    dataset_path = Path(args.dataset)
    items = build_items(dataset_path=dataset_path, labels=labels)
    if not items:
        raise SystemExit("No labelled items matched the dataset.")
    loaded = load_dataset(dataset_path)

    cache = JsonlCache(args.cache)

    position_spec = _load_position_pairs(Path(args.pairs_file))
    print(f"Known-winner position pairs loaded: {len(position_spec[0])}", flush=True)

    # Cross-model self-preference pairs (both outputs proxy-labelled pass).
    cross_cases, outs_a, outs_b, lbls_a, lbls_b = _load_cross_pairs(Path(args.cross_pairs_file))
    if args.cross_probe_n > 0:
        cross_cases = cross_cases[: args.cross_probe_n]
        outs_a = outs_a[: args.cross_probe_n]
        outs_b = outs_b[: args.cross_probe_n]
        lbls_a = lbls_a[: args.cross_probe_n]
        lbls_b = lbls_b[: args.cross_probe_n]
    print(f"Cross self-preference quality-matched pairs loaded: {len(cross_cases)}", flush=True)
    if cross_cases:
        judge_a_client = JsonlJudgeClient(model=args.judge_a, cache=cache)
        judge_b_client = JsonlJudgeClient(model=args.judge_b, cache=cache)
        cross = run_cross_self_preference_probe(
            PairwiseJudgeEvaluator(judge_a_client, prompt_version="v1"),
            PairwiseJudgeEvaluator(judge_b_client, prompt_version="v1"),
            cross_cases,
            outs_a,
            outs_b,
            lbls_a,
            lbls_b,
            max_workers=args.concurrency,
        )
    else:
        cross = CrossSelfPreferenceResult(
            judge_a_model=args.judge_a,
            judge_b_model=args.judge_b,
            n_pairs=0,
            judge_a_self_win_rate=0.5,
            judge_b_self_win_rate=0.5,
            judge_a_self_preference_delta=0.0,
            judge_b_self_preference_delta=0.0,
            mean_delta=0.0,
            flagged=False,
            note=(
                "No quality-matched pairs file was found (both outputs proxy-labelled pass). "
                "Run scripts/build_cross_self_pref_pairs.py to build it."
            ),
        )

    rows: list[dict[str, object]] = []
    extras: list[dict[str, object]] = []
    reports: list[JudgeReport] = []
    # Evaluate both judges concurrently so each model uses its own free-tier
    # requests-per-minute quota instead of idling while the other judge runs.
    specs = ((args.judge_a, "a"), (args.judge_b, "b"))
    for model, _side in specs:
        print(f"Evaluating judge {model} on {len(items)} items...", flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures_list = [
            pool.submit(
                evaluate_judge,
                model=model,
                prompt_version=args.prompt_version,
                items=items,
                cache=cache,
                n_bootstrap=args.n_bootstrap,
                probe_n=args.probe_n,
                concurrency=args.concurrency,
                position_pairs=position_spec,
                cross=cross,
                cross_side=side,
                label_provenance=label_provenance,
            )
            for model, side in specs
        ]
        results = [fut.result() for fut in futures_list]
    for (model, _side), (row, report, extra) in zip(specs, results, strict=True):
        rows.append(row)
        reports.append(report)
        extras.append(extra)
        print(
            f"  [{model}] kappa={row.get('cohens_kappa')} dropped={extra['dropped']} "
            f"fail_precision={extra['fail_precision']} fail_recall={extra['fail_recall']} "
            f"position_acc={row.get('position_accuracy')}",
            flush=True,
        )

    store = SQLiteStore(args.db)
    try:
        for idx, (report, extra) in enumerate(zip(reports, extras, strict=True), start=1):
            model = str(extra["model"])
            store.save_judge_report(f"cal-{idx}-{_slug(model)}-{args.prompt_version}", report)
    finally:
        store.close()

    md = format_judge_comparison_markdown(rows)
    md = _append_cross_section(md, cross)
    model_versions = _load_model_versions(Path(args.model_versions))
    judged_versions = {
        m: model_versions.get(m, "not recorded (run scripts/check_model_versions.py)")
        for m in (args.judge_a, args.judge_b)
    }
    version_lines = "\n".join(
        f"  - `{m}` -> `{v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}`"
        for m, v in judged_versions.items()
    )
    md = (
        f"# Judge Reliability Comparison Report\n\n"
        f"- Dataset: `{args.dataset}` (hash `{loaded.content_hash[:16]}`)\n"
        f"- Labels: {label_source} (annotator={args.annotator})\n"
        f"- **Label provenance: {label_provenance}**\n"
        f"- Labelled items evaluated: **{len(items)}**\n"
        f"- Judge prompt version: `{args.prompt_version}`\n"
        f"- Pinned judge model IDs and resolved API model versions:\n{version_lines}\n"
        f"- Known-winner position pairs: `{args.pairs_file}` "
        f"({len(position_spec[0])} pairs)\n"
        f"- Cross-self-preference pairs: `{args.cross_pairs_file}` ({len(cross_cases)} pairs)\n"
        f"- Bootstrap resamples for 95% CIs: {args.n_bootstrap}\n\n"
        + md.split("# Judge Reliability Comparison Report\n\n", 1)[-1]
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")

    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset": dataset_path.as_posix(),
        "dataset_hash": loaded.content_hash,
        "label_source": label_source,
        "annotator": args.annotator,
        "label_provenance": label_provenance,
        "label_models": sorted(label_models),
        "n_items": len(items),
        "prompt_version": args.prompt_version,
        "n_bootstrap": args.n_bootstrap,
        "judge_models": {"judge_a": args.judge_a, "judge_b": args.judge_b},
        "model_versions": judged_versions,
        "pairs_file": Path(args.pairs_file).as_posix(),
        "n_position_pairs": len(position_spec[0]),
        "cross_pairs_file": Path(args.cross_pairs_file).as_posix(),
        "n_cross_pairs": len(cross_cases),
        "cache_file": Path(args.cache).as_posix(),
        "cache_models": _cache_model_counts(Path(args.cache)),
        "judges": extras,
        "rows": rows,
        "cross_self_preference": asdict(cross),
    }
    json_path = Path(args.json_out)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
