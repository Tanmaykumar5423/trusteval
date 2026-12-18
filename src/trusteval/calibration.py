"""Judge calibration metrics: Cohen's kappa, QWK, Spearman, confusion matrix, and CIs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class AgreementSummary:
    """Agreement metrics between human labels and LLM-judge predictions.

    Agreement is computed on valid judge responses only. `n_dropped` and
    `parse_failure_rate` make judge failures visible instead of silently
    counting them as "fail" predictions.
    """

    n_items: int
    labels: list[str]
    cohens_kappa: float
    quadratic_weighted_kappa: float | None
    spearman_rho: float | None
    confusion_matrix: list[list[int]]
    n_dropped: int = 0
    parse_failure_rate: float = 0.0
    kappa_ci: tuple[float, float] | None = None
    qwk_ci: tuple[float, float] | None = None
    spearman_ci: tuple[float, float] | None = None
    fail_prevalence: float | None = None
    judge_fail_rate: float | None = None
    fail_precision: float | None = None
    fail_recall: float | None = None
    fail_f1: float | None = None
    n_bootstrap: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def failure_rate(self) -> float:
        """Alias for parse_failure_rate: share of judge calls that returned no valid score."""
        return self.parse_failure_rate


def confusion_matrix(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    labels: Sequence[str] | None = None,
) -> tuple[list[str], list[list[int]]]:
    """Compute a confusion matrix matching scikit-learn's row=true, col=pred layout."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    ordered_labels = list(labels) if labels is not None else sorted(set(y_true) | set(y_pred))
    idx = {lbl: i for i, lbl in enumerate(ordered_labels)}
    k = len(ordered_labels)
    mat = [[0] * k for _ in range(k)]
    for t, p in zip(y_true, y_pred, strict=True):
        if t in idx and p in idx:
            mat[idx[t]][idx[p]] += 1
    return ordered_labels, mat


def cohens_kappa(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    labels: Sequence[str] | None = None,
    weights: str | None = None,
) -> float:
    """Compute unweighted or quadratic-weighted Cohen's kappa matching scikit-learn."""
    if len(y_true) == 0:
        raise ValueError("Cannot compute Cohen's kappa on empty sequences")
    ordered_labels, cm = confusion_matrix(y_true, y_pred, labels=labels)
    k = len(ordered_labels)
    n = sum(sum(row) for row in cm)
    if n == 0:
        return 0.0

    row_sums = [sum(cm[i]) for i in range(k)]
    col_sums = [sum(cm[i][j] for i in range(k)) for j in range(k)]

    if weights is None:
        po = sum(cm[i][i] for i in range(k)) / n
        pe = sum(row_sums[i] * col_sums[i] for i in range(k)) / (n * n)
        if pe == 1.0:
            return 1.0 if po == 1.0 else 0.0
        return (po - pe) / (1.0 - pe)

    if weights == "quadratic":
        if k <= 1:
            return 1.0
        denom_scale = (k - 1) ** 2
        num = 0.0
        den = 0.0
        for i in range(k):
            for j in range(k):
                w = ((i - j) ** 2) / denom_scale
                expected = (row_sums[i] * col_sums[j]) / n
                num += w * cm[i][j]
                den += w * expected
        return 1.0 - (num / den) if den != 0.0 else 0.0

    raise ValueError(f"Unsupported weights='{weights}'. Expected None or 'quadratic'.")


def _rankdata(values: Sequence[float]) -> list[float]:
    """Average-tie ranking matching scipy.stats.rankdata."""
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda x: x[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for m in range(i, j + 1):
            ranks[indexed[m][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_correlation(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute Spearman rank correlation matching scipy.stats.spearmanr."""
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")
    if len(x) < 2:
        raise ValueError("Need at least 2 observations for Spearman correlation")
    rx = _rankdata(x)
    ry = _rankdata(y)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    den_x = sum((a - mx) ** 2 for a in rx) ** 0.5
    den_y = sum((b - my) ** 2 for b in ry) ** 0.5
    if den_x == 0.0 or den_y == 0.0:
        return 0.0
    return float(num / (den_x * den_y))


def fail_class_metrics(
    human_labels: Sequence[str],
    judge_labels: Sequence[str],
    *,
    positive: str = "fail",
) -> dict[str, float | None]:
    """Prevalence and judge precision/recall/F1 on the `positive` class (default 'fail').

    Uses human labels as ground truth. Returns None for undefined ratios (e.g. the
    judge never predicted `positive`, so precision is undefined).
    """
    n = len(human_labels)
    if n == 0:
        return {
            "prevalence": None,
            "judge_rate": None,
            "precision": None,
            "recall": None,
            "f1": None,
        }
    tp = sum(
        1
        for h, j in zip(human_labels, judge_labels, strict=True)
        if h == positive and j == positive
    )
    fn = sum(
        1
        for h, j in zip(human_labels, judge_labels, strict=True)
        if h == positive and j != positive
    )
    fp = sum(
        1
        for h, j in zip(human_labels, judge_labels, strict=True)
        if h != positive and j == positive
    )
    prevalence = (tp + fn) / n
    judge_rate = (tp + fp) / n
    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall = tp / (tp + fn) if (tp + fn) > 0 else None
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and (precision + recall) > 0
        else None
    )
    return {
        "prevalence": prevalence,
        "judge_rate": judge_rate,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _metric_over_indices(
    idx: np.ndarray,
    *,
    human_labels: Sequence[str],
    judge_labels: Sequence[str],
    labels: Sequence[str],
    human_scores: Sequence[float] | None,
    judge_scores: Sequence[float] | None,
    ordinal: bool,
) -> tuple[float, float | None, float | None]:
    h_lbl = [human_labels[int(i)] for i in idx]
    j_lbl = [judge_labels[int(i)] for i in idx]
    kappa = cohens_kappa(h_lbl, j_lbl, labels=labels)
    qwk: float | None = None
    rho: float | None = None
    has_scores = human_scores is not None and judge_scores is not None
    if ordinal:
        if has_scores:
            assert human_scores is not None and judge_scores is not None
            h_ord = [str(round(float(human_scores[int(i)]))) for i in idx]
            j_ord = [str(round(float(judge_scores[int(i)]))) for i in idx]
            ord_labels = sorted(set(h_ord) | set(j_ord), key=float)
            qwk = cohens_kappa(h_ord, j_ord, labels=ord_labels, weights="quadratic")
        else:
            qwk = cohens_kappa(h_lbl, j_lbl, labels=labels, weights="quadratic")
    if has_scores:
        assert human_scores is not None and judge_scores is not None
        rho = spearman_correlation(
            [float(human_scores[int(i)]) for i in idx],
            [float(judge_scores[int(i)]) for i in idx],
        )
    return kappa, qwk, rho


def bootstrap_agreement_cis(
    human_labels: Sequence[str],
    judge_labels: Sequence[str],
    *,
    labels: Sequence[str],
    human_scores: Sequence[float] | None = None,
    judge_scores: Sequence[float] | None = None,
    ordinal: bool = False,
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, tuple[float, float] | None]:
    """Item-level percentile bootstrap CIs for kappa, QWK, and Spearman rho."""
    n = len(human_labels)
    if n == 0:
        return {"kappa": None, "qwk": None, "spearman": None}
    rng = np.random.default_rng(seed)
    kappas: list[float] = []
    qwks: list[float] = []
    rhos: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        try:
            kappa, qwk, rho = _metric_over_indices(
                idx,
                human_labels=human_labels,
                judge_labels=judge_labels,
                labels=labels,
                human_scores=human_scores,
                judge_scores=judge_scores,
                ordinal=ordinal,
            )
        except (ValueError, ZeroDivisionError):
            continue
        kappas.append(kappa)
        if qwk is not None:
            qwks.append(qwk)
        if rho is not None:
            rhos.append(rho)

    def _ci(vals: list[float]) -> tuple[float, float] | None:
        if not vals:
            return None
        lo, hi = np.quantile(np.asarray(vals, dtype=float), [alpha / 2.0, 1.0 - alpha / 2.0])
        return (round(float(lo), 6), round(float(hi), 6))

    return {
        "kappa": _ci(kappas),
        "qwk": _ci(qwks),
        "spearman": _ci(rhos),
    }


def compute_agreement(
    human_labels: Sequence[str],
    judge_labels: Sequence[str],
    *,
    human_scores: Sequence[float] | None = None,
    judge_scores: Sequence[float] | None = None,
    labels: Sequence[str] | None = None,
    ordinal: bool = False,
    n_dropped: int = 0,
    parse_failure_rate: float = 0.0,
    n_bootstrap: int = 1000,
    bootstrap_alpha: float = 0.05,
    seed: int = 42,
) -> AgreementSummary:
    """Compute full agreement report between human and judge judgments on valid items."""
    if len(human_labels) != len(judge_labels):
        raise ValueError("human_labels and judge_labels must have the same length")
    if len(human_labels) == 0:
        raise ValueError("Cannot compute agreement on empty sequences")

    ordered, cm = confusion_matrix(human_labels, judge_labels, labels=labels)
    kappa = cohens_kappa(human_labels, judge_labels, labels=ordered)

    if ordinal:
        if human_scores is not None and judge_scores is not None:
            h_ord = [str(round(float(x))) for x in human_scores]
            j_ord = [str(round(float(x))) for x in judge_scores]
            ord_labels = sorted(set(h_ord) | set(j_ord), key=float)
            qwk = cohens_kappa(h_ord, j_ord, labels=ord_labels, weights="quadratic")
        else:
            qwk = cohens_kappa(human_labels, judge_labels, labels=ordered, weights="quadratic")
    else:
        qwk = None

    rho = (
        spearman_correlation(human_scores, judge_scores)
        if human_scores is not None and judge_scores is not None
        else None
    )

    cis: dict[str, tuple[float, float] | None] = {"kappa": None, "qwk": None, "spearman": None}
    if n_bootstrap > 0:
        cis = bootstrap_agreement_cis(
            human_labels,
            judge_labels,
            labels=ordered,
            human_scores=human_scores,
            judge_scores=judge_scores,
            ordinal=ordinal,
            n_bootstrap=n_bootstrap,
            alpha=bootstrap_alpha,
            seed=seed,
        )

    rates = fail_class_metrics(human_labels, judge_labels, positive="fail")
    return AgreementSummary(
        n_items=len(human_labels),
        labels=ordered,
        cohens_kappa=kappa,
        quadratic_weighted_kappa=qwk,
        spearman_rho=rho,
        confusion_matrix=cm,
        n_dropped=n_dropped,
        parse_failure_rate=parse_failure_rate,
        kappa_ci=cis.get("kappa"),
        qwk_ci=cis.get("qwk"),
        spearman_ci=cis.get("spearman"),
        fail_prevalence=rates["prevalence"],
        judge_fail_rate=rates["judge_rate"],
        fail_precision=rates["precision"],
        fail_recall=rates["recall"],
        fail_f1=rates["f1"],
        n_bootstrap=n_bootstrap if n_bootstrap > 0 else 0,
    )
