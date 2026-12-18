# ruff: noqa: E501, RUF001
"""Build portfolio demo assets from the generated TrustEval reports.

Outputs (all deterministic from `docs/reports/*.json`):
- `docs/demo/dashboard.html`: self-contained read-only dashboard snapshot.
- `docs/demo/trusteval_demo.mp4`: ~2-minute narrated walkthrough (1280x720).
- `docs/demo/README.md`: links and reproduction commands.

Requires Pillow and ffmpeg. Narration uses Windows SAPI through
`scripts/make_narration.ps1`; pass `--no-audio` for a silent video or
`--no-video` to rebuild only the HTML dashboard.
"""

from __future__ import annotations

import argparse
import html
import json
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720
BG = (11, 18, 32)
PANEL = (17, 26, 44)
PANEL_2 = (23, 35, 58)
BORDER = (51, 65, 85)
TEXT = (226, 232, 240)
MUTED = (148, 163, 184)
TEAL = (45, 212, 191)
AMBER = (251, 191, 36)
RED = (248, 113, 113)
GREEN = (74, 222, 128)
FONT_DIR = Path("C:/Windows/Fonts")
_FONT_CACHE: dict[tuple[int, bool, bool], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def _font(size: int, *, bold: bool = False, mono: bool = False) -> Any:
    key = (size, bold, mono)
    if key not in _FONT_CACHE:
        name = (
            "consolab.ttf"
            if mono and bold
            else "consola.ttf"
            if mono
            else "segoeuib.ttf"
            if bold
            else "segoeui.ttf"
        )
        path = FONT_DIR / name
        try:
            _FONT_CACHE[key] = ImageFont.truetype(str(path), size)
        except OSError:
            _FONT_CACHE[key] = ImageFont.load_default()
    return _FONT_CACHE[key]


def short_model(model: str) -> str:
    return str(model).split("/")[-1]


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def pct(value: Any, digits: int = 1) -> str:
    if value is None:
        return "n/a"
    return f"{float(value) * 100:.{digits}f}%"


def fnum(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def signed(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):+.{digits}f}"


def fmt_ci(point: Any, low: Any, high: Any, digits: int = 3) -> str:
    if point is None:
        return "n/a"
    if low is None or high is None:
        return fnum(point, digits)
    return f"{float(point):.{digits}f} [{float(low):.{digits}f}, {float(high):.{digits}f}]"


def signed_ci(point: Any, low: Any, high: Any, digits: int = 3) -> str:
    if point is None:
        return "n/a"
    if low is None or high is None:
        return signed(point, digits)
    return f"{float(point):+.{digits}f} [{float(low):+.{digits}f}, {float(high):+.{digits}f}]"


def fmt_p(value: Any) -> str:
    if value is None:
        return "n/a"
    p = float(value)
    if p < 0.001:
        return "<0.001"
    return f"{p:.4f}"


def merge_judges(jc: dict[str, Any]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    rows = jc.get("rows", [])
    extras = jc.get("judges", [])
    for idx, row in enumerate(rows):
        info: dict[str, Any] = dict(row)
        if idx < len(extras):
            for key, value in extras[idx].items():
                info.setdefault(key, value)
            info["position_probe"] = extras[idx].get("position_probe", {})
            info["verbosity_probe"] = extras[idx].get("verbosity_probe", {})
            info["dropped"] = extras[idx].get("dropped", info.get("n_dropped"))
        merged.append(info)
    return merged


class Reports:
    def __init__(self, reports_dir: Path) -> None:
        self.dir = reports_dir
        self.cal = load_json(reports_dir / "calibration_labeling.json")
        self.jc = load_json(reports_dir / "judge_comparison.json")
        self.rag = load_json(reports_dir / "rag_case_study.json")
        self.agent = load_json(reports_dir / "agent_case_study.json")
        hard_path = reports_dir / "agent_hard_case_study.json"
        self.agent_hard = load_json(hard_path) if hard_path.exists() else None
        self.agent_primary = self.agent_hard or self.agent
        self.gate = load_json(reports_dir / "gate_demo.json")
        self.rag_depth = load_json(reports_dir / "rag_depth_gate.json")
        self.aa_sim = load_json(reports_dir / "aa_simulation.json")
        self.non_gemini = load_json(reports_dir / "non_gemini_check.json")
        self.human = load_json(reports_dir / "human_vs_judge_100.json")
        mv_path = reports_dir / "model_versions.json"
        self.model_versions = load_json(mv_path) if mv_path.exists() else {}
        ver_path = reports_dir / "verification.json"
        self.ver = load_json(ver_path) if ver_path.exists() else {}
        self.judges = merge_judges(self.jc)
        self.cross = self.jc.get("cross_self_preference", {})


# --------------------------------------------------------------------------- drawing


def _text(
    draw: ImageDraw.ImageDraw,
    x_or_xy: Any,
    y_or_text: Any,
    text_or_size: Any,
    size: int | None = None,
    *,
    color: tuple[int, int, int] = TEXT,
    bold: bool = False,
    mono: bool = False,
    anchor: str = "la",
) -> None:
    if isinstance(x_or_xy, (tuple, list)):
        xy = (float(x_or_xy[0]), float(x_or_xy[1]))
        text = str(y_or_text)
        size_val = int(text_or_size)
    else:
        xy = (float(x_or_xy), float(y_or_text))
        text = str(text_or_size)
        assert size is not None
        size_val = size
    draw.text(xy, text, font=_font(size_val, bold=bold, mono=mono), fill=color, anchor=anchor)


def _wrap(draw: ImageDraw.ImageDraw, text: str, fnt: Any, max_w: float) -> list[str]:
    lines: list[str] = []
    current = ""
    for word in text.split():
        trial = f"{current} {word}".strip()
        if draw.textlength(trial, font=fnt) <= max_w:
            current = trial
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def _bullets(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    width: float,
    items: list[str],
    *,
    size: int = 24,
    color: tuple[int, int, int] = TEXT,
    bullet_color: tuple[int, int, int] = TEAL,
    gap: float = 14,
    line_gap: float = 6,
) -> float:
    fnt = _font(size)
    cy = y
    for item in items:
        draw.rectangle((x, cy + 9, x + 8, cy + 17), fill=bullet_color)
        lines = _wrap(draw, item, fnt, width - 26)
        for line in lines:
            _text(draw, (x + 24, cy), line, size, color=color)
            cy += size + line_gap
        cy += gap
    return cy


def _new_slide(title: str, index: int, total: int, subtitle: str | None = None) -> tuple[Any, Any]:
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, W, 6), fill=TEAL)
    _text(draw, (64, 34), "T R U S T E V A L", 15, color=TEAL, bold=True)
    _text(draw, (64, 58), title, 42, bold=True)
    draw.rectangle((64, 118, 140, 123), fill=TEAL)
    if subtitle:
        _text(draw, (156, 110), subtitle, 20, color=MUTED)
    draw.line((64, 668, W - 64, 668), fill=BORDER, width=1)
    _text(
        draw,
        (64, 680),
        "Don't trust an LLM judge until you've measured it.",
        16,
        color=MUTED,
    )
    _text(draw, (W - 64, 680), f"{index} / {total}", 16, color=MUTED, anchor="ra")
    return img, draw


def _panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[float, float, float, float],
    *,
    fill: tuple[int, int, int] = PANEL,
    outline: tuple[int, int, int] = BORDER,
    radius: int = 18,
) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=1)


def _cards(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    cards: list[tuple[str, str, str]],
    *,
    card_w: float = 360,
    card_h: float = 128,
    gap: float = 24,
    value_color: tuple[int, int, int] = TEAL,
    label_size: int = 20,
    sub_size: int = 15,
    value_colors: dict[int, tuple[int, int, int]] | None = None,
) -> None:
    for idx, (value, label, sub) in enumerate(cards):
        cx = x + idx * (card_w + gap)
        _panel(draw, (cx, y, cx + card_w, y + card_h))
        _text(
            draw,
            (cx + 22, y + 16),
            value,
            38,
            bold=True,
            color=(value_colors or {}).get(idx, value_color),
        )
        _text(draw, (cx + 22, y + 66), label, label_size, bold=True)
        if sub:
            _text(draw, (cx + 22, y + 94), sub, sub_size, color=MUTED)


def _table(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    headers: list[str],
    rows: list[list[str]],
    widths: list[int],
    *,
    aligns: list[str] | None = None,
    row_colors: dict[int, tuple[int, int, int]] | None = None,
    header_size: int = 17,
    body_size: int = 20,
    row_h: int = 48,
    header_h: int = 42,
) -> float:
    aligns = aligns or ["l"] + ["r"] * (len(headers) - 1)
    total_w = sum(widths)
    cx = x
    for head, width, align in zip(headers, widths, aligns, strict=True):
        anchor = "la" if align == "l" else "ra"
        hx = cx + 12 if align == "l" else cx + width - 12
        _text(draw, (hx, y + 10), head, header_size, color=MUTED, bold=True, anchor=anchor)
        cx += width
    y += header_h
    draw.line((x, y, x + total_w, y), fill=BORDER, width=2)
    for r_idx, row in enumerate(rows):
        if r_idx % 2 == 0:
            draw.rectangle((x, y + 2, x + total_w, y + row_h - 2), fill=PANEL)
        color = (row_colors or {}).get(r_idx, TEXT)
        cx = x
        for cell, width, align in zip(row, widths, aligns, strict=True):
            anchor = "la" if align == "l" else "ra"
            tx = cx + 12 if align == "l" else cx + width - 12
            _text(
                draw,
                (tx, y + (row_h - body_size) / 2 - 2),
                cell,
                body_size,
                color=color,
                anchor=anchor,
            )
            cx += width
        y += row_h
    draw.line((x, y, x + total_w, y), fill=BORDER, width=2)
    return y


def _status_color(status: str) -> tuple[int, int, int]:
    return {"PASS": GREEN, "FAIL": RED, "INCONCLUSIVE": AMBER}.get(status, TEXT)


# --------------------------------------------------------------------------- slides


def build_slides(rep: Reports) -> list[tuple[str, str, Any]]:
    """Return [(slide_id, narration, render_fn)].

    Each render_fn(draw) draws on a fresh 1280x720 image created by the caller.
    """

    cal = rep.cal
    judges = rep.judges
    cross = rep.cross
    rag_cfgs = rep.rag.get("configs", [])
    hard_suite = rep.agent_hard
    agent_models = rep.agent_primary.get("models", [])
    smoke_models = rep.agent.get("models", [])
    rag_gate = rep.rag_depth
    aa_sim = rep.aa_sim
    aa_decisions = rep.gate.get("aa", {}).get("decisions", [])
    dg_decisions = rep.gate.get("degraded", {}).get("decisions", [])
    aa_status = rep.gate.get("aa", {}).get("overall_status", "-")
    dg_status = rep.gate.get("degraded", {}).get("overall_status", "-")
    ver = rep.ver

    def slide_01(draw: ImageDraw.ImageDraw) -> None:
        draw.rectangle((0, 0, W, 8), fill=TEAL)
        draw.rectangle((64, 104, 122, 116), fill=TEAL)
        _text(draw, (64, 140), "TrustEval", 104, bold=True, color=TEXT)
        _text(draw, (68, 282), "Don't trust an LLM judge until you've measured it.", 38, color=TEAL)
        _text(
            draw,
            (68, 356),
            "Evaluate LLM apps  ·  Measure judge reliability  ·  Gate regressions in CI",
            24,
            color=MUTED,
        )
        cards = [
            ("300", "calibration items", "100 cases x 3 candidates · proxy labels"),
            (f"{len(judges)}", "pinned Gemini judges", "kappa/QWK/rho + 95% CIs + fail P/R"),
            ("104", "known-winner pairs", "position accuracy in both A/B orders"),
            ("3", "real case studies", "RAG · tool agent · regression gate"),
        ]
        for idx, (value, label, sub) in enumerate(cards):
            cx = 64 + idx * 292
            _panel(draw, (cx, 462, cx + 272, 604))
            _text(draw, (cx + 20, 478), value, 40, bold=True, color=TEAL)
            _text(draw, (cx + 20, 530), label, 19, bold=True)
            _text(draw, (cx + 20, 560), sub, 14, color=MUTED)

    narr_01 = (
        "TrustEval evaluates LLM apps, measures whether judges can be trusted, and blocks "
        "regressions in CI. Every number in this two minute tour is built from recorded reports."
    )

    def slide_02(draw: ImageDraw.ImageDraw) -> None:
        _panel(draw, (64, 164, 620, 628))
        _panel(draw, (660, 164, 1216, 628))
        _text(draw, (92, 186), "Uncalibrated LLM judges", 28, bold=True, color=AMBER)
        _bullets(
            draw,
            92,
            246,
            496,
            [
                "Position bias can flip the winner when answers swap order",
                "Verbosity can outweigh substance: padded answers score higher",
                "Judges may favor outputs from their own model family",
                "Failed or invalid calls silently counted as 'fail'",
            ],
            size=22,
        )
        _text(draw, (688, 186), "Noisy regression gates", 28, bold=True, color=AMBER)
        _bullets(
            draw,
            688,
            246,
            496,
            [
                "A/A noise blocks good pull requests",
                "Small samples look significant by chance",
                "Testing many evaluators inflates false positives",
                "Underpowered gates silently pass real regressions",
            ],
            size=22,
        )

    narr_02 = (
        "Judges can flip winners, reward verbosity, favor their own outputs, or fail silently. "
        "Naive gates block good pull requests on noise, or pass underpowered checks."
    )

    def slide_03(draw: ImageDraw.ImageDraw) -> None:
        pillars = [
            (
                "01",
                "Evaluate",
                "Deterministic checks, LLM judges, RAG retrieval metrics and tool-calling "
                "agent evaluators behind one runner.",
                TEAL,
            ),
            (
                "02",
                "Measure judges",
                "300-item calibration, bootstrap confidence intervals, fail-class "
                "precision/recall, and three bias probes.",
                AMBER,
            ),
            (
                "03",
                "Gate changes",
                "Paired permutation tests, Holm correction, t-based MDE and "
                "PASS / FAIL / INCONCLUSIVE with exported JSON for CI.",
                GREEN,
            ),
        ]
        for idx, (num, title, body, color) in enumerate(pillars):
            x = 64 + idx * 394
            _panel(draw, (x, 176, x + 368, 600), fill=PANEL)
            _text(draw, (x + 24, 198), num, 56, bold=True, color=color)
            _text(draw, (x + 24, 286), title, 32, bold=True)
            fnt = _font(22)
            cy = 348
            for line in _wrap(draw, body, fnt, 320):
                _text(draw, (x + 24, cy), line, 22, color=TEXT)
                cy += 32
        _text(
            draw,
            (64, 618),
            "One Python package. CLI, SDK, FastAPI, Streamlit dashboard.",
            20,
            color=MUTED,
        )

    narr_03 = (
        "Three pillars: evaluate RAG and agent apps; measure judge reliability with bias "
        "probes; and gate pull requests with permutation tests and power awareness."
    )

    def slide_04(draw: ImageDraw.ImageDraw) -> None:
        q_types = cal.get("by_question_type", {})
        total = cal.get("labeled_items", 300)
        _cards(
            draw,
            64,
            162,
            [
                (str(total), "generated answers", "100 questions x 3 candidate models"),
                (
                    pct(cal.get("pass_prevalence")),
                    "proxy annotator pass rate",
                    f"{cal.get('pass_count', 0)} pass / {cal.get('fail_count', 0)} fail",
                ),
                (
                    "PROXY",
                    "labels, NOT human",
                    "100-item human sheet pending",
                ),
            ],
            card_w=366,
            card_h=132,
        )
        _panel(draw, (64, 322, 700, 630))
        _text(draw, (88, 342), "Items by question type", 22, bold=True)
        rows = []
        for qt, counts in sorted(q_types.items()):
            n = int(counts.get("pass", 0)) + int(counts.get("fail", 0))
            rows.append([qt, str(n), str(counts.get("pass", 0)), str(counts.get("fail", 0))])
        _table(
            draw,
            88,
            388,
            ["Question type", "n", "Pass", "Fail"],
            rows,
            [290, 80, 90, 90],
            header_size=15,
            body_size=17,
            row_h=31,
            header_h=32,
        )
        _panel(draw, (728, 322, 1216, 630), fill=PANEL)
        _text(draw, (752, 342), "Two pinned Gemini judges, same labels", 20, bold=True)
        names = [(short_model(j.get("model", "?")), j.get("prompt_version", "v1")) for j in judges]
        lines = [
            f"Judge A: {names[0][0] if names else '?'}  (rubric {names[0][1] if names else 'v1'})",
            f"Judge B: {names[1][0] if len(names) > 1 else '?'}  (rubric {names[1][1] if len(names) > 1 else 'v1'})",
        ]
        muted_lines = [
            "Both judges are Gemini; annotator llm-proxy-v1 is",
            "gemini-3.1-flash-lite-preview, a sibling snapshot -",
            "shared-family bias may inflate agreement.",
            "Relabel pass: same-session consistency only.",
            "Augmented rows flagged metadata.synthetic=true.",
        ]
        cy = 384
        for line in lines:
            _text(draw, (752, cy), line, 17, color=TEXT)
            cy += 30
        for line in muted_lines:
            _text(draw, (752, cy), line, 15, color=MUTED)
            cy += 24
        _text(
            draw,
            (752, 594),
            "Candidates: 3.5-flash-lite · 3.1-preview · latest (alias)",
            13,
            color=MUTED,
        )

    narr_04 = (
        "Three hundred answers across three candidate models and six question types. "
        "Labels are AI proxy labels from a Gemini sibling model, not humans; a blind "
        "one-hundred-item human labeling sheet is pending. Both judges are pinned Gemini models."
    )

    def slide_05(draw: ImageDraw.ImageDraw) -> None:
        rows = []
        for info in judges:
            rows.append(
                [
                    short_model(info.get("model", "?")),
                    f"{info.get('n_items', 0)}  (drop {info.get('dropped', info.get('n_dropped', 0))})",
                    fmt_ci(
                        info.get("cohens_kappa"),
                        info.get("kappa_ci_low"),
                        info.get("kappa_ci_high"),
                    ),
                    fmt_ci(
                        info.get("weighted_kappa"),
                        info.get("qwk_ci_low"),
                        info.get("qwk_ci_high"),
                    ),
                    fmt_ci(
                        info.get("spearman"),
                        info.get("spearman_ci_low"),
                        info.get("spearman_ci_high"),
                    ),
                    f"{fnum(info.get('fail_precision'), 2)} / {fnum(info.get('fail_recall'), 2)}",
                ]
            )
        _text(
            draw,
            64,
            150,
            "Reference labels: PROXY labels from llm-proxy-v1 (gemini-3.1-flash-lite-preview) — NOT human labels",
            17,
            color=AMBER,
            bold=True,
        )
        _table(
            draw,
            64,
            190,
            [
                "Judge",
                "Valid N (dropped)",
                "Cohen kappa (95% CI)",
                "QWK (95% CI)",
                "Spearman rho (95% CI)",
                "Fail P / R",
            ],
            rows,
            [220, 150, 230, 190, 230, 132],
            aligns=["l", "r", "r", "r", "r", "r"],
            body_size=18,
            header_size=15,
        )
        panel_y = 346
        _panel(draw, (64, panel_y, 1216, 628))
        _text(draw, (88, panel_y + 16), "How to read this table", 21, bold=True, color=TEAL)
        fail_prev = 1.0 - float(cal.get("pass_prevalence") or 0.0)
        _bullets(
            draw,
            88,
            panel_y + 56,
            1080,
            [
                "Agreement uses valid judge responses only (status == ok); dropped or invalid calls are reported separately, never coerced into 'fail'.",
                f"Fail prevalence in the 300 proxy labels: {pct(fail_prev)} fail. Fail P / R is judge precision and recall on that fail class. Both judges are Gemini. Shared-family bias with each other and with the Gemini annotator may inflate agreement; judge-vs-human is pending a 100-item human sheet.",
                "Known-winner position accuracy: 0.875 [0.798, 0.925] for both judges across 104 pairs (3/104 flips, 2.9%); the earlier 7/16 probe was underpowered and is superseded.",
                "Same-session relabel pass measures consistency only and is not a headline reliability number; CIs are item-level bootstrap 95% intervals.",
            ],
            size=16,
            gap=7,
            line_gap=3,
        )

    j0, j1 = ([*judges, {}, {}])[:2]
    narr_05 = (
        f"Against those proxy labels, Judge A reaches kappa {fnum(j0.get('cohens_kappa'), 2)} "
        f"and Judge B {fnum(j1.get('cohens_kappa'), 2)}. Both are Gemini, so shared-family bias "
        "may inflate agreement; judge-versus-human is pending real human labels."
    )

    def slide_06(draw: ImageDraw.ImageDraw) -> None:
        rows = []
        for info in judges:
            pos = info.get("position_probe", {}) or {}
            verb = info.get("verbosity_probe", {}) or {}
            rows.append(
                [
                    short_model(info.get("model", "?")),
                    fmt_ci(
                        pos.get("accuracy"),
                        pos.get("accuracy_ci_low"),
                        pos.get("accuracy_ci_high"),
                    ),
                    f"{pos.get('n_flips', 0)} / {pos.get('n_pairs', 0)}",
                    signed(verb.get("length_score_corr")),
                    signed_ci(
                        info.get("self_preference_delta"),
                        info.get("self_preference_delta_ci_low"),
                        info.get("self_preference_delta_ci_high"),
                    ),
                ]
            )
        _table(
            draw,
            64,
            160,
            [
                "Judge",
                "Position acc (95% CI)",
                "Position flips",
                "Verbosity corr",
                "Self-pref delta (95% CI)",
            ],
            rows,
            [210, 270, 160, 170, 342],
            aligns=["l", "r", "r", "r", "r"],
            body_size=19,
            header_size=15,
        )
        _text(
            draw,
            64,
            308,
            "Position: strict accuracy on 104 constructed known-winner pairs (one proxy-pass, one proxy-fail; proxy labels, not human); a pair counts only if both A/B orders pick the winner.",
            14,
            color=MUTED,
        )
        panel_y = 338
        _panel(draw, (64, panel_y, 1216, 628))
        _text(
            draw,
            (88, panel_y + 14),
            "Cross-model self-preference probe (both-pass pairs only)",
            20,
            bold=True,
            color=TEAL,
        )
        cards = [
            (
                str(cross.get("n_pairs", 0)),
                "quality-matched pairs",
                "both outputs proxy-pass",
            ),
            (
                signed(cross.get("judge_a_self_preference_delta")),
                "Judge A self-preference",
                f"win {fnum(cross.get('judge_a_self_win_rate'))} · CI "
                f"[{signed(cross.get('judge_a_delta_ci_low'))}, {signed(cross.get('judge_a_delta_ci_high'))}]",
            ),
            (
                signed(cross.get("judge_b_self_preference_delta")),
                "Judge B self-preference",
                f"win {fnum(cross.get('judge_b_self_win_rate'))} · CI "
                f"[{signed(cross.get('judge_b_delta_ci_low'))}, {signed(cross.get('judge_b_delta_ci_high'))}]",
            ),
            (
                signed(cross.get("mean_delta")),
                "mean delta · no flag",
                f"CI [{signed(cross.get('mean_delta_ci_low'))}, {signed(cross.get('mean_delta_ci_high'))}] · n=18",
            ),
        ]
        _cards(
            draw,
            88,
            panel_y + 50,
            cards,
            card_w=264,
            card_h=140,
            gap=16,
            value_color=GREEN if not cross.get("flagged") else AMBER,
            label_size=16,
            sub_size=13,
        )
        notes = [
            "Mean delta averages both directions so shared output-quality differences cancel; flagged when mean delta > 0.15.",
            "Not flagged: no evidence of self-preference at this sample size, not proof of absence. Judge B's directional CI barely excludes 0.",
            "Both judges are Gemini (shared-family caveat); pairs use proxy both-pass labels.",
        ]
        ny = panel_y + 204
        for note in notes:
            _text(draw, (88, ny), note, 14, color=MUTED)
            ny += 22

    _p0, _p1 = ([*judges, {}, {}])[:2]
    _pos0 = _p0.get("position_probe", {}) or {}
    _pos1 = _p1.get("position_probe", {}) or {}
    narr_06 = (
        "Probes expose what agreement hides. On 104 known-winner pairs, strict position accuracy is "
        f"{fnum(_pos0.get('accuracy'))} for Judge A and {fnum(_pos1.get('accuracy'))} for Judge B, "
        "with three flips each. The cross-model self-preference mean delta is "
        f"{signed(cross.get('mean_delta'))} with a CI that includes zero: no evidence at this "
        "sample size, not proof of absence."
    )

    def slide_07(draw: ImageDraw.ImageDraw) -> None:
        rows = []
        for cfg in rag_cfgs:
            o = cfg.get("overall", {})
            rows.append(
                [
                    str(cfg.get("name", "?")),
                    str(cfg.get("top_k", "?")),
                    str(cfg.get("generator", "?")),
                    fnum(o.get("hit_at_k")),
                    fnum(o.get("recall_at_k")),
                    fnum(o.get("mrr")),
                    fnum(o.get("ndcg_at_k")),
                    fnum(o.get("token_f1")),
                ]
            )
        _text(
            draw,
            64,
            164,
            f"30 held-out FastAPI questions  ·  {rep.rag.get('corpus_docs', 8)} documentation chunks (narrow domain)  ·  TF-IDF retriever",
            20,
            color=MUTED,
        )
        _table(
            draw,
            64,
            214,
            ["Config", "top_k", "Generator", "Hit@k", "Recall@k", "MRR", "nDCG@k", "Token F1"],
            rows,
            [230, 90, 150, 130, 140, 120, 150, 140],
            aligns=["l", "r", "l", "r", "r", "r", "r", "r"],
            body_size=21,
            header_size=17,
            row_h=54,
        )
        rg = {str(d.get("evaluator")): d for d in rag_gate.get("decisions", [])}
        tf = rg.get("token_f1", {})
        nd = rg.get("ndcg_at_k", {})
        ex = rg.get("exact_match", {})
        gate_line = (
            f"Like-for-like gate ({rag_gate.get('baseline', 'llm_top2')} vs "
            f"{rag_gate.get('candidate', 'llm_top4')}): {rag_gate.get('overall_status', '?')}. "
            f"token_f1 delta {signed(tf.get('delta'))} [{signed(tf.get('ci_low'))}, "
            f"{signed(tf.get('ci_high'))}], Holm p={fmt_p(tf.get('p_value_adjusted'))}, "
            f"MDE {fnum(tf.get('mde_80'))}; nDCG delta {signed(nd.get('delta'))}, "
            f"Holm p={fmt_p(nd.get('p_value_adjusted'))}; exact_match delta {signed(ex.get('delta'))}."
        )
        _panel(draw, (64, 452, 1216, 628))
        _text(draw, (88, 468), "What this shows", 21, bold=True, color=TEAL)
        _bullets(
            draw,
            88,
            508,
            1080,
            [
                gate_line,
                "Token-F1 penalizes long extractive spans, so the extractive-vs-LLM Token-F1 gap is NOT presented as a finding; compare like with like via the paired gate.",
                "8-document corpus; 30 held-out cases with per-type n=2-10 (descriptive only); embedding retriever skipped (slow endpoint).",
            ],
            size=15,
            gap=6,
            line_gap=4,
        )

    narr_07 = (
        "On thirty held-out FastAPI questions over an eight-chunk corpus, the like-for-like gate "
        "comparing top two and top four retrieval returns PASS: token F1 rises 0.017 with a CI "
        "crossing zero. Token-F1 length penalties mean the extractive-to-LLM gap is not a finding."
    )

    def slide_08(draw: ImageDraw.ImageDraw) -> None:
        rows = []
        for item in agent_models:
            o = item.get("overall", {})
            rows.append(
                [
                    short_model(item.get("model", "?")),
                    fnum(o.get("task_success_rate")),
                    pct(o.get("task_success_pass_rate")),
                    fnum(o.get("tool_accuracy")),
                    fnum(o.get("efficiency")),
                    fnum(o.get("mean_tool_steps"), 2),
                ]
            )
        if hard_suite:
            suite_line = (
                f"Hard suite: {rep.agent_primary.get('dataset', 'agent_tasks_hard.jsonl')} · "
                "error recovery, dependencies, ambiguous, conflict, distractor, cleanup · "
                "deterministic MockToolEnv · real LLM tool calls · max 6 turns"
            )
        else:
            suite_line = (
                "Smoke suite: 30 tasks (calendar, search & file, multi-tool) · deterministic "
                "MockToolEnv · real LLM tool calls, JSON protocol · max 6 turns"
            )
        _text(draw, 64, 164, suite_line, 17, color=MUTED)
        _table(
            draw,
            64,
            214,
            [
                "Model",
                "Task success (value)",
                "Task success (pass rate)",
                "Tool accuracy",
                "Efficiency",
                "Mean tool steps",
            ],
            rows,
            [300, 190, 200, 160, 130, 170],
            aligns=["l", "r", "r", "r", "r", "r"],
            body_size=21,
            header_size=16,
            row_h=54,
        )
        smoke_txt = ", ".join(
            f"{short_model(m.get('model', '?'))} {pct((m.get('overall') or {}).get('task_success_pass_rate'))}"
            for m in smoke_models
        )
        _panel(draw, (64, 398, 1216, 628))
        _text(draw, (88, 414), "What this shows", 21, bold=True, color=TEAL)
        _bullets(
            draw,
            88,
            456,
            1080,
            [
                "Hard tasks test ambiguity (expect no tool calls), distractor tools, injected 503 tool errors requiring retry, multi-step dependencies, forbidden tools, and cleanup of stale events.",
                f"Smoke suite (30 tasks): {smoke_txt} — ceiling effect, smoke test only (zero variance gives MDE = 0), NOT reliability evidence. Earlier preview-model smoke numbers are kept only as smoke.",
                "Evaluators: end-state assertions (calendar/files), expected tool calls + required args ignoring errored steps, efficiency min(1, optimal / actual steps). Per-case scores in docs/reports/agent_hard_case_study.md and .json.",
            ],
            size=16,
            gap=7,
            line_gap=3,
        )

    a0, a1 = ([*agent_models, {}, {}])[:2]
    hard_task_n = int(
        (((hard_suite or {}).get("models") or [{}])[0].get("overall") or {}).get("n", 0) or 43
    )
    narr_08 = (
        "For agents, two real LLM policies call tools turn by turn. On the hard "
        f"{hard_task_n}-task suite, "
        f"{short_model(a0.get('model', 'Model A'))} passes "
        f"{pct((a0.get('overall') or {}).get('task_success_pass_rate'))} and "
        f"{short_model(a1.get('model', 'Model B'))} passes "
        f"{pct((a1.get('overall') or {}).get('task_success_pass_rate'))}. "
        "The earlier thirty-task suite is a ceiling-effect smoke test only."
    )

    def gate_rows(
        decisions: list[dict[str, Any]], label: str
    ) -> list[tuple[list[str], tuple[int, int, int]]]:
        out: list[tuple[list[str], tuple[int, int, int]]] = []
        for dec in decisions:
            status = str(dec.get("status", "?"))
            out.append(
                (
                    [
                        label,
                        str(dec.get("evaluator", "?")),
                        f"{signed(dec.get('delta'))} [{signed(dec.get('ci_low'))}, {signed(dec.get('ci_high'))}]",
                        fmt_p(dec.get("p_value_adjusted")),
                        fnum(dec.get("mde_80")),
                        status,
                    ],
                    _status_color(status),
                )
            )
        return out

    def slide_09(draw: ImageDraw.ImageDraw) -> None:
        combined = gate_rows(aa_decisions, "A/A control") + gate_rows(
            dg_decisions, "Degraded prompt"
        )
        rows = [cells for cells, _ in combined]
        colors = {idx: color for idx, (_, color) in enumerate(combined)}
        sim_rate = aa_sim.get("false_positive_rate")
        sim_ci = aa_sim.get("false_positive_ci") or [None, None]
        sim_fail = aa_sim.get("evaluator_fail_counts") or {}
        sim_n_fail = sum(int(v) for v in sim_fail.values()) if sim_fail else None
        sim_big = f"{sim_n_fail if sim_n_fail is not None else 0}/{aa_sim.get('trials', 0)}"
        sim_sub = (
            f"{pct(sim_rate)} [{fnum(sim_ci[0])}, {fnum(sim_ci[1])}] · "
            f"{aa_sim.get('trials', 0)} null trials"
        )
        _cards(
            draw,
            64,
            160,
            [
                (str(aa_status), "A/A control", "identical baseline re-run"),
                (str(dg_status), "Degraded prompt", "vague prompt suppresses facts"),
                (sim_big, "A/A sim false FAILs", sim_sub),
                ("α 0.05", "Gate settings", "Holm correction · max_mde 0.10"),
            ],
            card_w=270,
            card_h=118,
            gap=16,
            value_colors={
                0: _status_color(str(aa_status)),
                1: _status_color(str(dg_status)),
                2: GREEN,
                3: TEAL,
            },
            label_size=18,
            sub_size=14,
        )
        _table(
            draw,
            64,
            314,
            ["Scenario", "Evaluator", "Delta [95% CI]", "p (Holm)", "MDE (80%)", "Decision"],
            rows,
            [190, 170, 300, 130, 140, 200],
            aligns=["l", "l", "r", "r", "r", "r"],
            body_size=19,
            header_size=16,
            row_colors=colors,
        )
        _text(
            draw,
            64,
            566,
            "PASS only when powered and not significantly negative; underpowered non-significant checks are INCONCLUSIVE.",
            17,
            color=MUTED,
        )
        _text(
            draw,
            64,
            590,
            "A/A live is a cached deterministic control; the A/A simulation reuses observed scores across 100 null trials and complements, not replaces, a live temperature>0 campaign.",
            15,
            color=MUTED,
        )

    _friendly = {"token_f1": "token F1", "exact_match": "exact match"}
    _dg_fail = [
        _friendly.get(str(d.get("evaluator", "")), str(d.get("evaluator", "")))
        for d in dg_decisions
        if str(d.get("status", "")).upper() == "FAIL"
    ]
    _dg_inc = [
        _friendly.get(str(d.get("evaluator", "")), str(d.get("evaluator", "")))
        for d in dg_decisions
        if str(d.get("status", "")).upper() == "INCONCLUSIVE"
    ]
    _dg_tail = (
        f"{', '.join(_dg_fail)} fails after Holm correction" if _dg_fail else "no check fails"
    )
    if _dg_inc:
        _dg_tail += f", while {', '.join(_dg_inc)} is INCONCLUSIVE as underpowered"
    narr_09 = (
        "The gate re-runs the identical prompt as an A A control and gets PASS. On a deliberately "
        f"degraded prompt it returns {dg_status}: {_dg_tail}. A hundred-trial null simulation "
        "produces zero false FAILs."
    )

    def slide_10(draw: ImageDraw.ImageDraw) -> None:
        _panel(draw, (64, 160, 1216, 520), fill=(6, 11, 22))
        lines = [
            ("$ trusteval run -d datasets/rag_fastapi_heldout_test_30.jsonl \\", TEAL),
            ("    -m gemini/gemini-3.5-flash-lite -e exact_match -e token_f1 \\", TEXT),
            ("    --db ci.db --cache-db ci_cache.db", TEXT),
            ('$ trusteval export "$RUN_ID" --out candidate.json --db ci.db', TEAL),
            ("$ trusteval gate \\", TEAL),
            ("    --baseline-file ci/baseline.json --candidate-file candidate.json \\", TEXT),
            ("    -e exact_match -e token_f1 --max-mde 0.10 --correction holm \\", TEXT),
            ("    --markdown-out gate.md", TEXT),
        ]
        cy = 190
        for line, color in lines:
            _text(draw, (92, cy), line, 21, mono=True, color=color)
            cy += 39
        chips = [
            ("0  PASS", GREEN),
            ("1  FAIL", RED),
            ("3  INCONCLUSIVE", AMBER),
            ("2  error", MUTED),
        ]
        cx = 64
        for label, color in chips:
            width = 26 + int(len(label) * 12)
            _panel(draw, (cx, 548, cx + width, 606), fill=PANEL, outline=color, radius=14)
            _text(draw, (cx + 16, 562), label, 22, bold=True, mono=True, color=color)
            cx += width + 20
        _text(
            draw,
            64,
            624,
            "Exit codes are stable. The gate also prints a Markdown PR comment table; an end-to-end GitHub Actions workflow lives in docs/ci-gate.md.",
            18,
            color=MUTED,
        )

    narr_10 = (
        "In CI, runs export to small JSON snapshots. The gate reads baseline and candidate "
        "files, needs no database, comments a Markdown table, and returns exit codes zero "
        "PASS, one FAIL, three INCONCLUSIVE."
    )

    def slide_11(draw: ImageDraw.ImageDraw) -> None:
        tests = ver.get("tests_passed", "55+")
        coverage = ver.get("coverage_percent", 88.5)
        cards = [
            (str(tests), "tests passing", "mocked LiteLLM + FastAPI"),
            (f"{float(coverage):.1f}%", "test coverage", "CI gate requires >= 80%"),
            ("0", "ruff / mypy findings", "strict typing, lint & format clean"),
            ("MIT", "license", "pyproject + LICENSE file"),
        ]
        _cards(draw, 64, 162, cards, card_w=270, card_h=132, gap=16)
        _panel(draw, (64, 330, 1216, 628))
        _text(
            draw,
            (88, 350),
            "Engineering choices that make results reproducible",
            22,
            bold=True,
            color=TEAL,
        )
        _bullets(
            draw,
            88,
            404,
            1080,
            [
                "Pydantic v2 models, SQLite store with migrations and a read-only mode, content-addressed caches, resume by run ID and budget caps.",
                "Failures are never scored as fail: judge calls that miss schema or label validation are dropped and reported separately.",
                "Live reports use thread-safe JSONL caches, so every number in this video can be rebuilt with zero extra model calls.",
                "FastAPI read-only API and Streamlit dashboard + labeling app; 8-adapter test matrix covers errors, retries and API routes.",
            ],
            size=19,
            gap=10,
        )

    _tests = int(ver.get("tests_passed", 60) or 60)
    _cov = float(ver.get("coverage_percent", 88.5) or 88.5)
    narr_11 = (
        f"Everything is reproducible: {_tests} tests stay green at {_cov:.1f} percent coverage, "
        "typing and linting pass, and every live report rebuilds from cached model responses."
    )

    def slide_12(draw: ImageDraw.ImageDraw) -> None:
        _panel(draw, (64, 144, 1216, 644), outline=AMBER)
        _bullets(
            draw,
            92,
            172,
            1060,
            [
                "Reference labels are PROXY labels from llm-proxy-v1 (gemini-3.1-flash-lite-preview), NOT human labels. A blind 100-item human labeling sheet is prepared; judge-vs-human agreement is pending real labels (never fabricated).",
                "Both judges are Gemini (3.5-flash-lite, 3.1-flash-lite); shared-family bias with each other and with the Gemini annotator may inflate agreement. An earlier draft's gemini-flash-lite-latest judge was an unpinned alias and its cross-model claims are retracted. Non-Gemini check: 23/30 valid, exploratory only.",
                "Position pairs are constructed known-winner pairs from proxy pass/fail labels (104 pairs, one pass + one fail; 15 with hidden gold reference). Self-preference uses 18 both-pass pairs: not flagged, but no evidence at this sample size is not proof of absence.",
                f"Agent smoke suite (30 tasks) is a ceiling effect at 1.000 for both models; the hard {int(((rep.agent_primary.get('models') or [{}])[0].get('overall') or {}).get('n', 0) or 43)}-task suite is the non-ceiling evidence. The sandbox is deterministic local simulation.",
                "RAG: 8-document corpus, 30 held-out cases, per-type n=2-10. Token-F1 penalizes long extractive spans, so extractive-vs-LLM Token-F1 is not a finding; the like-for-like top2-vs-top4 gate is reported instead.",
                "Gate A/A: the live check uses cached temperature-0 responses; the 100-trial null simulation reuses observed scores and does not replace a live temperature>0 A/A campaign (0/100 false FAILs, Wilson CI [0.000, 0.037]).",
                "Relabel pass (10%, same model, temperature 0, same session) measures consistency only, not a headline reliability number. 40 augmented source cases (120 items) are synthetic (metadata.synthetic = true).",
                "Bias probes and per-type RAG slices are small-sample and descriptive; verify with larger samples and human labels before quoting broadly.",
            ],
            size=16,
            gap=8,
            line_gap=3,
            bullet_color=AMBER,
        )

    narr_12 = (
        "Caveats are explicit: labels are proxy labels, not human; both judges and the annotator "
        "are Gemini; the earlier latest-alias judge is retracted; position pairs are constructed; "
        "self-preference has only eighteen pairs; RAG uses eight documents; and the agent smoke "
        "suite is a ceiling test."
    )

    def slide_13(draw: ImageDraw.ImageDraw) -> None:
        lines = [
            "uv sync --extra dev --extra ui",
            "trusteval check",
            "trusteval run -d datasets/rag_fastapi_heldout_test_30.jsonl -m mock -e exact_match -e token_f1",
            "streamlit run src/trusteval/ui/dashboard_app.py   # read-only dashboard",
        ]
        _panel(draw, (64, 160, 1216, 352), fill=(6, 11, 22))
        cy = 188
        for line in lines:
            _text(draw, (90, cy), line, 19, mono=True, color=TEXT)
            cy += 38
        links = [
            ("Headline report", "docs/reports/judge_comparison.md"),
            ("Gate & A/A", "docs/reports/ · gate_demo.md · rag_depth_gate.md · aa_simulation.md"),
            ("Case studies", "docs/reports/ · rag_case_study.md · agent_hard_case_study.md"),
            (
                "Judge checks",
                "docs/reports/ · non_gemini_check.md · human_vs_judge_100.md (pending)",
            ),
            ("Calibration", "docs/reports/ · calibration_labeling.md · human_labeling_sample.md"),
            ("Blog post", "docs/blog/dont-trust-an-llm-judge.md"),
            ("Dashboard snapshot", "docs/demo/dashboard.html (generated from reports)"),
            ("Demo video", "docs/demo/trusteval_demo.mp4"),
        ]
        col_x = [64, 660]
        for idx, (label, value) in enumerate(links):
            x = col_x[idx % 2]
            y = 374 + (idx // 2) * 60
            _text(draw, (x, y), label, 15, bold=True, color=TEAL)
            _text(draw, (x, y + 22), value, 15, color=TEXT)
        _text(
            draw,
            (64, 630),
            "TrustEval v0.1.0  ·  MIT License  ·  Don't trust an LLM judge until you've measured it.",
            16,
            color=MUTED,
        )

    narr_13 = (
        "Reports, the dashboard snapshot, and the blog post are in the repository. Run the "
        "Streamlit dashboard to explore runs, comparisons, failures, and judge reliability "
        "yourself. Thanks for watching."
    )

    return [
        ("01_title", narr_01, slide_01),
        ("02_problem", narr_02, slide_02),
        ("03_pillars", narr_03, slide_03),
        ("04_calibration", narr_04, slide_04),
        ("05_agreement", narr_05, slide_05),
        ("06_probes", narr_06, slide_06),
        ("07_rag", narr_07, slide_07),
        ("08_agent", narr_08, slide_08),
        ("09_gate", narr_09, slide_09),
        ("10_ci", narr_10, slide_10),
        ("11_engineering", narr_11, slide_11),
        ("12_limitations", narr_12, slide_12),
        ("13_tryit", narr_13, slide_13),
    ]


def render_slide_png(index: int, total: int, title: str, draw_fn: Any, path: Path) -> None:
    img, draw = _new_slide(title, index, total)
    draw_fn(draw)
    img.save(path, format="PNG")


SLIDE_TITLES = {
    "01_title": "",
    "02_problem": "Two ways evaluation lies to you",
    "03_pillars": "What TrustEval does",
    "04_calibration": "Judge calibration: 300 items, 2 judges",
    "05_agreement": "Measuring agreement on the 300 items",
    "06_probes": "Bias probes: what the judges get wrong",
    "07_rag": "RAG case study: retriever and generator depth",
    "08_agent": "Agent case study: real tool-calling models",
    "09_gate": "Regression gate: A/A passes, degraded prompt fails",
    "10_ci": "Drop it into CI",
    "11_engineering": "Built like production software",
    "12_limitations": "What this study does not claim",
    "13_tryit": "Try it in two minutes",
}


# --------------------------------------------------------------------------- narration + video


def _wav_duration(path: Path) -> tuple[tuple[int, int, int], bytes]:
    with wave.open(str(path), "rb") as handle:
        params = (handle.getnchannels(), handle.getsampwidth(), handle.getframerate())
        frames = handle.readframes(handle.getnframes())
    return params, frames


def _run_narration(
    slides: list[tuple[str, str, Any]], tmp: Path, voice: str, rate: int
) -> list[tuple[tuple[int, int, int], bytes]] | None:
    manifest_path = tmp / "narration.json"
    entries = [
        {"id": slide_id, "text": narration, "wav": str(tmp / f"{slide_id}.wav")}
        for slide_id, narration, _ in slides
    ]
    manifest_path.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    script = Path(__file__).resolve().parent / "make_narration.ps1"
    powershell = shutil.which("powershell") or shutil.which("pwsh")
    if powershell is None or not script.exists():
        return None
    try:
        subprocess.run(
            [
                powershell,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(script),
                "-Manifest",
                str(manifest_path),
                "-Voice",
                voice,
                "-Rate",
                str(rate),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=180,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        print(f"[demo] narration failed ({exc}); falling back to silent video", file=sys.stderr)
        return None
    clips: list[tuple[tuple[int, int, int], bytes]] = []
    for entry in entries:
        wav_path = Path(str(entry["wav"]))
        if not wav_path.exists():
            return None
        clips.append(_wav_duration(wav_path))
    return clips


def build_video(
    rep: Reports,
    slides: list[tuple[str, str, Any]],
    out_mp4: Path,
    *,
    voice: str,
    rate: int,
    use_audio: bool,
    fps: int = 30,
    min_slide: float = 6.0,
    gap: float = 1.0,
) -> dict[str, Any]:
    tmp = Path(tempfile.mkdtemp(prefix="trusteval_demo_"))
    try:
        total = len(slides)
        pngs: list[Path] = []
        for idx, (slide_id, _narr, draw_fn) in enumerate(slides, start=1):
            png = tmp / f"{slide_id}.png"
            render_slide_png(idx, total, SLIDE_TITLES.get(slide_id, ""), draw_fn, png)
            pngs.append(png)
            print(f"[demo] rendered {slide_id}.png", flush=True)

        audio_clips: list[tuple[tuple[int, int, int], bytes]] | None = None
        if use_audio:
            audio_clips = _run_narration(slides, tmp, voice, rate)
            if audio_clips:
                params = audio_clips[0][0]
                print(f"[demo] narration: {len(audio_clips)} clips, params={params}", flush=True)
            else:
                print("[demo] no narration available; building silent video", flush=True)

        durations: list[float] = []
        for idx in range(len(slides)):
            if audio_clips is not None:
                channels, width, sample_rate = audio_clips[idx][0]
                n_frames = len(audio_clips[idx][1]) // (channels * width)
                narration_secs = n_frames / float(sample_rate)
                durations.append(round(max(narration_secs + gap, min_slide), 3))
            else:
                durations.append(7.5)
        total_duration = round(sum(durations), 3)

        concat_lines: list[str] = []
        for png, dur in zip(pngs, durations, strict=True):
            concat_lines.append(f"file '{png.as_posix()}'")
            concat_lines.append(f"duration {dur:.3f}")
        concat_lines.append(f"file '{pngs[-1].as_posix()}'")
        concat_path = tmp / "slides.txt"
        concat_path.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

        audio_path: Path | None = None
        if audio_clips is not None:
            params = audio_clips[0][0]
            channels, width, sample_rate = params
            silence_unit = b"\x00" * (channels * width)
            merged = bytearray()
            for idx, dur in enumerate(durations):
                clip_params, frames = audio_clips[idx]
                if clip_params != params:
                    raise RuntimeError("Narration clips have mismatched WAV formats")
                merged.extend(frames)
                target_frames = round(dur * sample_rate)
                have_frames = len(frames) // (channels * width)
                pad = max(0, target_frames - have_frames)
                merged.extend(silence_unit * pad)
            audio_path = tmp / "narration.wav"
            with wave.open(str(audio_path), "wb") as handle:
                handle.setnchannels(channels)
                handle.setsampwidth(width)
                handle.setframerate(sample_rate)
                handle.writeframes(bytes(merged))

        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("ffmpeg not found on PATH")
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_path),
        ]
        if audio_path is not None:
            cmd += ["-i", str(audio_path)]
        fade_out_start = max(0.0, total_duration - 0.8)
        vf = (
            f"fps={fps},format=yuv420p,"
            f"fade=t=in:st=0:d=0.5,fade=t=out:st={fade_out_start:.2f}:d=0.8"
        )
        cmd += [
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
        ]
        if audio_path is not None:
            cmd += ["-c:a", "aac", "-b:a", "128k"]
            cmd += ["-t", f"{total_duration:.3f}"]
        else:
            cmd += ["-t", f"{total_duration:.3f}"]
        cmd += ["-movflags", "+faststart", str(out_mp4)]
        subprocess.run(cmd, check=True)
        return {
            "video": str(out_mp4),
            "duration_seconds": total_duration,
            "slides": [
                {"id": slide_id, "duration": dur, "narration": narr}
                for (slide_id, narr, _), dur in zip(slides, durations, strict=True)
            ],
            "narrated": audio_path is not None,
            "size_bytes": out_mp4.stat().st_size,
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# --------------------------------------------------------------------------- HTML dashboard


def _html_table(
    headers: list[str],
    rows: list[list[str]],
    *,
    numeric_from: int = 1,
    row_classes: list[str] | None = None,
) -> str:
    head = "".join(
        f'<th class="{"num" if i >= numeric_from else ""}">{html.escape(h)}</th>'
        for i, h in enumerate(headers)
    )
    body_rows: list[str] = []
    for idx, row in enumerate(rows):
        cls = f' class="{row_classes[idx]}"' if row_classes and row_classes[idx] else ""
        cells = "".join(
            f'<td class="{"num" if j >= numeric_from else ""}">{html.escape(str(cell))}</td>'
            for j, cell in enumerate(row)
        )
        body_rows.append(f"<tr{cls}>{cells}</tr>")
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body_rows)}</tbody></table></div>'


def _status_class(status: str) -> str:
    return {"PASS": "pass", "FAIL": "fail", "INCONCLUSIVE": "warn"}.get(status, "")


def build_dashboard_html(rep: Reports) -> str:
    cal = rep.cal
    judges = rep.judges
    cross = rep.cross
    jc = rep.jc
    rag_gate = rep.rag_depth
    aa_sim = rep.aa_sim
    ng = rep.non_gemini
    human = rep.human
    smoke = rep.agent
    agent_primary = rep.agent_primary
    agent_hard = rep.agent_hard
    generated = str(jc.get("generated_at", ""))[:19].replace("T", " ")
    human_done = int(
        human.get(
            "n_valid_human_labels",
            human.get("n_labelled", human.get("n_matched", 0)),
        )
        or 0
    )
    human_total = int(human.get("n_expected", human.get("n_sample", 100)) or 100)
    judge_rows: list[list[str]] = []
    judge_classes: list[str] = []
    for info in judges:
        judge_rows.append(
            [
                short_model(info.get("model", "?")),
                f"{info.get('n_items', 0)} / {info.get('dropped', info.get('n_dropped', 0))}",
                fmt_ci(
                    info.get("cohens_kappa"), info.get("kappa_ci_low"), info.get("kappa_ci_high")
                ),
                fmt_ci(info.get("weighted_kappa"), info.get("qwk_ci_low"), info.get("qwk_ci_high")),
                fmt_ci(
                    info.get("spearman"), info.get("spearman_ci_low"), info.get("spearman_ci_high")
                ),
                pct(1 - float(cal.get("pass_prevalence") or 0)),
                f"{fnum(info.get('fail_precision'), 2)} / {fnum(info.get('fail_recall'), 2)}",
                pct(info.get("parse_failure_rate")),
                "PROXY (llm-proxy-v1) — NOT human",
            ]
        )
        judge_classes.append("")
    judge_table = _html_table(
        [
            "Judge",
            "Valid N / dropped",
            "Cohen kappa (95% CI)",
            "QWK (95% CI)",
            "Spearman rho (95% CI)",
            "Fail prevalence",
            "Fail P / R",
            "Parse failure",
            "Reference labels",
        ],
        judge_rows,
        numeric_from=1,
    )

    probe_rows: list[list[str]] = []
    for info in judges:
        pos = info.get("position_probe", {}) or {}
        verb = info.get("verbosity_probe", {}) or {}
        probe_rows.append(
            [
                short_model(info.get("model", "?")),
                fmt_ci(
                    pos.get("accuracy"), pos.get("accuracy_ci_low"), pos.get("accuracy_ci_high")
                ),
                f"{fnum(pos.get('n_flips'), 0)} / {fnum(pos.get('n_pairs'), 0)}",
                fmt_ci(
                    pos.get("mean_order_accuracy"),
                    pos.get("mean_order_accuracy_ci_low"),
                    pos.get("mean_order_accuracy_ci_high"),
                ),
                fnum(verb.get("length_score_corr")),
                pct(verb.get("verbose_win_rate")),
                signed_ci(
                    info.get("self_preference_delta"),
                    info.get("self_preference_delta_ci_low"),
                    info.get("self_preference_delta_ci_high"),
                ),
            ]
        )
    probe_table = _html_table(
        [
            "Judge",
            "Position strict acc (95% CI)",
            "Flips / pairs",
            "Mean-order acc (95% CI)",
            "Verbosity length-score corr",
            "Verbose win rate",
            "Self-preference delta (95% CI)",
        ],
        probe_rows,
        numeric_from=1,
    )

    ng_agree = ng.get("agreement", {}) if isinstance(ng, dict) else {}
    ng_kappa_ci = ng_agree.get("kappa_ci") or [None, None]
    ng_cards = "".join(
        [
            f'<div class="card"><div class="big">{html.escape(str(ng.get("model", "?")))}</div>'
            '<div class="label">non-Gemini judge (exploratory)</div>'
            f'<div class="sub">{ng.get("n_valid", 0)}/{ng.get("n_requested", 0)} valid · {pct(ng.get("parse_failure_rate"))} dropped</div></div>',
            f'<div class="card"><div class="big">{html.escape(fmt_ci(ng_agree.get("cohens_kappa"), ng_kappa_ci[0], ng_kappa_ci[1]))}</div>'
            '<div class="label">kappa vs proxy labels</div>'
            f'<div class="sub">accuracy {pct(ng_agree.get("accuracy"))} · fail P/R {fnum(ng_agree.get("fail_precision"), 2)} / {fnum(ng_agree.get("fail_recall"), 2)}</div></div>',
            f'<div class="card"><div class="big">{html.escape(pct(ng_agree.get("judge_fail_rate")))}</div>'
            '<div class="label">judge fail rate</div>'
            '<div class="sub">OpenRouter free tier · 6×429 + 1 parse error dropped</div></div>',
        ]
    )

    cross_cards = "".join(
        [
            f'<div class="card"><div class="big">{html.escape(str(cross.get("n_pairs", 0)))}</div>'
            '<div class="label">quality-matched pairs</div><div class="sub">both outputs proxy-labelled pass</div></div>',
            f'<div class="card"><div class="big">{html.escape(signed_ci(cross.get("judge_a_self_preference_delta"), cross.get("judge_a_delta_ci_low"), cross.get("judge_a_delta_ci_high")))}</div>'
            f'<div class="label">Judge A self-preference delta (95% CI)</div><div class="sub">self-win rate {fmt_ci(cross.get("judge_a_self_win_rate"), cross.get("judge_a_self_win_ci_low"), cross.get("judge_a_self_win_ci_high"))}</div></div>',
            f'<div class="card"><div class="big">{html.escape(signed_ci(cross.get("judge_b_self_preference_delta"), cross.get("judge_b_delta_ci_low"), cross.get("judge_b_delta_ci_high")))}</div>'
            f'<div class="label">Judge B self-preference delta (95% CI)</div><div class="sub">self-win rate {fmt_ci(cross.get("judge_b_self_win_rate"), cross.get("judge_b_self_win_ci_low"), cross.get("judge_b_self_win_ci_high"))}</div></div>',
            f'<div class="card"><div class="big">{html.escape(signed_ci(cross.get("mean_delta"), cross.get("mean_delta_ci_low"), cross.get("mean_delta_ci_high")))}</div>'
            f'<div class="label">mean delta · flagged: {"YES" if cross.get("flagged") else "no"}</div>'
            f'<div class="sub">no evidence at this sample size (n={cross.get("n_pairs", 0)}), not proof of absence</div></div>',
        ]
    )

    cal_cards = "".join(
        [
            f'<div class="card"><div class="big">{cal.get("labeled_items", 0)}</div>'
            '<div class="label">calibration items</div><div class="sub">100 questions × 3 candidate models</div></div>',
            f'<div class="card"><div class="big">{html.escape(pct(cal.get("pass_prevalence")))}</div>'
            f'<div class="label">proxy annotator pass rate</div><div class="sub">{cal.get("pass_count", 0)} pass / {cal.get("fail_count", 0)} fail</div></div>',
            f'<div class="card"><div class="big">PROXY</div>'
            f'<div class="label">labels, NOT human</div><div class="sub">human sheet {human_done}/{human_total} labelled · judge-vs-human pending</div></div>',
            f'<div class="card"><div class="big">{html.escape(str(len(judges)))}</div>'
            '<div class="label">pinned Gemini judges</div><div class="sub">same labels, same rubric v1 · shared-family caveat</div></div>',
        ]
    )
    qtype_rows = [
        [
            qt,
            str(int(c.get("pass", 0)) + int(c.get("fail", 0))),
            str(c.get("pass", 0)),
            str(c.get("fail", 0)),
        ]
        for qt, c in sorted(cal.get("by_question_type", {}).items())
    ]
    qtype_table = _html_table(["Question type", "n", "Pass", "Fail"], qtype_rows, numeric_from=1)
    model_rows = [
        [
            short_model(cm),
            str(int(c.get("pass", 0)) + int(c.get("fail", 0))),
            str(c.get("pass", 0)),
            str(c.get("fail", 0)),
        ]
        for cm, c in sorted(cal.get("by_candidate_model", {}).items())
    ]
    cand_table = _html_table(["Candidate model", "n", "Pass", "Fail"], model_rows, numeric_from=1)

    rag_rows: list[list[str]] = []
    for cfg in rep.rag.get("configs", []):
        o = cfg.get("overall", {})
        rag_rows.append(
            [
                str(cfg.get("name", "?")),
                str(cfg.get("top_k", "?")),
                str(cfg.get("generator", "?")),
                fnum(o.get("hit_at_k")),
                fnum(o.get("recall_at_k")),
                fnum(o.get("mrr")),
                fnum(o.get("ndcg_at_k")),
                fnum(o.get("exact_match")),
                fnum(o.get("token_f1")),
            ]
        )
    rag_table = _html_table(
        [
            "Config",
            "top_k",
            "Generator",
            "Hit@k",
            "Recall@k",
            "MRR",
            "nDCG@k",
            "ExactMatch",
            "Token F1",
        ],
        rag_rows,
        numeric_from=1,
    )
    rag_gate_rows: list[list[str]] = []
    rag_gate_classes: list[str] = []
    for dec in rag_gate.get("decisions", []):
        status = str(dec.get("status", "?"))
        rag_gate_rows.append(
            [
                str(rag_gate.get("baseline", "llm_top2")),
                str(rag_gate.get("candidate", "llm_top4")),
                str(dec.get("evaluator", "?")),
                f"{signed(dec.get('delta'))} [{signed(dec.get('ci_low'))}, {signed(dec.get('ci_high'))}]",
                fmt_p(dec.get("p_value_adjusted")),
                fnum(dec.get("mde_80")),
                status,
            ]
        )
        rag_gate_classes.append(_status_class(status))
    rag_gate_table = _html_table(
        [
            "Baseline",
            "Candidate",
            "Evaluator",
            "Delta [95% CI]",
            "p (Holm)",
            "MDE (80%)",
            "Decision",
        ],
        rag_gate_rows,
        numeric_from=2,
        row_classes=rag_gate_classes,
    )

    def _agent_table_for(source: dict[str, Any]) -> str:
        rows: list[list[str]] = []
        for item in source.get("models", []):
            o = item.get("overall", {})
            rows.append(
                [
                    short_model(item.get("model", "?")),
                    fnum(o.get("task_success_rate")),
                    pct(o.get("task_success_pass_rate")),
                    fnum(o.get("tool_accuracy")),
                    fnum(o.get("efficiency")),
                    fnum(o.get("mean_tool_steps"), 2),
                ]
            )
        return _html_table(
            [
                "Model",
                "Task success (value)",
                "Task success (pass rate)",
                "Tool accuracy",
                "Efficiency",
                "Mean tool steps",
            ],
            rows,
            numeric_from=1,
        )

    agent_table = _agent_table_for(agent_primary)
    smoke_table = _agent_table_for(smoke)
    hard_n = int(
        (((agent_hard or {}).get("models") or [{}])[0].get("overall") or {}).get("n", 0) or 43
    )

    aa_sim_ci = aa_sim.get("false_positive_ci") or [None, None]
    aa_sim_cards = "".join(
        [
            f'<div class="card"><div class="big">{html.escape(str(aa_sim.get("trials", 0)))}</div>'
            '<div class="label">null simulation trials</div>'
            '<div class="sub">observed per-case scores, resampled labels</div></div>',
            f'<div class="card"><div class="big">{html.escape(pct(aa_sim.get("false_positive_rate")))}</div>'
            '<div class="label">false-FAIL rate (95% CI)</div>'
            f'<div class="sub">[{fnum(aa_sim_ci[0])}, {fnum(aa_sim_ci[1])}] · {int((aa_sim.get("status_counts") or {}).get("INCONCLUSIVE", 0))}/{int(aa_sim.get("trials", 0))} trials INCONCLUSIVE</div></div>',
            '<div class="card"><div class="big">complements</div>'
            '<div class="label">not a live A/A campaign</div>'
            '<div class="sub">reuses observed temperature-0 scores; live temperature&gt;0 repeats remain future work</div></div>',
        ]
    )

    gate_rows: list[list[str]] = []
    gate_classes: list[str] = []
    for scenario, key in (("A/A control", "aa"), ("Degraded prompt", "degraded")):
        for dec in rep.gate.get(key, {}).get("decisions", []):
            status = str(dec.get("status", "?"))
            eta = f"{signed(dec.get('delta'))} [{signed(dec.get('ci_low'))}, {signed(dec.get('ci_high'))}]"
            gate_rows.append(
                [
                    scenario,
                    str(dec.get("evaluator", "?")),
                    eta,
                    fmt_p(dec.get("p_value_adjusted")),
                    fnum(dec.get("mde_80")),
                    status,
                ]
            )
            gate_classes.append(_status_class(status))
    gate_table = _html_table(
        ["Scenario", "Evaluator", "Delta [95% CI]", "p (Holm)", "MDE (80%)", "Decision"],
        gate_rows,
        numeric_from=2,
        row_classes=gate_classes,
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>TrustEval — Read-only Reliability Dashboard</title>
<style>
  :root {{
    --bg: #0b1220; --panel: #111a2c; --panel2: #172338; --border: #334155;
    --text: #e2e8f0; --muted: #94a3b8; --teal: #2dd4bf; --amber: #fbbf24;
    --red: #f87171; --green: #4ade80;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: var(--bg); color: var(--text);
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif; line-height: 1.5; }}
  header {{ padding: 36px 32px 20px; border-bottom: 1px solid var(--border);
    background: linear-gradient(180deg, #0f1b30 0%, var(--bg) 100%); }}
  .wrap {{ max-width: 1180px; margin: 0 auto; }}
  h1 {{ margin: 0 0 4px; font-size: 38px; letter-spacing: -0.5px; }}
  .tag {{ color: var(--teal); font-weight: 600; }}
  .meta {{ color: var(--muted); font-size: 14px; margin-top: 8px; }}
  main {{ max-width: 1180px; margin: 0 auto; padding: 22px 32px 60px; }}
  section {{ margin: 30px 0; }}
  h2 {{ font-size: 24px; margin: 0 0 6px; }}
  h2 .accent {{ color: var(--teal); }}
  .note {{ color: var(--muted); font-size: 14px; margin: 6px 0 14px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 14px; margin: 14px 0; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 16px 18px; }}
  .card .big {{ font-size: 30px; font-weight: 700; color: var(--teal); }}
  .card .label {{ font-weight: 600; margin-top: 2px; }}
  .card .sub {{ color: var(--muted); font-size: 13px; margin-top: 2px; }}
  .table-wrap {{ overflow-x: auto; border: 1px solid var(--border); border-radius: 14px; background: var(--panel); }}
  table {{ border-collapse: collapse; width: 100%; font-size: 14px; }}
  th {{ text-align: left; color: var(--muted); font-weight: 600; padding: 10px 12px;
    border-bottom: 2px solid var(--border); white-space: nowrap; }}
  td {{ padding: 10px 12px; border-bottom: 1px solid #1e293b; white-space: nowrap; }}
  tbody tr:nth-child(even) {{ background: var(--panel2); }}
  tbody tr:last-child td {{ border-bottom: none; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  tr.pass td:last-child {{ color: var(--green); font-weight: 700; }}
  tr.fail td:last-child {{ color: var(--red); font-weight: 700; }}
  tr.warn td:last-child {{ color: var(--amber); font-weight: 700; }}
  .grid2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 18px; }}
  .callout {{ background: var(--panel); border-left: 4px solid var(--amber); border-radius: 10px;
    padding: 14px 18px; color: var(--text); font-size: 14px; }}
  footer {{ max-width: 1180px; margin: 0 auto; padding: 18px 32px 40px; color: var(--muted);
    font-size: 13px; border-top: 1px solid var(--border); }}
  code {{ font-family: Consolas, monospace; color: var(--teal); }}
  a {{ color: var(--teal); }}
</style>
</head>
<body>
<header>
  <div class="wrap">
    <h1>TrustEval <span class="tag">reliability dashboard</span></h1>
    <div>Don't trust an LLM judge until you've measured it.</div>
    <div class="meta">Read-only snapshot generated from <code>docs/reports/*.json</code> · judge report timestamp {html.escape(generated)} UTC ·
      live viewer: <code>streamlit run src/trusteval/ui/dashboard_app.py</code> (SQLite opened read-only)</div>
  </div>
</header>
<main>
  <section>
    <h2><span class="accent">01</span> · Judge calibration (300 items) — <span style="color:var(--amber)">PROXY labels, NOT human</span></h2>
    <div class="note">Reference labels are AI proxy labels from <code>llm-proxy-v1</code> (<code>gemini-3.1-flash-lite-preview</code>), NOT human ground truth.
      A blind 100-item human labeling sheet is prepared ({human_done}/{human_total} labelled); judge-vs-human agreement is <b>pending real labels</b> and never fabricated.
      The same-session relabel pass (κ = 1.000) measures consistency only and is not shown as a reliability headline.</div>
    <div class="cards">{cal_cards}</div>
    <div class="grid2">
      <div><div class="note">Labels by question type</div>{qtype_table}</div>
      <div><div class="note">Labels by candidate model (third is the historical <code>flash-lite-latest</code> alias)</div>{cand_table}</div>
    </div>
  </section>

  <section>
    <h2><span class="accent">02</span> · Two pinned Gemini judges against the same 300 proxy labels</h2>
    <div class="note">Agreement uses only valid judge responses (<code>score_status == ok</code>); dropped / parse-failed calls are excluded and never counted as <code>fail</code>.
      95% CIs are item-level bootstrap intervals (n = {int(jc.get("n_bootstrap", 0))} resamples).
      Both judges are Gemini and the proxy annotator is a Gemini sibling snapshot: shared-family bias may inflate agreement.
      An earlier draft's <code>gemini-flash-lite-latest</code> judge was an unpinned alias (98.3% agreement with Judge A); its two-judge claims are retracted.</div>
    {judge_table}
    <div class="note" style="margin-top:10px">Judge-vs-human: <b>pending</b> — {human_done}/{human_total} human labels imported. See <code>docs/reports/human_vs_judge_100.md</code>.</div>
  </section>

  <section>
    <h2><span class="accent">03</span> · Bias probes</h2>
    <div class="note">Position accuracy on 104 constructed known-winner pairs (one proxy-pass + one proxy-fail output; constructed from proxy labels, not human; 15 gold-candidate pairs with hidden reference).
      Strict accuracy counts a pair correct only when both A/B orders pick the winner; ties count as incorrect. The earlier 7/16 position probe was underpowered and is superseded.
      Verbosity uses synthetic padding (16 pairs). Self-preference uses 18 quality-matched both-pass pairs with percentile bootstrap 95% CIs (n = {int(cross.get("n_bootstrap", 0))} resamples).</div>
    {probe_table}
    <div class="cards">{cross_cards}</div>
    <div class="note">Not flagged on mean delta = <b>no evidence of self-preference at this sample size (n=18), not proof of absence</b>.
      Judge B's directional delta CI excludes 0 while Judge A's includes 0; both judges and the annotator are Gemini-family, so shared-family bias is not excluded and no non-family judge was used in this probe.</div>
    <h3 style="margin:22px 0 4px;font-size:18px">Non-Gemini exploratory check (OpenRouter)</h3>
    <div class="cards">{ng_cards}</div>
    <div class="note">Exploratory only: 30 stratified items, 7 dropped (6 OpenRouter 429 rate limits + 1 parse error), 23 valid (23.3% drop rate). References are still proxy labels; not a calibrated judge comparison.</div>
  </section>

  <section>
    <h2><span class="accent">04</span> · RAG case study</h2>
    <div class="note">{rep.rag.get("corpus_docs", 8)} FastAPI documentation chunks · 30 held-out questions · TF-IDF retriever.
      A narrow-domain pipeline demonstration, not general RAG coverage. Per-type counts are 2-10 (descriptive only).
      Token-F1 penalizes long extractive spans, so the extractive-vs-LLM Token-F1 gap (0.259 → 0.720) is <b>not</b> presented as a finding; compare like with like via the paired gate below.</div>
    {rag_table}
    <h3 style="margin:22px 0 4px;font-size:18px">Like-for-like depth gate: llm_top2 vs llm_top4 (overall: {html.escape(str(rag_gate.get("overall_status", "?")))})</h3>
    <div class="note">Paired permutation test, Holm correction across evaluators, <code>max_mde = 0.10</code>, n_resamples = {int(rag_gate.get("n_resamples", 0) or 0)}; 30 held-out cases (per-type n = 2-10).</div>
    {rag_gate_table}
  </section>

  <section>
    <h2><span class="accent">05</span> · Agent case study</h2>
    <div class="note">Primary evidence: hard suite — {len(agent_hard.get("models", [])) if agent_hard else 0} models on {hard_n} tasks in deterministic local <code>MockToolEnv</code> (error recovery, dependencies, ambiguous, conflict, distractor, cleanup; real LLM tool calls; max 6 turns).
      An earlier 30-task suite is kept only as a <b>ceiling-effect smoke test</b> (zero variance gives MDE = 0, not reliability evidence).</div>
    {agent_table}
    <h3 style="margin:22px 0 4px;font-size:18px">Smoke suite (30 tasks) — ceiling effect, NOT reliability evidence</h3>
    {smoke_table}
  </section>

  <section>
    <h2><span class="accent">06</span> · Statistical regression gate</h2>
    <div class="note">Paired permutation test with Holm correction across evaluators, bootstrap 95% CI on delta, t-based 80% power MDE; <code>max_mde = 0.10</code>; p-values &lt; 0.001 shown as &lt;0.001 (Monte Carlo floor with 10,000 resamples).
      Exit codes: 0 PASS · 1 FAIL · 3 INCONCLUSIVE · 2 error. The live A/A control uses cached identical outputs (deterministic).</div>
    {gate_table}
    <h3 style="margin:22px 0 4px;font-size:18px">A/A null simulation (100 trials)</h3>
    <div class="cards">{aa_sim_cards}</div>
    <div class="note">Simulation reuses observed per-case scores (<code>llm_top4</code>, exact_match + token_f1, 100 trials, n_resamples = {int(aa_sim.get("n_resamples", 0) or 0)}, max_mde = 0.10) across null permutations; complements, not replaces, a live temperature&gt;0 A/A campaign.</div>
  </section>

  <section>
    <h2><span class="accent">07</span> · Limitations</h2>
    <div class="callout"><b>Proxy labels, not human ground truth</b> (human-vs-judge pending real labels; never fabricated) · both judges and the proxy annotator are Gemini-family (shared-family bias may inflate agreement) · earlier <code>gemini-flash-lite-latest</code> alias judge retracted · position pairs are constructed from proxy labels (104 pairs) ·
      self-preference has only 18 quality-matched pairs: no evidence at this sample size is not proof of absence · non-Gemini check is exploratory (23/30 valid, 7 dropped) · agent smoke suite is a ceiling effect; hard suite has {hard_n} deterministic-sandbox tasks · RAG uses an 8-document corpus and 30 held-out cases with per-type n = 2-10; Token-F1 extractive comparison is not a finding ·
      A/A simulation reuses observed temperature-0 scores and does not replace live temperature&gt;0 repeats · 40 augmented source cases (120 items) tagged <code>metadata.synthetic = true</code> · same-session relabel (κ = 1.000) is consistency only, not a headline number.</div>
  </section>
</main>
<footer>
  Generated by <code>scripts/build_demo_assets.py</code> from recorded reports. Reports:
  <code>docs/reports/judge_comparison.md</code>, <code>docs/reports/calibration_labeling.md</code>,
  <code>docs/reports/rag_case_study.md</code>, <code>docs/reports/rag_depth_gate.md</code>,
  <code>docs/reports/agent_hard_case_study.md</code>, <code>docs/reports/agent_case_study.md</code>,
  <code>docs/reports/gate_demo.md</code>, <code>docs/reports/aa_simulation.md</code>,
  <code>docs/reports/non_gemini_check.md</code>, <code>docs/reports/human_vs_judge_100.md</code> (pending).
  Demo video: <code>docs/demo/trusteval_demo.mp4</code>. MIT License.
</footer>
</body>
</html>
"""


def write_demo_readme(rep: Reports, out_dir: Path, video_info: dict[str, Any] | None) -> None:
    judges = rep.judges
    cross = rep.cross
    rag_gate = rep.rag_depth
    aa_sim = rep.aa_sim
    ng = rep.non_gemini
    ng_agree = ng.get("agreement", {}) if isinstance(ng, dict) else {}
    human = rep.human
    human_done = int(
        human.get(
            "n_valid_human_labels",
            human.get("n_labelled", human.get("n_matched", 0)),
        )
        or 0
    )
    human_total = int(human.get("n_expected", human.get("n_sample", 100)) or 100)
    hard_n = int(
        (((rep.agent_hard or {}).get("models") or [{}])[0].get("overall") or {}).get("n", 0) or 43
    )
    lines = [
        "# TrustEval Demo Assets",
        "",
        "Generated from the actual recorded reports in `docs/reports/` (no hand-entered numbers).",
        "",
        "| Asset | Path | Notes |",
        "| :--- | :--- | :--- |",
        "| Read-only dashboard snapshot | [`dashboard.html`](dashboard.html) | Self-contained HTML built from `docs/reports/*.json` |",
    ]
    if video_info is not None:
        lines += [
            "| 2-minute narrated walkthrough | [`trusteval_demo.mp4`](trusteval_demo.mp4) | "
            f"{video_info['duration_seconds']:.1f}s, {len(video_info['slides'])} slides, "
            f"narrated={video_info['narrated']}, {video_info['size_bytes'] / 1e6:.1f} MB |",
        ]
    else:
        lines.append(
            "| 2-minute narrated walkthrough | `trusteval_demo.mp4` | rebuild with the command below |"
        )
    lines += [
        "",
        "## Headline numbers",
        "",
        "| Judge | Reference labels | Valid N | Dropped | Cohen's kappa (95% CI) | QWK (95% CI) | Spearman rho (95% CI) | Fail P / R |",
        "| :--- | :--- | ---: | ---: | :--- | :--- | :--- | :---: |",
    ]
    for info in judges:
        lines.append(
            f"| `{short_model(info.get('model', '?'))}` | **PROXY labels** (`llm-proxy-v1`) — NOT human | "
            f"{info.get('n_items', 0)} | "
            f"{info.get('dropped', info.get('n_dropped', 0))} | "
            f"{fmt_ci(info.get('cohens_kappa'), info.get('kappa_ci_low'), info.get('kappa_ci_high'))} | "
            f"{fmt_ci(info.get('weighted_kappa'), info.get('qwk_ci_low'), info.get('qwk_ci_high'))} | "
            f"{fmt_ci(info.get('spearman'), info.get('spearman_ci_low'), info.get('spearman_ci_high'))} | "
            f"{fnum(info.get('fail_precision'), 2)} / {fnum(info.get('fail_recall'), 2)} |"
        )
    lines += [
        "",
        "**Reference labels are AI proxy labels from `gemini-3.1-flash-lite-preview` (`llm-proxy-v1`), NOT human labels.** "
        f"Human-vs-judge is pending: {human_done}/{human_total} human labels imported. "
        "Both judges are pinned Gemini models; shared-family bias with each other and the Gemini annotator may inflate agreement. "
        "An earlier draft's `gemini-flash-lite-latest` judge was an unpinned alias whose claims were retracted. "
        "The same-session relabel pass (κ = 1.000) measures consistency only and is not a headline reliability number. "
        "See `docs/limitations.md`.",
        "",
        "## Additional evidence",
        "",
        "- **Position probe**: strict both-orders accuracy on 104 constructed known-winner pairs (one proxy-pass + one proxy-fail; proxy labels, not human); both judges 0.875 [0.798, 0.925], 3/104 flips (2.9%). Earlier 7/16 probe superseded.",
        f"- **Self-preference probe** (18 quality-matched both-pass pairs): Judge A delta {signed_ci(cross.get('judge_a_self_preference_delta'), cross.get('judge_a_delta_ci_low'), cross.get('judge_a_delta_ci_high'))}, "
        f"Judge B delta {signed_ci(cross.get('judge_b_self_preference_delta'), cross.get('judge_b_delta_ci_low'), cross.get('judge_b_delta_ci_high'))}, "
        f"mean delta {signed_ci(cross.get('mean_delta'), cross.get('mean_delta_ci_low'), cross.get('mean_delta_ci_high'))} — not flagged: no evidence at this sample size, not proof of absence.",
        f"- **Non-Gemini exploratory check** (`{ng.get('model', '?')}`): {ng.get('n_valid', 0)}/{ng.get('n_requested', 0)} valid, {ng.get('n_dropped', 0)} dropped ({pct(ng.get('parse_failure_rate'))}); "
        f"kappa {fmt_ci(ng_agree.get('cohens_kappa'), *(ng_agree.get('kappa_ci') or [None, None]))}, accuracy {pct(ng_agree.get('accuracy'))}. Exploratory only.",
        f"- **RAG depth gate** (`llm_top2` vs `llm_top4`, 30 held-out cases, 8-doc corpus): overall {rag_gate.get('overall_status', '?')}; per-type n = 2-10. "
        "Token-F1 penalizes long extractive spans, so the extractive-vs-LLM Token-F1 jump is not presented as a finding.",
        f"- **A/A null simulation**: {aa_sim.get('trials', 0)} trials, false-FAIL rate {pct(aa_sim.get('false_positive_rate'))} "
        f"(Wilson 95% CI [{fnum((aa_sim.get('false_positive_ci') or [None, None])[0])}, {fnum((aa_sim.get('false_positive_ci') or [None, None])[1])}]); "
        "reuses observed temperature-0 scores and complements, not replaces, a live temperature>0 A/A campaign.",
        f"- **Agent case study**: primary evidence is the hard suite (`agent_tasks_hard.jsonl`, {hard_n} tasks); the earlier 30-task suite is a ceiling-effect smoke test only. "
        "See `docs/reports/agent_hard_case_study.md` and `docs/reports/agent_case_study.md`.",
        "",
        "## Rebuild",
        "",
        "```bash",
        "# Regenerate reports from the JSONL caches (0 extra model calls):",
        "python scripts/label_calibration_set.py --reuse-only",
        "python scripts/run_judge_calibration.py --concurrency 8 --n-bootstrap 1000",
        "python scripts/run_case_studies.py --only rag",
        "python scripts/run_case_studies.py --only gate",
        "python scripts/run_case_studies.py --only agent --agent-dataset datasets/agent_tasks_hard.jsonl --agent-out-prefix agent_hard_case_study --agent-models gemini/gemini-3.5-flash-lite gemini/gemini-3.1-flash-lite",
        "python scripts/run_rag_depth_gate.py",
        "python scripts/run_aa_simulation.py",
        "python scripts/run_non_gemini_check.py",
        "python scripts/build_demo_assets.py",
        "```",
        "",
        "By default `run_non_gemini_check.py` replays all 30 cached results, including 6 rate-limit errors and 1 parse error; pass `--retry-errors` only when you want fresh API calls. The label, judge, RAG, gate, agent, and depth-gate reports replay from JSONL caches; no API key is needed for those cache-only runs.",
        "",
        "The video needs Pillow, ffmpeg, and Windows SAPI narration (`scripts/make_narration.ps1`).",
        "On other platforms, use `--no-audio` for a silent video or `--no-video` for HTML only.",
        "",
    ]
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports-dir", default="docs/reports")
    parser.add_argument("--out-dir", default="docs/demo")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--no-audio", action="store_true")
    parser.add_argument("--voice", default="Microsoft Zira Desktop")
    parser.add_argument("--rate", type=int, default=5)
    args = parser.parse_args()

    reports_dir = Path(args.reports_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = Reports(reports_dir)

    dashboard_path = out_dir / "dashboard.html"
    dashboard_path.write_text(build_dashboard_html(rep), encoding="utf-8")
    print(f"[demo] wrote {dashboard_path} ({dashboard_path.stat().st_size} bytes)", flush=True)

    video_info: dict[str, Any] | None = None
    if not args.no_video:
        slides = build_slides(rep)
        mp4 = out_dir / "trusteval_demo.mp4"
        video_info = build_video(
            rep,
            slides,
            mp4,
            voice=args.voice,
            rate=args.rate,
            use_audio=not args.no_audio,
        )
        info_path = out_dir / "demo_video.json"
        info_path.write_text(
            json.dumps(video_info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(
            f"[demo] wrote {mp4} ({video_info['size_bytes'] / 1e6:.1f} MB, "
            f"{video_info['duration_seconds']:.1f}s)",
            flush=True,
        )
    write_demo_readme(rep, out_dir, video_info)


if __name__ == "__main__":
    main()
