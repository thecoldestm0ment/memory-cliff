"""Report figures in a paper style (Korean labels): seven figures, each as PDF, SVG and PNG.

    python scripts/make_figures.py --work /root/memcliff-server/posthoc_b3 --out figures [--font PATH]

`--work` is the analysis folder: results/ (run1 and the post-hoc runs), the task folders
(tasks, tasks_rep2, ...), analysis/run1/ (summary.json, success_by_length.csv),
analysis/posthoc/ (analyze-posthoc) and analysis/verify/ (analyze-verify).

fig1_memory      (a) GPU memory by server context, f16-f16 vs q4_0-q4_0, one V100, four models
                 (results/<run>/memory/<combo>.jsonl); (b) document length that fits 12 GiB
fig2_registered  Llama 3.1 8B, registered run1: success by length per needle and KV setting
fig3_effects     every compression comparison: difference and 95 % slot-bootstrap interval
fig4_sentence    S1 success by length, f16 vs q4_0, four models (Gemma 12B: 3 replication sets)
fig5_similar     S7 success by length, f16 vs q4_0, and the f16 answers that were another
                 line's value (n_matched_distractor)
fig6_speed       answer and prompt speed by KV setting (run1 speed)
fig7_verifier    verifier: warning rate vs non-refusal wrong answers caught (analyze-verify);
                 its S1 / S7 split re-checks the test runs with memcliff.verify (descriptive)

Only numbers the analyses wrote are drawn, except the S1 / S7 split of fig7, which runs the
same checks as analyze-verify on the test runs. Nothing is re-tested. A missing input ends
with a message naming it (exit 2). Without a Hangul font (--font, or one of FONT_CANDIDATES)
the labels fall back to matplotlib's default font.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

LENGTHS = (2048, 4096, 8192, 16384, 32768, 65536, 98304, 129024)
LENGTH_LABELS = ("2K", "4K", "8K", "16K", "32K", "64K", "96K", "129K")
F16, Q4, Q8 = "f16-f16", "q4_0-q4_0", "q8_0-q8_0"
KONLY, VONLY, K8V4 = "q4_0-f16", "f16-q4_0", "q8_0-q4_0"
GPU_GIB, RESERVE_GIB = 12, 1.0
SERVER_MAX_CTX = 131072

# family in columns (Llama, Gemma), size in rows (larger first)
MODELS = (("C1", "Llama 3.1 8B"), ("C3", "Gemma 3 12B"), ("C5", "Llama 3.2 3B"), ("C4", "Gemma 3 4B"))
MEMORY_RUN = {"C1": "run1", "C3": "run1", "C5": "run_post3", "C4": "run_post3"}

# (run_id, job) of every task set a curve sums over
S1_SOURCES = {
    "C1": (("run1", "phase1"),),
    "C3": (("run_rep2", "phase12"), ("run_rep3", "phase19"), ("run_rep4", "phase20")),
    "C5": (("run_post3", "phase18"),),
    "C4": (("run_post3", "phase17"),),
}
S7_SOURCES = {
    "C1": (("run_post", "phase15"),),
    "C3": (("run_post", "phase16"),),
    "C5": (("run_post3", "phase18"),),
    "C4": (("run_post3", "phase17"),),
}
# q4_0-q4_0 - f16-f16 shown in each curve panel: (source, name), see read_stats
S1_STATS = {
    "C1": ("run1", "C1 q4_0-q4_0 vs f16-f16 [S1]"),
    "C3": ("posthoc", "gemma_q4_vs_f16_S1_rep_pooled"),
    "C5": ("posthoc", "llama3b_q4_vs_f16_S1"),
    "C4": ("posthoc", "gemma4b_q4_vs_f16_S1"),
}
S7_STATS = {
    "C1": ("posthoc", "llama_q4_vs_f16_S7"),
    "C3": ("posthoc", "gemma_q4_vs_f16_S7"),
    "C5": ("posthoc", "llama3b_q4_vs_f16_S7"),
    "C4": ("posthoc", "gemma4b_q4_vs_f16_S7"),
}
# fig3 rows: (group, ((label, (source, name)), ...)); every difference is setting - f16-f16
EFFECT_ROWS = (
    ("등록 실험 · Llama 3.1 8B", (
        ("4비트 · 문장·숫자·해시 (확증 H2)", ("confirmatory", "H2")),
        ("8비트 · 문장·숫자·해시", ("run1", "C1 q8_0-q8_0 vs f16-f16 [S1+S2+S3]")),
        ("K만 4비트 · 문장·숫자·해시", ("run1", "C1 q4_0-f16 vs f16-f16 [S1+S2+S3]")),
        ("V만 4비트 · 문장·숫자·해시", ("run1", "C1 f16-q4_0 vs f16-f16 [S1+S2+S3]")),
        ("4비트 · 실제 로그 IP", ("run1", "C1 q4_0-q4_0 vs f16-f16 [S6]")),
        ("4비트 · 해시 (8비트 가중치)", ("run1", "C2 q4_0-q4_0 vs f16-f16 [S3]")),
    )),
    ("등록 실험 · Gemma 3 12B (탐색)", (
        ("4비트 · 문장", ("run1", "C3 q4_0-q4_0 vs f16-f16 [S1]")),
        ("4비트 · 숫자", ("run1", "C3 q4_0-q4_0 vs f16-f16 [S2]")),
        ("4비트 · 해시", ("run1", "C3 q4_0-q4_0 vs f16-f16 [S3]")),
    )),
    ("사후 탐색 1·2차", (
        ("Gemma 12B 8비트 · 문장", ("posthoc", "gemma_q8_vs_f16_S1")),
        ("Gemma 12B K만 4비트 · 문장", ("posthoc", "gemma_konly_vs_f16_S1")),
        ("Gemma 12B V만 4비트 · 문장", ("posthoc", "gemma_vonly_vs_f16_S1")),
        ("Gemma 12B 4비트, 회전 끔 · 문장", ("posthoc", "gemma_q4_rotoff_vs_f16_S1")),
        ("Llama 8B 4비트, 회전 끔 · 문장·숫자·해시", ("posthoc", "llama_q4_rotoff_vs_f16_S1S2S3")),
        ("Gemma 12B 4비트 · 문장, 재확인 세트 1", ("posthoc", "gemma_q4_vs_f16_S1_rep2")),
        ("Llama 8B 4비트 · 비슷한 줄", ("posthoc", "llama_q4_vs_f16_S7")),
        ("Gemma 12B 4비트 · 비슷한 줄", ("posthoc", "gemma_q4_vs_f16_S7")),
    )),
    ("사후 탐색 3차", (
        ("Gemma 12B 4비트 · 문장, 재확인 3세트 합침", ("posthoc", "gemma_q4_vs_f16_S1_rep_pooled")),
        ("Gemma 4B 4비트 · 문장", ("posthoc", "gemma4b_q4_vs_f16_S1")),
        ("Gemma 4B 4비트 · 비슷한 줄", ("posthoc", "gemma4b_q4_vs_f16_S7")),
        ("Llama 3B 4비트 · 문장", ("posthoc", "llama3b_q4_vs_f16_S1")),
        ("Llama 3B 4비트 · 비슷한 줄", ("posthoc", "llama3b_q4_vs_f16_S7")),
    )),
)
# fig2 panels: (title, scenario, KV settings)
REGISTERED_PANELS = (
    ("문장 (S1)", "S1", (F16, Q8, Q4)),
    ("7자리 숫자 (S2)", "S2", (F16, Q8, Q4)),
    ("32자리 해시 (S3)", "S3", (F16, Q8, Q4)),
    ("길이 맞춘 구절 (S3c)", "S3c", (F16, Q8, Q4)),
    ("실제 로그 IP (S6)", "S6", (F16, Q4)),
    ("해시, K·V 나눠 압축 (S3)", "S3", (F16, KONLY, VONLY, K8V4)),
)
SPEED_COMBOS = (("C1", "Llama 3.1 8B\n(Q4_K_M)"), ("C2", "Llama 3.1 8B\n(Q8_0)"), ("C3", "Gemma 3 12B\n(Q4_K_M)"))
VERIFY_TEST_RUNS = (("run_post", "tasks"), ("run_rot", "tasks"), ("run_rep2", "tasks_rep2"))

FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/mnt/c/Windows/Fonts/malgun.ttf",
    "C:/Windows/Fonts/malgun.ttf",
    "/mnt/c/Windows/Fonts/NanumGothic.ttf",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
)

# dataviz reference palette, light mode, slots 1-6 in order (validated as adjacent pairs)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300")
INK, INK_2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE, SURFACE, WASH = "#e1e0d9", "#c3c2b7", "#ffffff", "#f0efec"
KV_STYLE = {
    F16: (BLUE, "o", "압축 없음 (f16)"),
    Q4: (ORANGE, "s", "4비트 (q4_0)"),
    Q8: (AQUA, "D", "8비트 (q8_0)"),
    KONLY: (YELLOW, "^", "K만 4비트"),
    VONLY: (MAGENTA, "v", "V만 4비트"),
    K8V4: (GREEN, "P", "K 8비트·V 4비트"),
}
WIDTH = 6.6          # inches: the text width of an A4 report
PANEL_LABEL = {"fontsize": 9.5, "fontweight": "bold", "color": INK}


class FigureInputError(ValueError):
    """An input the figures need is missing or malformed."""


# ---------------------------------------------------------------- inputs
def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        raise FigureInputError(f"{path} not found")
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _read_json(path: Path) -> dict:
    if not path.exists():
        raise FigureInputError(f"{path} not found")
    return json.loads(path.read_text(encoding="utf-8"))


def read_counts(posthoc_dir: Path) -> dict[tuple, dict[int, tuple[int, int, int]]]:
    """(run_id, job, combo, kv, scenario) -> {length: (k, n, n_matched_distractor)} from
    success_by_length.csv and success_by_length_batch3.csv."""
    counts: dict[tuple, dict[int, tuple[int, int, int]]] = {}
    for name in ("success_by_length.csv", "success_by_length_batch3.csv"):
        for r in _read_csv(posthoc_dir / name):
            key = (r["run_id"], r["job"], r["combo"], r["kv"], r["scenario"])
            counts.setdefault(key, {})[int(r["length"])] = (
                int(r["k"]), int(r["n"]), int(r["n_matched_distractor"] or 0))
    return counts


def pooled(counts: dict, sources: tuple, combo: str, kv: str, scenario: str
           ) -> dict[int, tuple[int, int, int]]:
    """Sum (k, n, matched) per length over the task sets in `sources`; every set must
    have every length of LENGTHS."""
    out = {length: (0, 0, 0) for length in LENGTHS}
    for run_id, job in sources:
        rows = counts.get((run_id, job, combo, kv, scenario))
        missing = [length for length in LENGTHS if rows is None or length not in rows]
        if missing:
            raise FigureInputError(f"no success rate for {run_id} {job} {combo} {kv} {scenario} "
                                   f"at length(s) {', '.join(map(str, missing))}")
        for length in LENGTHS:
            k, n, m = rows[length]
            a, b, c = out[length]
            out[length] = (a + k, b + n, c + m)
    return out


def read_run1_rates(path: Path) -> dict[tuple[str, str, str], dict[int, tuple[float, float, float]]]:
    """(combo, kv, scenario) -> {length: (rate, ci_low, ci_high)} from run1's
    success_by_length.csv (Wilson intervals)."""
    out: dict = {}
    for r in _read_csv(path):
        if r["rate"] in ("", "None"):
            continue
        out.setdefault((r["combo"], r["kv"], r["scenario"]), {})[int(r["length"])] = (
            float(r["rate"]), float(r["ci_low"]), float(r["ci_high"]))
    return out


def fit_lengths(run1: dict, posthoc: dict, gpu_gib: float = GPU_GIB,
                reserve_gib: float = RESERVE_GIB) -> dict[str, dict[str, int]]:
    """combo -> {kv: doc_length} at `gpu_gib`: C1 and C3 from run1's fit_lengths, C4 and C5
    from the post-hoc memory_curves (run_post3)."""
    rows = [r for r in run1.get("fit_lengths", []) if r["combo"] in ("C1", "C3")]
    rows += [r for r in posthoc.get("memory_curves", {}).get("fit_lengths", [])
             if r["combo"] in ("C4", "C5") and r.get("run_id") == "run_post3"]
    out: dict[str, dict[str, int]] = {}
    for r in rows:
        if r["gpu_gib"] == gpu_gib and r["reserve_gib"] == reserve_gib and r["kv"] in (F16, Q4):
            out.setdefault(r["combo"], {})[r["kv"]] = int(r["doc_length"])
    for combo, _ in MODELS:
        for kv in (F16, Q4):
            if kv not in out.get(combo, {}):
                raise FigureInputError(f"no {gpu_gib} GiB fit length for {combo} {kv}")
    return out


def read_memory(results_dir: Path) -> dict[str, dict[str, list[tuple[int, float | None]]]]:
    """combo -> {kv: [(ctx, used GiB or None for out of memory)]} of the f16-f16 and
    q4_0-q4_0 memory curves (used = peak_mib - idle_mib; the last record of a point wins)."""
    out = {}
    for combo, run_id in MEMORY_RUN.items():
        path = results_dir / run_id / "memory" / f"{combo}.jsonl"
        if not path.exists():
            raise FigureInputError(f"{path} not found")
        points: dict[tuple[str, int], float | None] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("kv") not in (F16, Q4):
                continue
            key = (r["kv"], int(r["ctx"]))
            if r.get("status") == "ok" and r.get("long_status", "ok") == "ok":
                points[key] = (r["peak_mib"] - r["idle_mib"]) / 1024
            elif r.get("status") == "oom":
                points[key] = None
        curves = {F16: [], Q4: []}
        for (kv, ctx), used in sorted(points.items(), key=lambda p: p[0][1]):
            curves[kv].append((ctx, used))
        if not curves[F16] or not curves[Q4]:
            raise FigureInputError(f"{path}: no f16-f16 or q4_0-q4_0 point")
        out[combo] = curves
    return out


def read_stats(run1: dict, posthoc_dir: Path) -> dict[tuple[str, str], tuple]:
    """(source, name) -> (diff, ci_low, ci_high, corrected p or None). Sources: "confirmatory"
    (run1 confirmatory tests, Holm p), "run1" (exploratory tests, uncorrected: None),
    "posthoc" (comparisons*.csv, holm_p; secondary comparisons have none)."""
    out = {}
    for t in run1.get("confirmatory", {}).get("tests", []):
        out[("confirmatory", t["name"])] = (t["diff"], t["diff_ci_low"], t["diff_ci_high"],
                                            t.get("p_holm"))
    for t in run1.get("exploratory_tests", []):
        out[("run1", t["name"])] = (t["diff"], t["diff_ci_low"], t["diff_ci_high"], None)
    for name in ("comparisons.csv", "comparisons_batch3.csv"):
        for r in _read_csv(posthoc_dir / name):
            if r["status"] == "ok":
                holm = r.get("holm_p", "")
                out[("posthoc", r["id"])] = (float(r["diff"]), float(r["diff_ci_low"]),
                                             float(r["diff_ci_high"]),
                                             float(holm) if holm not in ("", "-", "None") else None)
    needed = list(S1_STATS.values()) + list(S7_STATS.values()) + [
        key for _, rows in EFFECT_ROWS for _, key in rows]
    for key in needed:
        if key not in out:
            raise FigureInputError(f"no comparison {key[1]} ({key[0]})")
    return out


def read_speed(run1: dict) -> dict[tuple[str, str], tuple[float, float]]:
    """(combo, kv) -> (predicted tok/s, prompt tok/s) from run1's speed table."""
    out = {(r["combo"], r["kv"]): (r["predicted_per_second"], r["prompt_per_second"])
           for r in run1.get("speed", {}).get("overall", [])}
    for combo, _ in SPEED_COMBOS:
        for kv in (F16, Q4):
            if (combo, kv) not in out:
                raise FigureInputError(f"no run1 speed for {combo} {kv}")
    return out


def read_verify_points(verify_dir: Path) -> dict[str, dict]:
    """The pre-registered verifier groups of analyze-verify's metrics.csv (primary rows):
    "test_all", "test_C1", "test_C3", "reference_all" -> {warn, warn_ci, recall, recall_ci,
    n_target, n_caught}."""
    want = {("test", "all"): "test_all", ("test", "llama31-8b-q4km"): "test_C1",
            ("test", "gemma3-12b-q4km"): "test_C3", ("reference", "all"): "reference_all"}
    out = {}
    for r in _read_csv(verify_dir / "metrics.csv"):
        key = want.get((r["data"], r["group"]))
        if key and r["role"] == "primary" and r["group_by"] in ("all", "model"):
            f = lambda c: float(r[c])  # noqa: E731
            out[key] = {"warn": f("warn_rate"), "warn_ci": (f("warn_rate_lo"), f("warn_rate_hi")),
                        "recall": f("recall"), "recall_ci": (f("recall_lo"), f("recall_hi")),
                        "n_target": int(r["n_target"]), "n_caught": int(r["n_caught"])}
    for key in want.values():
        if key not in out:
            raise FigureInputError(f"{verify_dir / 'metrics.csv'}: no {key} row")
    return out


def verifier_by_scenario(work: Path) -> dict[str, dict]:
    """Descriptive: the verifier metrics of the test runs split into S1 and S7, from the same
    checks as analyze-verify (memcliff.verify). Needs the repository on the Python path."""
    import pandas as pd
    from memcliff import verify

    table = verify.load_reliable_table()
    parts = []
    for run_id, tasks_dir in VERIFY_TEST_RUNS:
        info, checked = verify._read_run(work / "results", work, run_id, tasks_dir, table)
        if checked is None:
            raise FigureInputError(f"verifier: {run_id}: {info['detail']}")
        parts.append(checked)
    checked = pd.concat(parts, ignore_index=True)
    out = {}
    for scenario in ("S1", "S7"):
        m = verify.group_metrics(checked[checked["scenario"] == scenario])
        out[scenario] = {"warn": m["warn_rate"], "warn_ci": tuple(m["warn_rate_ci"]),
                         "recall": m["recall"], "recall_ci": tuple(m["recall_ci"]),
                         "n_target": m["n_target"], "n_caught": m["n_caught"]}
    return out


# ---------------------------------------------------------------- style
def pp(x: float) -> str:
    """A rate difference in %p with an en dash for the minus (Malgun Gothic has no U+2212)."""
    v = round(x * 100, 1)
    if v == 0:
        return "0.0"
    return f"{'+' if v > 0 else '–'}{abs(v):.1f}"


def k_label(tokens: int) -> str:
    """Thousands, as the reports write them: 47104 -> '47K', 129024 -> '129K'."""
    return f"{round(tokens / 1000)}K"


def setup_style(font: str | None) -> str | None:
    """Register a Hangul font (the given path, else the first FONT_CANDIDATES that exists)
    and set the paper rcParams. Returns the font file used, or None."""
    path = font or next((p for p in FONT_CANDIDATES if Path(p).exists()), None)
    if path:
        font_manager.fontManager.addfont(path)
        bold = Path(path).with_name(Path(path).stem + "bd" + Path(path).suffix)
        if bold.exists():                      # malgun.ttf -> malgunbd.ttf
            font_manager.fontManager.addfont(str(bold))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=path).get_name()
    else:
        print("warning: no Hangul font found; pass --font", file=sys.stderr)
    plt.rcParams.update({
        "axes.unicode_minus": False, "svg.fonttype": "path", "pdf.fonttype": 42,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7.2,
        "axes.edgecolor": BASELINE, "axes.linewidth": 0.6, "axes.labelcolor": INK_2,
        "text.color": INK, "xtick.color": BASELINE, "ytick.color": BASELINE,
        "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
        "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "lines.linewidth": 1.3, "lines.markersize": 3.6,
        "legend.frameon": False, "legend.handlelength": 1.8,
    })
    return path


def _axes(ax, grid: str = "y") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def _panel(ax, letter: str, title: str = "", x: float = -0.02, y: float = 1.04) -> None:
    ax.text(x, y, f"({letter})", transform=ax.transAxes, ha="right", va="bottom", **PANEL_LABEL)
    if title:
        ax.text(0.0, y, title, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=8, fontweight="bold", color=INK)


def _kv_handles(kvs, line: bool = True) -> list:
    return [Line2D([], [], color=KV_STYLE[kv][0], marker=KV_STYLE[kv][1], lw=1.3 if line else 0,
                   ms=4, mec=SURFACE, mew=0.6, label=KV_STYLE[kv][2]) for kv in kvs]


def _length_axis(ax, bottom: bool) -> None:
    ax.set_xticks(range(len(LENGTHS)))
    ax.set_xticklabels(LENGTH_LABELS if bottom else [], fontsize=6.6)
    ax.set_xlim(-0.4, len(LENGTHS) - 0.6)


def _save(fig, stem: Path) -> list[Path]:
    paths = [stem.with_suffix(s) for s in (".pdf", ".svg", ".png")]
    fig.savefig(paths[0])
    fig.savefig(paths[1])
    fig.savefig(paths[2], dpi=300)
    plt.close(fig)
    return paths


# ---------------------------------------------------------------- figures
def figure_memory(memory: dict, fits: dict, stem: Path) -> list[Path]:
    """(a) used GPU memory by server context, f16 vs q4 per model; (b) 12 GiB fit lengths."""
    fig = plt.figure(figsize=(WIDTH, 5.0))
    top = fig.add_gridspec(1, 4, wspace=0.16, left=0.085, right=0.985, top=0.87, bottom=0.6)
    low = fig.add_gridspec(1, 1, left=0.19, right=0.84, top=0.4, bottom=0.09)
    limit = GPU_GIB - RESERVE_GIB
    for i, (combo, name) in enumerate(MODELS):
        ax = fig.add_subplot(top[0, i])
        ax.axhline(limit, color=MUTED, lw=0.6, zorder=1)
        for kv in (F16, Q4):
            color, marker, _ = KV_STYLE[kv]
            pts = [(c / 1000, u) for c, u in memory[combo][kv] if u is not None]
            ax.plot(*zip(*pts), color=color, marker=marker, mec=SURFACE, mew=0.5, zorder=3)
            for c, u in memory[combo][kv]:
                if u is None:
                    ax.plot(c / 1000, 16.0, marker="x", color=color, ms=4, mew=1.1, zorder=4,
                            clip_on=False)
        ax.set_xlim(0, 136)
        ax.set_ylim(0, 16)
        ax.set_xticks((0, 64, 128))
        ax.set_xticklabels(("0", "64K", "128K"), fontsize=6.4)
        ax.set_yticks((0, 4, 8, 12, 16))
        if i:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("GPU 메모리 (GiB)")
        if combo == "C4":                      # the empty upper area of the Gemma 4B panel
            ax.text(3, limit + 0.4, "12 GB 한도 (여유 1 GiB)", fontsize=6.2, color=MUTED,
                    va="bottom")
        ax.set_title(name, fontsize=7.6, color=INK, pad=3)
        _axes(ax)
        if i == 0:
            _panel(ax, "a", x=-0.2)
    fig.text(0.535, 0.535, "서버 최대 길이 (토큰)", ha="center", fontsize=7.5, color=INK_2)
    handles = _kv_handles((F16, Q4)) + [Line2D([], [], color=INK_2, marker="x", lw=0, ms=4,
                                               label="메모리 부족 (그 길이로 서버가 안 켜짐)")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.995), ncol=3,
               columnspacing=1.6)

    ax = fig.add_subplot(low[0, 0])
    cap = LENGTHS[-1]
    ax.axvline(cap, color=BASELINE, lw=0.6, zorder=1)
    ax.annotate("실험한 최대 길이 129K", (cap, 1.0), xycoords=("data", "axes fraction"),
                xytext=(0, 2), textcoords="offset points", ha="center", va="bottom",
                fontsize=6.4, color=MUTED, annotation_clip=False)
    for i, (combo, name) in enumerate(MODELS):
        y = len(MODELS) - 1 - i
        f, q = fits[combo][F16], fits[combo][Q4]
        both = f >= cap and q >= cap
        yf, yq = (y + 0.13, y - 0.13) if both else (y, y)
        ax.plot([f, q], [yf, yq], color=BASELINE, lw=1.6, solid_capstyle="round", zorder=2)
        for x, yy, kv in ((f, yf, F16), (q, yq, Q4)):
            color, marker, _ = KV_STYLE[kv]
            ax.plot(x, yy, marker=marker, ms=5.5, color=color, mec=SURFACE, mew=0.9, zorder=3)
        if not both:
            ax.text(f, y - 0.3, k_label(f), ha="center", va="top", fontsize=6.4, color=INK_2)
        ratio = "압축 없이도 들어감" if both else f"{q / f:.1f}배" + (" 이상" if q >= cap else "")
        ax.text(cap + 3500, y, ratio, ha="left", va="center", fontsize=7.2, clip_on=False,
                color=INK_2 if both else INK, fontweight="normal" if both else "bold")
    ax.set_yticks(range(len(MODELS)))
    ax.set_yticklabels([name for _, name in reversed(MODELS)], fontsize=7.4, color=INK)
    ax.set_ylim(-0.6, len(MODELS) - 0.45)
    ax.set_xlim(0, cap * 1.02)
    ax.set_xticks((0, 32000, 64000, 96000, 128000))
    ax.set_xticklabels(("0", "32K", "64K", "96K", "128K"))
    ax.set_xlabel("12 GB GPU에 들어가는 문서 길이 (토큰)")
    ax.tick_params(axis="y", length=0)
    _axes(ax, grid="x")
    ax.spines["left"].set_visible(False)
    _panel(ax, "b", x=-0.22)
    return _save(fig, stem)


def figure_registered(rates: dict, stem: Path) -> list[Path]:
    """Llama 3.1 8B (run1): success by length, one panel per needle; KV settings dodged."""
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.3), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.83, bottom=0.11, hspace=0.42, wspace=0.08)
    letters = "abcdef"
    for idx, (ax, (title, scenario, kvs)) in enumerate(zip(axes.flat, REGISTERED_PANELS)):
        width = 0.11 * (len(kvs) - 1)
        for j, kv in enumerate(kvs):
            curve = rates.get(("C1", kv, scenario))
            if not curve or any(length not in curve for length in LENGTHS):
                raise FigureInputError(f"no run1 success rate for C1 {kv} {scenario}")
            color, marker, _ = KV_STYLE[kv]
            dx = -width / 2 + 0.11 * j
            xs = [i + dx for i in range(len(LENGTHS))]
            ax.plot(xs, [curve[length][0] * 100 for length in LENGTHS], color=color,
                    marker=marker, mec=SURFACE, mew=0.5, lw=1.1, zorder=3)
        ax.set_ylim(50, 102)
        ax.set_yticks((50, 60, 70, 80, 90, 100))
        _length_axis(ax, bottom=idx >= 3)
        _axes(ax)
        _panel(ax, letters[idx], title)
        if idx % 3 == 0:
            ax.set_ylabel("정답률 (%)")
    for ax in axes[1]:
        ax.set_xlabel("문서 길이 (토큰)")
    fig.legend(handles=_kv_handles((F16, Q8, Q4, KONLY, VONLY, K8V4)), loc="upper center",
               bbox_to_anchor=(0.53, 0.995), ncol=6, columnspacing=1.2, handletextpad=0.4)
    return _save(fig, stem)


def figure_effects(stats: dict, stem: Path) -> list[Path]:
    """Forest plot: every compression comparison (setting - f16), grouped by analysis."""
    rows = []                       # (y, label, stats or None for a group header)
    for group, items in EFFECT_ROWS:
        rows.append((group, None))
        rows += [(label, stats[key]) for label, key in items]
    n = len(rows)
    fig, ax = plt.subplots(figsize=(WIDTH, 0.2 * n + 0.9))
    fig.subplots_adjust(left=0.39, right=0.78, top=0.92, bottom=0.07)
    ax.axvline(0, color=INK_2, lw=0.7, zorder=1)
    for i, (label, s) in enumerate(rows):
        y = n - 1 - i
        if s is None:
            ax.text(-0.66, y, label, transform=ax.get_yaxis_transform(), ha="left",
                    va="center", fontsize=7.4, fontweight="bold", color=INK)
            continue
        d, lo, hi, corrected = s
        sig = corrected is not None and corrected < 0.05
        ax.plot([lo * 100, hi * 100], [y, y], color=BLUE if sig else INK_2, lw=1.1,
                solid_capstyle="round", zorder=2)
        ax.plot(d * 100, y, marker="o", ms=4.6, mec=BLUE if sig else INK_2, mew=1.0,
                color=BLUE if sig else SURFACE, zorder=3)
        ax.text(-0.63, y, label, transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=7, color=INK_2)
        note = f"{pp(d)} [{pp(lo)}, {pp(hi)}]"
        if corrected is not None:
            note += f"   Holm p={corrected:.3f}" if corrected < 0.1 else ""
        ax.text(1.02, y, note, transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=6.6, color=INK if sig else INK_2, fontweight="bold" if sig else "normal")
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_yticks([])
    ax.set_xlim(-11.5, 4.5)
    ax.set_xticks((-10, -8, -6, -4, -2, 0, 2, 4))
    ax.set_xlabel("압축 설정 – 압축 없음, 정답률 차이 (%p)")
    ax.text(1.02, n - 0.3, "차이 [95% 구간]", transform=ax.get_yaxis_transform(), ha="left",
            va="bottom", fontsize=6.6, color=MUTED)
    _axes(ax, grid="x")
    ax.spines["left"].set_visible(False)
    handles = [Line2D([], [], color=BLUE, marker="o", ms=4.6, lw=1.1, label="보정 후 유의 (Holm p < 0.05)"),
               Line2D([], [], color=INK_2, marker="o", ms=4.6, mfc=SURFACE, lw=1.1,
                      label="유의하지 않음 또는 보정 없음")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.03, 0.998), ncol=2,
               columnspacing=1.6, handletextpad=0.5)
    return _save(fig, stem)


def figure_curves(curves: dict, stats: dict, notes: dict, stem: Path, distractor: bool
                  ) -> list[Path]:
    """2x2 small multiples: success by length, f16 vs q4; with `distractor`, grey bars for
    the share of f16 answers that were another line's value."""
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.1), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.83, bottom=0.1, hspace=0.55, wspace=0.08)
    x = range(len(LENGTHS))
    for idx, (ax, (combo, name)) in enumerate(zip(axes.flat, MODELS)):
        if distractor:
            k_n_m = curves[combo][F16]
            ax.bar(x, [m / n * 100 for _, n, m in (k_n_m[length] for length in LENGTHS)],
                   width=0.5, color=MUTED, alpha=0.3, lw=0, zorder=1)
        for kv in (F16, Q4):
            color, marker, _ = KV_STYLE[kv]
            ys = [k / n * 100 for k, n, _ in (curves[combo][kv][length] for length in LENGTHS)]
            ax.plot(x, ys, color=color, marker=marker, ms=4, mec=SURFACE, mew=0.6, zorder=3)
        (d, lo, hi, corrected) = stats[combo]
        sig = corrected is not None and corrected < 0.05
        ax.text(0.99, 1.15, notes[combo], transform=ax.transAxes, ha="right", va="bottom",
                fontsize=6.4, color=MUTED)
        ax.text(0.0, 1.03,
                f"4비트 – 압축 없음 {pp(d)}%p [{pp(lo)}, {pp(hi)}]" + ("  (보정 후 유의)" if sig else ""),
                transform=ax.transAxes, fontsize=6.6, va="bottom",
                color=BLUE if sig else INK_2, fontweight="bold" if sig else "normal")
        ax.set_ylim(0, 103)
        ax.set_yticks((0, 25, 50, 75, 100))
        _length_axis(ax, bottom=idx >= 2)
        _axes(ax)
        _panel(ax, "abcd"[idx], name, y=1.15)
        if idx % 2 == 0:
            ax.set_ylabel("정답률 (%)")
    for ax in axes[1]:
        ax.set_xlabel("문서 길이 (토큰)")
    handles = _kv_handles((F16, Q4))
    if distractor:
        handles.append(Patch(color=MUTED, alpha=0.3, lw=0, label="다른 줄의 값으로 답함 (압축 없음)"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.995),
               ncol=len(handles), columnspacing=1.6, handletextpad=0.4)
    return _save(fig, stem)


def figure_speed(speed: dict, stem: Path) -> list[Path]:
    """(a) answer (decode) and (b) prompt (prefill) speed, grouped by model, f16/q8/q4."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.5))
    fig.subplots_adjust(left=0.08, right=0.99, top=0.8, bottom=0.2, wspace=0.25)
    kvs = (F16, Q8, Q4)
    width = 0.24
    for ax, (letter, title, idx, unit) in zip(axes, (
            ("a", "답 생성 속도", 0, "tok/s"), ("b", "문서 읽기 속도", 1, "tok/s"))):
        for g, (combo, _) in enumerate(SPEED_COMBOS):
            base = speed[(combo, F16)][idx]
            for j, kv in enumerate(kvs):
                if (combo, kv) not in speed:
                    continue
                v = speed[(combo, kv)][idx]
                xpos = g + (j - 1) * width
                ax.bar(xpos, v, width=width * 0.9, color=KV_STYLE[kv][0], lw=0, zorder=2)
                if kv != F16 and idx == 0:
                    ax.text(xpos, v, f"{(v / base - 1) * 100:+.0f}%".replace("-", "–"),
                            ha="center", va="bottom", fontsize=6.3, color=INK_2)
        ax.set_xticks(range(len(SPEED_COMBOS)))
        ax.set_xticklabels([label for _, label in SPEED_COMBOS], fontsize=6.6)
        ax.tick_params(axis="x", length=0)
        ax.set_ylabel(unit)
        _axes(ax)
        _panel(ax, letter, title, x=-0.1)
    fig.legend(handles=[Patch(color=KV_STYLE[kv][0], label=KV_STYLE[kv][2]) for kv in kvs],
               loc="upper center", bbox_to_anchor=(0.53, 1.0), ncol=3, columnspacing=1.6)
    return _save(fig, stem)


def figure_verifier(points: dict, scenarios: dict, stem: Path) -> list[Path]:
    """Warning rate vs non-refusal wrong answers caught, with the pre-registered target
    region (recall >= 50 % at warnings <= 20 %)."""
    fig, ax = plt.subplots(figsize=(WIDTH * 0.62, 3.0))
    fig.subplots_adjust(left=0.14, right=0.97, top=0.9, bottom=0.15)
    ax.add_patch(Rectangle((0, 50), 20, 50, color=WASH, lw=0, zorder=0))
    ax.text(1, 98, "미리 정한 '도움이 된다' 영역\n(경고 20% 이하, 오답 50% 이상)", fontsize=6.2,
            color=INK_2, va="top")
    # label offsets (points) and alignment, placed by hand around the six points
    series = (
        ("reference_all", "기준 데이터 (등록 실험)", MUTED, "o", False, (7, 9), "left"),
        ("test_all", "사후 전체", BLUE, "o", True, (-8, -9), "right"),
        ("test_C1", "사후 · Llama 3.1 8B", BLUE, "^", True, (0, -13), "center"),
        ("test_C3", "사후 · Gemma 3 12B", BLUE, "v", True, (8, -4), "left"),
    )
    groups = [(points[k], *rest) for k, *rest in series]
    groups += [(scenarios["S1"], "사후 · 문장 (S1, 기술)", ORANGE, "s", True, (8, 0), "left"),
               (scenarios["S7"], "사후 · 비슷한 줄 (S7, 기술)", ORANGE, "D", True, (8, 0), "left")]
    for p, label, color, marker, filled, offset, ha in groups:
        x, y = p["warn"] * 100, p["recall"] * 100
        (xl, xh), (yl, yh) = p["warn_ci"], p["recall_ci"]
        ax.errorbar(x, y, xerr=[[x - xl * 100], [xh * 100 - x]], yerr=[[y - yl * 100], [yh * 100 - y]],
                    fmt="none", ecolor=color, elinewidth=0.7, alpha=0.7, zorder=2)
        ax.plot(x, y, marker=marker, ms=5.5, color=color if filled else SURFACE, mec=color,
                mew=1.0, zorder=3)
        ax.annotate(f"{label}  {p['n_caught']}/{p['n_target']}", (x, y), xytext=offset,
                    textcoords="offset points", fontsize=6.3, color=INK_2, va="center", ha=ha,
                    bbox={"boxstyle": "square,pad=0.1", "fc": SURFACE, "ec": "none", "alpha": 0.8})
    ax.set_xlim(0, 40)
    ax.set_ylim(0, 100)
    ax.set_xlabel("경고를 붙인 답의 비율 (%)")
    ax.set_ylabel("거절 아닌 오답 중 경고가 붙은 비율 (%)")
    _axes(ax, grid="both")
    return _save(fig, stem)


# ---------------------------------------------------------------- build
def build(work: Path, out: Path, font: str | None = None, scenarios: dict | None = None
          ) -> list[Path]:
    """Read the inputs under `work` and write the seven figures to `out`; returns the files.
    `scenarios` (fig7's S1/S7 split) is computed with verifier_by_scenario when not given."""
    analysis = work / "analysis"
    run1 = _read_json(analysis / "run1" / "summary.json")
    posthoc = _read_json(analysis / "posthoc" / "summary.json")
    counts = read_counts(analysis / "posthoc")
    stats = read_stats(run1, analysis / "posthoc")
    fits = fit_lengths(run1, posthoc)
    memory = read_memory(work / "results")
    rates = read_run1_rates(analysis / "run1" / "success_by_length.csv")
    speed = read_speed(run1)
    verify_points = read_verify_points(analysis / "verify")
    s1 = {c: {kv: pooled(counts, S1_SOURCES[c], c, kv, "S1") for kv in (F16, Q4)} for c, _ in MODELS}
    s7 = {c: {kv: pooled(counts, S7_SOURCES[c], c, kv, "S7") for kv in (F16, Q4)} for c, _ in MODELS}
    if scenarios is None:
        scenarios = verifier_by_scenario(work)
    n_s1 = {c: f"길이마다 {s1[c][F16][LENGTHS[0]][1]}번" for c, _ in MODELS}
    n_s1["C3"] += " (과제 3세트)"
    n_s7 = {c: f"길이마다 {s7[c][F16][LENGTHS[0]][1]}번" for c, _ in MODELS}

    out.mkdir(parents=True, exist_ok=True)
    setup_style(font)
    written = figure_memory(memory, fits, out / "fig1_memory")
    written += figure_registered(rates, out / "fig2_registered")
    written += figure_effects(stats, out / "fig3_effects")
    written += figure_curves(s1, {c: stats[S1_STATS[c]] for c, _ in MODELS}, n_s1,
                             out / "fig4_sentence", distractor=False)
    written += figure_curves(s7, {c: stats[S7_STATS[c]] for c, _ in MODELS}, n_s7,
                             out / "fig5_similar", distractor=True)
    written += figure_speed(speed, out / "fig6_speed")
    written += figure_verifier(verify_points, scenarios, out / "fig7_verifier")
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work", type=Path, default=Path("."),
                    help="the analysis folder (results/, task folders, analysis/)")
    ap.add_argument("--out", type=Path, default=Path("figures"))
    ap.add_argument("--font", help="a TTF/OTF/TTC with Hangul glyphs")
    args = ap.parse_args(argv)
    try:
        written = build(args.work, args.out, args.font)
    except (FigureInputError, OSError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    for p in written:
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
