"""Report figures (Korean labels) from the analysis outputs: three figures, PNG and SVG.

    python scripts/make_figures.py --run1-summary analysis/run1/summary.json \
        --posthoc-dir analysis/posthoc --out figures [--font PATH]

fig1_fit_12gb   document length that fits one 12 GiB GPU, f16-f16 vs q4_0-q4_0 KV, four models
                (run1 fit_lengths for C1/C3, the post-hoc memory_curves fit_lengths for C4/C5)
fig2_sentence   S1 success rate by length, f16-f16 vs q4_0-q4_0, one panel per model; Gemma 12B
                pools the three replication task sets (tasks_rep2..4, 75 trials per length)
fig3_similar    S7 success rate by length, f16-f16 vs q4_0-q4_0, plus the share of f16-f16
                answers that were another line's value (n_matched_distractor)

The figures only draw numbers the analysis already wrote (success_by_length*.csv,
comparisons*.csv, the two summary.json files); nothing is re-tested here. A missing input
row ends with a message naming it. Without a Korean font (--font, or one of FONT_CANDIDATES)
the labels fall back to matplotlib's default font, which has no Hangul glyphs.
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
from matplotlib.patches import Patch  # noqa: E402

LENGTHS = (2048, 4096, 8192, 16384, 32768, 65536, 98304, 129024)
LENGTH_LABELS = ("2K", "4K", "8K", "16K", "32K", "64K", "96K", "129K")
F16, Q4 = "f16-f16", "q4_0-q4_0"
GPU_GIB, RESERVE_GIB = 12, 1.0

# panel order: family in columns (Llama, Gemma), size in rows (larger first)
MODELS = (("C1", "Llama 3.1 8B"), ("C3", "Gemma 3 12B"), ("C5", "Llama 3.2 3B"), ("C4", "Gemma 3 4B"))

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
# q4_0-q4_0 - f16-f16 shown above each panel: ("run1", exploratory test name) or
# ("posthoc", comparison id in comparisons.csv / comparisons_batch3.csv)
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
SIGNIFICANT = {"gemma_q4_vs_f16_S1_rep_pooled": "보정 후 유의 (사후)"}

FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/mnt/c/Windows/Fonts/malgun.ttf",
    "C:/Windows/Fonts/malgun.ttf",
    "/mnt/c/Windows/Fonts/NanumGothic.ttf",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
)

# dataviz reference palette, light mode (slots 1-2 validated together on white)
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK_2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE, SURFACE = "#e1e0d9", "#c3c2b7", "#ffffff"
KV_STYLE = {F16: (BLUE, "o", "압축 없음 (f16)"), Q4: (ORANGE, "s", "4비트 (q4_0)")}


class FigureInputError(ValueError):
    """An input the figures need is missing or malformed."""


def read_counts(posthoc_dir: Path) -> dict[tuple, dict[int, tuple[int, int, int]]]:
    """(run_id, job, combo, kv, scenario) -> {length: (k, n, n_matched_distractor)} from
    success_by_length.csv and success_by_length_batch3.csv."""
    counts: dict[tuple, dict[int, tuple[int, int, int]]] = {}
    for name in ("success_by_length.csv", "success_by_length_batch3.csv"):
        path = posthoc_dir / name
        if not path.exists():
            raise FigureInputError(f"{path} not found (run analyze-posthoc first)")
        with path.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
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


def read_stats(run1: dict, posthoc_dir: Path) -> dict[tuple[str, str], tuple[float, float, float]]:
    """(source, name) -> (diff, ci_low, ci_high) for the S1_STATS / S7_STATS entries."""
    out = {}
    for t in run1.get("exploratory_tests", []):
        out[("run1", t["name"])] = (t["diff"], t["diff_ci_low"], t["diff_ci_high"])
    for name in ("comparisons.csv", "comparisons_batch3.csv"):
        with (posthoc_dir / name).open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["status"] == "ok":
                    out[("posthoc", r["id"])] = (float(r["diff"]), float(r["diff_ci_low"]),
                                                 float(r["diff_ci_high"]))
    for key in list(S1_STATS.values()) + list(S7_STATS.values()):
        if key not in out:
            raise FigureInputError(f"no comparison {key[1]} ({key[0]})")
    return out


def pp(x: float) -> str:
    """A rate difference in %p with an en dash for the minus (Malgun Gothic has no U+2212): -0.045 -> '–4.5'."""
    v = round(x * 100, 1)
    if v == 0:
        return "0.0"
    return f"{'+' if v > 0 else '–'}{abs(v):.1f}"


def k_label(tokens: int) -> str:
    """Thousands, as the reports write them: 47104 -> '47K', 129024 -> '129K'."""
    return f"{round(tokens / 1000)}K"


def setup_style(font: str | None) -> str | None:
    """Register a Hangul font (the given path, else the first FONT_CANDIDATES that exists)
    and set the shared rcParams. Returns the font file used, or None."""
    path = font or next((p for p in FONT_CANDIDATES if Path(p).exists()), None)
    if path:
        font_manager.fontManager.addfont(path)
        bold = Path(path).with_name(Path(path).stem + "bd" + Path(path).suffix)
        if bold.exists():                      # malgun.ttf -> malgunbd.ttf
            font_manager.fontManager.addfont(str(bold))
        family = font_manager.FontProperties(fname=path).get_name()
        plt.rcParams["font.family"] = family
    else:
        print("warning: no Hangul font found; pass --font", file=sys.stderr)
    plt.rcParams.update({
        "axes.unicode_minus": False, "svg.fonttype": "path",
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": BASELINE, "axes.labelcolor": INK_2, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2, "font.size": 8.5,
    })
    return path


def _from_top(fig, inches: float) -> float:
    """Figure fraction `inches` below the top edge (header spacing stays fixed in inches)."""
    return 1 - inches / fig.get_figheight()


def _header(fig, title: str, subtitle: str, footer: str, legend_handles: list,
            legend_at: float) -> None:
    """Title, subtitle and legend at fixed inches from the top; footer at the bottom."""
    fig.text(0.04, _from_top(fig, 0.2), title, fontsize=13, fontweight="bold", color=INK, va="top")
    fig.text(0.04, _from_top(fig, 0.5), subtitle, fontsize=9, color=INK_2, va="top", linespacing=1.55)
    fig.text(0.04, 0.12 / fig.get_figheight(), footer, fontsize=7.3, color=MUTED, va="bottom",
             linespacing=1.55)
    fig.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(0.035, _from_top(fig, legend_at)),
               ncol=len(legend_handles), frameon=False, fontsize=8.5, handletextpad=0.4,
               columnspacing=1.6)


def _clean_axes(ax) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)


def figure_fit(fits: dict[str, dict[str, int]], out: Path) -> list[Path]:
    """Dumbbell: one row per model, f16 and q4 doc length that fits 12 GiB."""
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    fig.subplots_adjust(left=0.17, right=0.80, top=_from_top(fig, 1.4), bottom=1.0 / 4.5)
    cap = LENGTHS[-1]
    ax.axvline(cap, color=BASELINE, lw=0.8, zorder=1)
    ax.annotate("실험한 최대 길이 129K", (cap, 1.0), xycoords=("data", "axes fraction"),
                xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                fontsize=7.5, color=MUTED, annotation_clip=False)
    for i, (combo, name) in enumerate(MODELS):
        y = len(MODELS) - 1 - i
        f, q = fits[combo][F16], fits[combo][Q4]
        both_at_cap = f >= cap and q >= cap
        yf, yq = (y + 0.12, y - 0.12) if both_at_cap else (y, y)
        ax.plot([f, q], [yf, yq], color=BASELINE, lw=2, solid_capstyle="round", zorder=2)
        for x, yy, kv in ((f, yf, F16), (q, yq, Q4)):
            color, marker, _ = KV_STYLE[kv]
            ax.plot(x, yy, marker=marker, ms=8.5, color=color, mec=SURFACE, mew=1.6, zorder=3)
        if not both_at_cap:
            ax.text(f, y - 0.3, k_label(f), ha="center", va="top", fontsize=7.8, color=INK_2)
        ratio = "압축 없이도 들어감" if both_at_cap else f"{q / f:.1f}배" + (" 이상" if q >= cap else "")
        ax.text(cap + 4500, y, ratio, ha="left", va="center", fontsize=9,
                color=INK if not both_at_cap else INK_2, fontweight="bold" if not both_at_cap else "normal",
                clip_on=False)
    ax.set_yticks(range(len(MODELS)))
    ax.set_yticklabels([name for _, name in reversed(MODELS)], fontsize=9.5, color=INK)
    ax.set_ylim(-0.6, len(MODELS) - 0.45)
    ax.set_xlim(0, cap * 1.02)
    ax.set_xticks((0, 32000, 64000, 96000, 128000))
    ax.set_xticklabels(["0", "32K", "64K", "96K", "128K"])
    ax.set_xlabel("들어가는 문서 길이 (토큰)", fontsize=8.5, color=INK_2, labelpad=6)
    ax.grid(axis="x", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    _clean_axes(ax)
    handles = [Line2D([], [], color=c, marker=m, ls="", ms=8, mec=SURFACE, label=lab)
               for c, m, lab in KV_STYLE.values()]
    _header(fig, "12 GB GPU 한 장에 넣을 수 있는 문서 길이",
            "KV 캐시를 4비트로 줄이면 들어가는 문서가 길어진다. 가중치는 모두 4비트(Q4_K_M), 여유 메모리 1 GiB.",
            "V100에서 잰 메모리 곡선으로 계산 (Llama 8B·Gemma 12B: 등록 실험 run1, Llama 3B·Gemma 4B: run_post3).\n"
            "129K는 실험한 최대 길이라, 그 자리에 놓인 값은 '129K 이상'으로 읽는다.",
            handles, legend_at=0.8)
    return _save(fig, out / "fig1_fit_12gb")


def figure_curves(curves: dict[str, dict[str, dict[int, tuple[int, int, int]]]],
                  stats: dict[str, tuple[tuple[float, float, float], str]],
                  notes: dict[str, str], title: str, subtitle: str, footer: str,
                  out_stem: Path, distractor: bool) -> list[Path]:
    """2x2 small multiples: success rate by length, f16 vs q4; with `distractor`, grey bars
    for the share of f16 answers that were another line's value."""
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 7.2), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.09, right=0.98, top=_from_top(fig, 1.85), bottom=1.05 / 7.2,
                        hspace=0.5, wspace=0.12)
    x = range(len(LENGTHS))
    for ax, (combo, name) in zip(axes.flat, MODELS):
        if distractor:
            k_n_m = curves[combo][F16]
            ax.bar(x, [m / n * 100 for _, n, m in (k_n_m[length] for length in LENGTHS)],
                   width=0.55, color=MUTED, alpha=0.28, lw=0, zorder=1)
        for kv in (F16, Q4):
            color, marker, _ = KV_STYLE[kv]
            ys = [k / n * 100 for k, n, _ in (curves[combo][kv][length] for length in LENGTHS)]
            ax.plot(x, ys, color=color, lw=1.6, marker=marker, ms=5.5, mec=SURFACE, mew=1.2,
                    solid_joinstyle="round", solid_capstyle="round", zorder=3)
        (d, lo, hi), tag = stats[combo]
        ax.set_title(name, loc="left", fontsize=10.5, fontweight="bold", color=INK, pad=20)
        line = f"4비트 – 압축 없음  {pp(d)}%p  [{pp(lo)}, {pp(hi)}]" + (f"  ·  {tag}" if tag else "")
        ax.text(0, 1.035, line, transform=ax.transAxes, fontsize=7.8,
                color=INK if tag else INK_2, fontweight="bold" if tag else "normal", va="bottom")
        ax.text(1, 1.16, notes[combo], transform=ax.transAxes, fontsize=7.2,
                color=MUTED, ha="right", va="bottom")
        ax.set_ylim(0, 104)
        ax.set_yticks((0, 25, 50, 75, 100))
        ax.set_yticklabels(("0", "25", "50", "75", "100%"))
        ax.set_xticks(list(x))
        ax.set_xticklabels(LENGTH_LABELS, fontsize=7.6)
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        _clean_axes(ax)
    for ax in axes[1]:
        ax.set_xlabel("문서 길이 (토큰)", fontsize=8.5, color=INK_2)
    handles = [Line2D([], [], color=c, marker=m, lw=1.6, ms=6, mec=SURFACE, label=lab)
               for c, m, lab in KV_STYLE.values()]
    if distractor:
        handles.append(Patch(color=MUTED, alpha=0.28, lw=0, label="다른 줄의 값으로 답함 (압축 없음)"))
    _header(fig, title, subtitle, footer, handles, legend_at=1.08)
    return _save(fig, out_stem)


def _save(fig, stem: Path) -> list[Path]:
    paths = [stem.with_suffix(".png"), stem.with_suffix(".svg")]
    fig.savefig(paths[0], dpi=220)
    fig.savefig(paths[1])
    plt.close(fig)
    return paths


def build(run1_summary: Path, posthoc_dir: Path, out: Path, font: str | None = None) -> list[Path]:
    """Read the inputs and write the three figures; returns the files written."""
    for p in (run1_summary, posthoc_dir / "summary.json"):
        if not p.exists():
            raise FigureInputError(f"{p} not found")
    run1 = json.loads(run1_summary.read_text(encoding="utf-8"))
    posthoc = json.loads((posthoc_dir / "summary.json").read_text(encoding="utf-8"))
    counts = read_counts(posthoc_dir)
    stats = read_stats(run1, posthoc_dir)
    fits = fit_lengths(run1, posthoc)
    s1 = {c: {kv: pooled(counts, S1_SOURCES[c], c, kv, "S1") for kv in (F16, Q4)} for c, _ in MODELS}
    s7 = {c: {kv: pooled(counts, S7_SOURCES[c], c, kv, "S7") for kv in (F16, Q4)} for c, _ in MODELS}
    s1_stats = {c: (stats[S1_STATS[c]], SIGNIFICANT.get(S1_STATS[c][1], "")) for c, _ in MODELS}
    s7_stats = {c: (stats[S7_STATS[c]], SIGNIFICANT.get(S7_STATS[c][1], "")) for c, _ in MODELS}
    n_note = {c: f"점마다 {s1[c][F16][LENGTHS[0]][1]}번" for c, _ in MODELS}
    n_note["C3"] += " (재확인 과제 3세트)"
    s7_note = {c: f"점마다 {s7[c][F16][LENGTHS[0]][1]}번" for c, _ in MODELS}

    out.mkdir(parents=True, exist_ok=True)
    setup_style(font)
    written = figure_fit(fits, out)
    written += figure_curves(
        s1, s1_stats, n_note,
        "문장 바늘: 압축 없음과 4비트의 길이별 정답률",
        "패널 위 숫자는 4비트 – 압축 없음 (95% 구간). 차이는 작고, Gemma 12B만 보정 후에도 유의하다 (사후 탐색).\n"
        "압축보다 모델과 길이에 따른 차이가 훨씬 크다.",
        "Llama 8B: 등록 실험 run1 (탐색 비교). Gemma 12B: 새 문서·새 바늘로 만든 독립 과제 3세트를 합침 (run_rep2~4). "
        "Llama 3B·Gemma 4B: run_post3.\n모두 하다마드 회전이 켜진 llama.cpp b12342, V100.",
        out / "fig2_sentence", distractor=False)
    written += figure_curves(
        s7, s7_stats, s7_note,
        "비슷한 줄 8개 중 하나 찾기: 길어질수록 '다른 줄의 값'을 답한다",
        "같은 형식의 키-값 줄 8개 중 질문한 키의 값을 찾는 과제 (S7). 4비트와 압축 없음의 차이는 네 모델 모두 유의하지 않다.\n"
        "회색 막대는 압축 없음에서 다른 줄(방해 바늘)의 값을 답한 비율이다. 틀린 답은 거의 다 이것이다.",
        "Llama 8B·Gemma 12B: run_post (단계 15·16), Llama 3B·Gemma 4B: run_post3 (단계 17·18). 사후 탐색, 기술 통계.\n"
        "모두 하다마드 회전이 켜진 llama.cpp b12342, V100.",
        out / "fig3_similar", distractor=True)
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run1-summary", type=Path, default=Path("analysis/run1/summary.json"))
    ap.add_argument("--posthoc-dir", type=Path, default=Path("analysis/posthoc"))
    ap.add_argument("--out", type=Path, default=Path("figures"))
    ap.add_argument("--font", help="a TTF/OTF/TTC with Hangul glyphs")
    args = ap.parse_args(argv)
    try:
        written = build(args.run1_summary, args.posthoc_dir, args.out, args.font)
    except (FigureInputError, OSError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    for p in written:
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
