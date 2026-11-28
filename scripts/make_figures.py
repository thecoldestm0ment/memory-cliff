"""Report figures in a paper style (Korean labels): ten figures, each as PDF, SVG and PNG.

    python scripts/make_figures.py --work /root/memcliff-server/posthoc_b6 --out figures [--font PATH]

`--work` is the analysis folder: results/ (run1 and the post-hoc runs, batch 6 included), the
task folders (tasks, tasks_rep2, ...), analysis/run1/ (summary.json, success_by_length.csv),
analysis/posthoc/ (analyze-posthoc) and analysis/verify/ (analyze-verify).

fig1_memory      (a) GPU memory by server context, f16-f16 vs q4_0-q4_0, one V100, four models
                 (results/<run>/memory/<combo>.jsonl); (b) document length that fits 12 GiB
fig2_registered  Llama 3.1 8B, registered run1: success by length per needle and KV setting
fig3_effects     q4_0-q4_0 - f16-f16 per model x needle as a diverging grid (EFFECT_GRID)
fig4_sentence    S1 success by length, f16 vs q4_0, four models (Gemma 12B: 3 replication sets)
fig5_depth       S1 wrong answers by length x needle depth, Llama 8B and Gemma 12B, f16 vs q4_0
                 (DEPTH_SOURCES; per-trial results through memcliff.analysis.load_all)
fig6_similar     S7 success by length, f16 vs q4_0, and the f16 answers that were another
                 line's value (n_matched_distractor)
fig7_speed       answer and prompt speed by KV setting (run1 speed)
fig8_verifier    verifier: (a) wrong answers caught, (b) warning rate (analyze-verify; the S1 /
                 S7 rows re-check the test runs with memcliff.verify, descriptive), (c) the
                 confidence of correct and wrong answers as cumulative distributions
fig10_reallog    f16 success by length of S8 (real Sysmon log hash) beside the same model's
                 synthetic hash tasks (S3, Gemma's S7h), and the S8 answers that were another
                 line's SHA256 (batch 5, descriptive)
fig11_k8v4       Gemma 3 12B on the real logs: (a) S8, (b) S6 success by length, f16 / K8V4 /
                 q4_0 with K8V4's batch-6 comparisons; (c) the KV buffer at 131,072 cells

Only numbers the analyses wrote are drawn, except fig5 (counts of the per-trial results),
the S1 / S7 rows and confidences of fig8 (the same checks as analyze-verify on its test runs)
and fig11's KV buffers (the `llama_kv_cache: size` lines of the servers' logs).
Nothing is re-tested. A missing input ends with a message naming it (exit 2). Without a
Hangul font (--font, or one of FONT_CANDIDATES) the labels fall back to matplotlib's default.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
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
# fig3 grid: q4_0-q4_0 - f16-f16 per model (rows, MODELS order) x needle (columns);
# a cell without an entry was not measured. Gemma 12B's sentence cell is the pooled
# replication (3 task sets), the strongest test of it.
EFFECT_COLS = (("문장", "S1"), ("7자리 숫자", "S2"), ("32자리 해시", "S3"),
               ("실제 로그 IP", "S6"), ("비슷한 줄 8개", "S7"))
EFFECT_GRID = {
    "C1": {"S1": ("run1", "C1 q4_0-q4_0 vs f16-f16 [S1]"),
           "S2": ("run1", "C1 q4_0-q4_0 vs f16-f16 [S2]"),
           "S3": ("run1", "C1 q4_0-q4_0 vs f16-f16 [S3]"),
           "S6": ("run1", "C1 q4_0-q4_0 vs f16-f16 [S6]"),
           "S7": ("posthoc", "llama_q4_vs_f16_S7")},
    "C3": {"S1": ("posthoc", "gemma_q4_vs_f16_S1_rep_pooled"),
           "S2": ("run1", "C3 q4_0-q4_0 vs f16-f16 [S2]"),
           "S3": ("run1", "C3 q4_0-q4_0 vs f16-f16 [S3]"),
           "S7": ("posthoc", "gemma_q4_vs_f16_S7")},
    "C5": {"S1": ("posthoc", "llama3b_q4_vs_f16_S1"), "S7": ("posthoc", "llama3b_q4_vs_f16_S7")},
    "C4": {"S1": ("posthoc", "gemma4b_q4_vs_f16_S1"), "S7": ("posthoc", "gemma4b_q4_vs_f16_S7")},
}
EFFECT_LIMIT = 6.0               # %p at the ends of the diverging color scale
# fig5: (title, combo, kv, ((run_id, tasks_dir, job), ...)) of the S1 depth grids
DEPTH_SOURCES = (
    ("Llama 3.1 8B · 압축 없음", "C1", F16, (("run1", "tasks", "phase1"),)),
    ("Llama 3.1 8B · 4비트", "C1", Q4, (("run1", "tasks", "phase1"),)),
    ("Gemma 3 12B · 압축 없음", "C3", F16, (("run_rep2", "tasks_rep2", "phase12"),
                                         ("run_rep3", "tasks_rep3", "phase19"),
                                         ("run_rep4", "tasks_rep4", "phase20"))),
    ("Gemma 3 12B · 4비트", "C3", Q4, (("run_rep2", "tasks_rep2", "phase12"),
                                     ("run_rep3", "tasks_rep3", "phase19"),
                                     ("run_rep4", "tasks_rep4", "phase20"))),
    ("Llama 3.2 3B · 압축 없음", "C5", F16, (("run_post3", "tasks", "phase18"),)),
    ("Llama 3.2 3B · 4비트", "C5", Q4, (("run_post3", "tasks", "phase18"),)),
    ("Gemma 3 4B · 압축 없음", "C4", F16, (("run_post3", "tasks", "phase17"),)),
    ("Gemma 3 4B · 4비트", "C4", Q4, (("run_post3", "tasks", "phase17"),)),
)
DEPTH_LABELS = ("0%", "25%", "50%", "75%", "100%")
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
# the post-hoc success tables of batches 5 and 6 (analyze-posthoc), read like read_counts'
REALLOG_COUNT_FILES = ("success_by_length_batch5.csv", "reference_by_length_batch5.csv",
                       "success_by_length_batch6.csv")
# fig10 (5차 읽기 규칙 1): f16 only; (title, combo, ((task, run_id, job), ...)), S8 first
REALLOG_PANELS = (
    ("Llama 3.1 8B", "C1", (("S8", "run_post5", "phase27"), ("S3", "run1", "phase1"))),
    ("Gemma 3 12B", "C3", (("S8", "run_post5", "phase26"), ("S3", "run1", "phase4"),
                           ("S7h", "run_post4", "phase21"))),
)
# fig11: Gemma 3 12B (C3); (title, scenario, {kv: (run_id, job)}, (K8V4 - q4, K8V4 - f16) ids
# of comparisons_batch6.csv). f16 and q4 are batch 5's, as the batch-6 plan says.
K8V4_KVS = (F16, K8V4, Q4)
K8V4_PANELS = (
    ("실제 로그 해시 (S8)", "S8",
     {F16: ("run_post5", "phase26"), K8V4: ("run_post6", "phase28"), Q4: ("run_post5", "phase26")},
     ("gemma_k8v4_vs_q4_S8", "gemma_k8v4_vs_f16_S8")),
    ("실제 로그 IP (S6)", "S6",
     {F16: ("run_post5", "phase25"), K8V4: ("run_post6", "phase29"), Q4: ("run_post5", "phase25")},
     ("gemma_k8v4_vs_q4_S6", "gemma_k8v4_vs_f16_S6")),
)
# fig11 (c): the server log of each KV setting (S8's; the model and server size are S6's too)
KV_BUFFER_LOGS = {F16: ("run_post5", "phase26"), K8V4: ("run_post6", "phase28"),
                  Q4: ("run_post5", "phase26")}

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
RED = "#e34948"          # the diverging pair's warm pole (palette slot 8)
EMPTY = "#f7f6f3"        # a grid cell that was not measured
KV_STYLE = {
    F16: (BLUE, "o", "압축 없음 (f16)"),
    Q4: (ORANGE, "s", "4비트 (q4_0)"),
    Q8: (AQUA, "D", "8비트 (q8_0)"),
    KONLY: (YELLOW, "^", "K만 4비트"),
    VONLY: (MAGENTA, "v", "V만 4비트"),
    K8V4: (GREEN, "P", "K 8비트·V 4비트"),
}
# fig11 puts K8V4 beside f16 and q4 only: green beside orange fails the colorblind check
# (protan ΔE 3.2), while slots 1-3 (blue, orange, aqua) pass it for every pair
K8V4_COLOR = AQUA
# fig10: the tasks are told apart by color, marker and dash; the synthetic ones recede
TASK_STYLE = {
    "S8": (BLUE, "o", "-", "실제 로그 해시 S8 (64자리)"),
    "S3": (MUTED, "s", "-", "에세이 속 해시 S3 (32자리)"),
    "S7h": (MUTED, "^", "--", "비슷한 줄 8개 해시 S7h (32자리)"),
}
SWAP_BAR = "#9ec5f4"     # blue ramp step 200: S8's own wrong answers, under its line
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


def read_counts(posthoc_dir: Path,
                names: tuple[str, ...] = ("success_by_length.csv", "success_by_length_batch3.csv")
                ) -> dict[tuple, dict[int, tuple[int, int, int]]]:
    """(run_id, job, combo, kv, scenario) -> {length: (k, n, n_matched_distractor)} from the
    post-hoc success tables `names` (default: batches 1-3; REALLOG_COUNT_FILES for 5-6)."""
    counts: dict[tuple, dict[int, tuple[int, int, int]]] = {}
    for name in names:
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
        out.update({("posthoc", i): v for i, v in read_comparisons(posthoc_dir / name).items()})
    needed = list(S1_STATS.values()) + list(S7_STATS.values()) + [
        key for cells in EFFECT_GRID.values() for key in cells.values()]
    for key in needed:
        if key not in out:
            raise FigureInputError(f"no comparison {key[1]} ({key[0]})")
    return out


def read_comparisons(path: Path) -> dict[str, tuple[float, float, float, float | None]]:
    """id -> (diff, ci_low, ci_high, holm p or None) of the `ok` rows of a comparisons*.csv."""
    out = {}
    for r in _read_csv(path):
        if r["status"] == "ok":
            holm = r.get("holm_p", "")
            out[r["id"]] = (float(r["diff"]), float(r["diff_ci_low"]), float(r["diff_ci_high"]),
                            float(holm) if holm not in ("", "-", "None") else None)
    return out


_KV_SIZE = re.compile(r"llama_kv_cache: size =\s*([0-9.]+) MiB \(\s*(\d+) cells")


def read_kv_buffer(path: Path) -> float:
    """The KV buffer (MiB) of a server log: a `llama_kv_cache: size` line of SERVER_MAX_CTX cells
    plus the smaller (sliding-window) caches after it, for each server start in the log. Every
    start must give the same total."""
    if not path.exists():
        raise FigureInputError(f"{path} not found")
    starts: list[float] = []
    for m in _KV_SIZE.finditer(path.read_text(encoding="utf-8", errors="replace")):
        mib, cells = float(m.group(1)), int(m.group(2))
        if cells == SERVER_MAX_CTX:
            starts.append(mib)
        elif starts:
            starts[-1] += mib
        else:
            raise FigureInputError(f"{path}: a {cells}-cell KV cache before the {SERVER_MAX_CTX}-cell one")
    if not starts:
        raise FigureInputError(f"{path}: no {SERVER_MAX_CTX}-cell llama_kv_cache size line")
    if len(set(starts)) != 1:
        raise FigureInputError(f"{path}: server starts with different KV buffers {starts}")
    return starts[0]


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


CONFIDENCE_GROUPS = ("정답", "문장(S1) 오답", "비슷한 줄(S7) 오답")
CONFIDENCE_THRESHOLD = 0.79      # docs/verifier_plan.md (memcliff.verify.CONF_THRESHOLD)


def verifier_details(work: Path) -> dict:
    """Descriptive views of the verifier's test runs, from the same checks as analyze-verify
    (memcliff.verify; needs the repository on the Python path): "S1" and "S7" -> metrics like
    read_verify_points, and "confidence" -> {CONFIDENCE_GROUPS label: confidences} of the
    correct answers and of the non-refusal wrong answers of S1 and of S7."""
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
    out: dict = {}
    for scenario in ("S1", "S7"):
        m = verify.group_metrics(checked[checked["scenario"] == scenario])
        out[scenario] = {"warn": m["warn_rate"], "warn_ci": tuple(m["warn_rate_ci"]),
                         "recall": m["recall"], "recall_ci": tuple(m["recall_ci"]),
                         "n_target": m["n_target"], "n_caught": m["n_caught"]}
    correct = checked["correct"].astype(bool)
    target = ~correct & (checked["failure"] != "refusal")
    known = checked["confidence"].notna()
    out["confidence"] = {
        CONFIDENCE_GROUPS[0]: checked.loc[correct & known, "confidence"].astype(float).tolist(),
        CONFIDENCE_GROUPS[1]: checked.loc[target & known & (checked["scenario"] == "S1"),
                                          "confidence"].astype(float).tolist(),
        CONFIDENCE_GROUPS[2]: checked.loc[target & known & (checked["scenario"] == "S7"),
                                          "confidence"].astype(float).tolist(),
    }
    return out


def depth_grids(work: Path) -> dict[tuple[str, str], dict[tuple[int, int], tuple[int, int]]]:
    """(combo, kv) of DEPTH_SOURCES -> {(length, depth_idx): (wrong, n)} of the S1 trials,
    summed over the listed task sets (memcliff.analysis.load_all; needs the repository)."""
    from memcliff.analysis import load_all

    out: dict = {}
    loaded: dict[tuple[str, str], object] = {}
    for _, combo, kv, sources in DEPTH_SOURCES:
        cells: dict[tuple[int, int], tuple[int, int]] = {}
        for run_id, tasks_dir, job in sources:
            if (run_id, tasks_dir) not in loaded:
                loaded[(run_id, tasks_dir)] = load_all([work / "results" / run_id],
                                                       work / tasks_dir).df
            df = loaded[(run_id, tasks_dir)]
            part = df[(df["job"] == job) & (df["combo"] == combo) & (df["kv"] == kv)
                      & (df["scenario"] == "S1")]
            if not len(part):
                raise FigureInputError(f"no S1 trials for {run_id} {job} {combo} {kv}")
            for (length, depth), g in part.groupby(["length", "depth_idx"]):
                w, n = cells.get((int(length), int(depth)), (0, 0))
                cells[(int(length), int(depth))] = (w + int((~g["correct"].astype(bool)).sum()),
                                                    n + len(g))
        out[(combo, kv)] = cells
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


def _ink_on(rgba) -> str:
    """Text color on a filled cell: near-black on light fills, white on dark ones."""
    r, g, b = rgba[:3]
    return INK if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.55 else SURFACE


def figure_effect_grid(stats: dict, stem: Path) -> list[Path]:
    """q4_0-q4_0 - f16-f16 per model x needle: diverging colors (red: 4-bit worse), the
    difference and its 95 % interval in each cell, a frame on corrected-significant cells."""
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    cmap = LinearSegmentedColormap.from_list("diverging", (RED, WASH, BLUE))
    norm = Normalize(-EFFECT_LIMIT, EFFECT_LIMIT)
    fig, ax = plt.subplots(figsize=(WIDTH, 2.75))
    fig.subplots_adjust(left=0.15, right=0.86, top=0.86, bottom=0.04)
    n_rows, n_cols = len(MODELS), len(EFFECT_COLS)
    for i, (combo, _) in enumerate(MODELS):
        for j, (_, scenario) in enumerate(EFFECT_COLS):
            key = EFFECT_GRID[combo].get(scenario)
            if key is None:
                ax.add_patch(Rectangle((j, i), 1, 1, fc=EMPTY, ec=SURFACE, lw=2.5, zorder=1))
                ax.text(j + 0.5, i + 0.5, "안 잼", ha="center", va="center", fontsize=6.6,
                        color=MUTED, zorder=3)
                continue
            d, lo, hi, corrected = stats[key]
            sig = corrected is not None and corrected < 0.05
            face = cmap(norm(max(-EFFECT_LIMIT, min(EFFECT_LIMIT, d * 100))))
            ax.add_patch(Rectangle((j, i), 1, 1, fc=face, ec=SURFACE, lw=2.5, zorder=1))
            if sig:
                ax.add_patch(Rectangle((j + 0.04, i + 0.06), 0.92, 0.88, fc="none", ec=INK,
                                       lw=1.2, zorder=2))
            ink = _ink_on(face)
            ax.text(j + 0.5, i + 0.4, f"{pp(d)}" + ("*" if sig else ""), ha="center",
                    va="center", fontsize=8.6, fontweight="bold", color=ink, zorder=3)
            ax.text(j + 0.5, i + 0.7, f"[{pp(lo)}, {pp(hi)}]", ha="center", va="center",
                    fontsize=6.3, color=ink, zorder=3)
    ax.set_xlim(0, n_cols)
    ax.set_ylim(n_rows, 0)
    ax.set_xticks([j + 0.5 for j in range(n_cols)])
    ax.set_xticklabels([label for label, _ in EFFECT_COLS], fontsize=7.4, color=INK)
    ax.xaxis.tick_top()
    ax.set_yticks([i + 0.5 for i in range(n_rows)])
    ax.set_yticklabels([name for _, name in MODELS], fontsize=7.6, color=INK)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    cax = fig.add_axes((0.885, 0.12, 0.018, 0.66))
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    bar.set_ticks((-6, -3, 0, 3, 6))
    bar.set_ticklabels(("–6", "–3", "0", "+3", "+6"))
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=6.6)
    bar.set_label("4비트 – 압축 없음 (%p)", fontsize=7, color=INK_2)
    return _save(fig, stem)


def figure_depth(grids: dict, stem: Path) -> list[Path]:
    """S1 wrong answers by needle depth (rows) x length (columns): one panel per model and
    KV setting, a one-hue sequential scale of the wrong share, wrong counts in the cells."""
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("wrong", (EMPTY, "#f6b293", ORANGE, "#a8441c"))
    n_rows = (len(DEPTH_SOURCES) + 1) // 2
    height = 1.55 * n_rows + 0.7
    fig, axes = plt.subplots(n_rows, 2, figsize=(WIDTH, height), sharex=True, sharey=True,
                             squeeze=False)
    fig.subplots_adjust(left=0.09, right=0.87, top=1 - 0.32 / height, bottom=0.55 / height,
                        hspace=0.5, wspace=0.14)
    image = None
    for idx, (ax, (title, combo, kv, _)) in enumerate(zip(axes.flat, DEPTH_SOURCES)):
        cells = grids[(combo, kv)]
        grid = []
        for depth in range(len(DEPTH_LABELS)):
            row = []
            for length in LENGTHS:
                if (length, depth) not in cells:
                    raise FigureInputError(f"no S1 trials for {combo} {kv} at {length}, depth {depth}")
                wrong, n = cells[(length, depth)]
                row.append(wrong / n * 100)
                if wrong:
                    ax.text(LENGTHS.index(length), depth, str(wrong), ha="center", va="center",
                            fontsize=6.2, color=_ink_on(cmap(wrong / n)))
            grid.append(row)
        image = ax.imshow(grid, cmap=cmap, vmin=0, vmax=100, aspect="auto")
        ax.set_xticks(range(len(LENGTHS)))
        ax.set_xticklabels(LENGTH_LABELS, fontsize=6.4)
        ax.set_yticks(range(len(DEPTH_LABELS)))
        ax.set_yticklabels(DEPTH_LABELS, fontsize=6.6)
        ax.set_xticks([x - 0.5 for x in range(1, len(LENGTHS))], minor=True)
        ax.set_yticks([y - 0.5 for y in range(1, len(DEPTH_LABELS))], minor=True)
        ax.grid(which="minor", color=SURFACE, lw=1.5)
        ax.tick_params(which="both", length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        n = next(iter(cells.values()))[1]
        _panel(ax, "abcdefgh"[idx], title)
        ax.text(1.0, 1.04, f"칸마다 {n}번", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=6.3, color=MUTED)
        if idx % 2 == 0:
            ax.set_ylabel("바늘 위치\n(문서 앞 → 뒤)")
        if idx >= len(DEPTH_SOURCES) - 2:
            ax.set_xlabel("문서 길이 (토큰)")
    cax = fig.add_axes((0.895, 0.3, 0.018, 0.4))
    bar = fig.colorbar(image, cax=cax)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=6.6)
    bar.set_label("틀린 비율 (%)", fontsize=7, color=INK_2)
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


def figure_verifier(points: dict, details: dict, stem: Path) -> list[Path]:
    """(a) non-refusal wrong answers caught and (b) warning rate per group, with the
    pre-registered lines (50 % caught, 20 % warned); (c) cumulative distributions of the
    confidence of correct answers and of S1 / S7 wrong answers, with the 0.79 threshold."""
    bar = "#9ec5f4"                      # blue ramp step 200: light, so the interval reads on it
    rows = (("등록 실험 (기준)", points["reference_all"], BASELINE),
            ("사후 전체", points["test_all"], bar),
            ("사후 · Llama 3.1 8B", points["test_C1"], bar),
            ("사후 · Gemma 3 12B", points["test_C3"], bar),
            ("사후 · 문장 S1", details["S1"], bar),
            ("사후 · 비슷한 줄 S7", details["S7"], bar))
    fig = plt.figure(figsize=(WIDTH, 2.95))
    gs = fig.add_gridspec(1, 2, width_ratios=(1.15, 0.85), wspace=0.3,
                          left=0.185, right=0.6, top=0.84, bottom=0.3)
    gs_c = fig.add_gridspec(1, 1, left=0.7, right=0.985, top=0.84, bottom=0.3)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1], sharey=ax_a)
    ys = range(len(rows))
    for ax, key, ci, line, line_label, letter, title, xmax in (
            (ax_a, "recall", "recall_ci", 50, "기준 50%", "a", "잡은 오답 비율", 100),
            (ax_b, "warn", "warn_ci", 20, "한도 20%", "b", "경고를 붙인 비율", 40)):
        for y, (_, p, color) in zip(ys, rows):
            v, (lo, hi) = p[key] * 100, p[ci]
            ax.barh(y, v, height=0.56, color=color, lw=0, zorder=2)
            ax.errorbar(v, y, xerr=[[v - lo * 100], [hi * 100 - v]], fmt="none", ecolor=INK,
                        elinewidth=0.7, capsize=2, capthick=0.7, zorder=3)
            # the values sit in a column right of the axes, clear of bars and lines
            ax.text(xmax * 1.03, y, f"{v:.0f}%", va="center", fontsize=6.6, color=INK,
                    clip_on=False)
        ax.axvline(line, color=RED, lw=0.9, zorder=4)
        ax.text(line + xmax * 0.015, -0.75, line_label, ha="left", va="bottom", fontsize=6.3,
                color=RED)
        for sep in (0.5, 3.5):
            ax.axhline(sep, color=GRID, lw=0.8, zorder=1)
        ax.set_xlim(0, xmax)
        ax.set_xlabel("%")
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
        _panel(ax, letter, title, x=-0.03, y=1.1)
    ax_a.set_ylim(len(rows) - 0.5, -0.9)
    ax_a.set_yticks(list(ys))
    ax_a.set_yticklabels([label for label, _, _ in rows], fontsize=6.9, color=INK)
    plt.setp(ax_b.get_yticklabels(), visible=False)

    ax_c = fig.add_subplot(gs_c[0, 0])
    for (label, values), color in zip(details["confidence"].items(), (MUTED, BLUE, ORANGE)):
        if not values:
            continue
        xs = sorted(values)
        ax_c.step(xs, [(i + 1) / len(xs) for i in range(len(xs))], where="post", color=color,
                  lw=1.4, label=f"{label} (n={len(xs)})")
    ax_c.axvline(CONFIDENCE_THRESHOLD, color=RED, lw=0.9)
    ax_c.text(CONFIDENCE_THRESHOLD - 0.02, 1.02, f"경고 기준 {CONFIDENCE_THRESHOLD}", ha="right",
              va="bottom", fontsize=6.3, color=RED)
    ax_c.set_xlim(0, 1)
    ax_c.set_ylim(0, 1)
    ax_c.set_xlabel("확신도 (1위 – 2위 확률, 토큰 평균)")
    _axes(ax_c, grid="both")
    _panel(ax_c, "c", "확신도 누적분포", x=-0.03, y=1.1)
    fig.legend(*ax_c.get_legend_handles_labels(), loc="lower right", bbox_to_anchor=(0.995, 0.0),
               ncol=3, columnspacing=1.4, handlelength=1.6)
    return _save(fig, stem)


def figure_reallog(curves: dict, stem: Path) -> list[Path]:
    """One panel per model (REALLOG_PANELS): f16 success by length of S8 (the real Sysmon log
    hash) and of the same model's synthetic hash tasks; light bars, the S8 answers that were
    another line's SHA256 (n_matched_distractor)."""
    fig, axes = plt.subplots(1, len(REALLOG_PANELS), figsize=(WIDTH, 2.85), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.72, bottom=0.16, wspace=0.16)
    x = range(len(LENGTHS))
    for idx, (ax, (name, combo, tasks)) in enumerate(zip(axes, REALLOG_PANELS)):
        s8 = curves[combo]["S8"]
        ax.bar(x, [m / n * 100 for _, n, m in (s8[length] for length in LENGTHS)], width=0.5,
               color=SWAP_BAR, lw=0, zorder=1)
        for task, _, _ in reversed(tasks):               # S8 last, on top
            color, marker, dash, _ = TASK_STYLE[task]
            ys = [k / n * 100 for k, n, _ in (curves[combo][task][length] for length in LENGTHS)]
            ax.plot(x, ys, color=color, marker=marker, ls=dash, ms=4, mec=SURFACE, mew=0.6,
                    lw=1.5 if task == "S8" else 1.1, zorder=3)
        ax.text(1.0, 1.04, f"점마다 {s8[LENGTHS[0]][1]}번", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=6.4, color=MUTED)
        ax.set_ylim(0, 103)
        ax.set_yticks((0, 25, 50, 75, 100))
        _length_axis(ax, bottom=True)
        _axes(ax)
        _panel(ax, "ab"[idx], name)
        ax.set_xlabel("문서 길이 (토큰)")
        if idx == 0:
            ax.set_ylabel("정답률 (%)")
    handles = [Line2D([], [], color=c, marker=mk, ls=d, lw=1.3, ms=4, mec=SURFACE, mew=0.6,
                      label=label) for c, mk, d, label in TASK_STYLE.values()]
    handles.append(Patch(color=SWAP_BAR, lw=0, label="S8에서 다른 줄의 SHA256으로 답함"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.995), ncol=2,
               columnspacing=2.0, handletextpad=0.5)
    return _save(fig, stem)


def figure_k8v4(curves: dict, stats: dict, buffers: dict[str, float], stem: Path) -> list[Path]:
    """Gemma 3 12B on the two real logs (K8V4_PANELS): success by length of f16, K8V4 and q4_0
    (dodged), K8V4's two batch-6 comparisons in the empty lower left of each panel (* below
    0.05 after the batch-6 Holm correction); (c) the KV buffer per setting."""
    styles = {kv: (K8V4_COLOR if kv == K8V4 else KV_STYLE[kv][0], KV_STYLE[kv][1],
                   KV_STYLE[kv][2] + (" (K8V4)" if kv == K8V4 else "")) for kv in K8V4_KVS}
    fig = plt.figure(figsize=(WIDTH, 2.75))
    gs = fig.add_gridspec(1, 3, width_ratios=(1, 1, 0.72), wspace=0.3, left=0.075, right=0.86,
                          top=0.78, bottom=0.17)
    for idx, (title, scenario, _, (vs_q4, vs_f16)) in enumerate(K8V4_PANELS):
        ax = fig.add_subplot(gs[0, idx])
        for j, kv in enumerate(K8V4_KVS):
            color, marker, _ = styles[kv]
            xs = [i + (j - 1) * 0.17 for i in range(len(LENGTHS))]
            ys = [k / n * 100 for k, n, _ in (curves[scenario][kv][length] for length in LENGTHS)]
            ax.plot(xs, ys, color=color, marker=marker, ms=3.6, mec=SURFACE, mew=0.5, lw=1.2,
                    zorder=3 if kv == K8V4 else 2)
        for row, (key, label) in enumerate(((vs_f16, "K8V4 – 압축 없음"), (vs_q4, "K8V4 – 4비트"))):
            d, lo, hi, holm = stats[key]
            sig = holm is not None and holm < 0.05
            ax.text(0.03, 0.04 + 0.1 * row, f"{label} {pp(d)}%p [{pp(lo)}, {pp(hi)}]" + ("*" if sig else ""),
                    transform=ax.transAxes, fontsize=6.2, va="bottom",
                    color=INK if sig else INK_2, fontweight="bold" if sig else "normal")
        ax.set_ylim(0, 103)
        ax.set_yticks((0, 25, 50, 75, 100))
        if idx:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("정답률 (%)")
        _length_axis(ax, bottom=True)
        ax.tick_params(axis="x", labelsize=6.0)
        ax.set_xlabel("문서 길이 (토큰)")
        _axes(ax)
        _panel(ax, "ab"[idx], title)

    ax = fig.add_subplot(gs[0, 2])
    base = buffers[F16]
    limit = base * 1.05
    for y, kv in enumerate(K8V4_KVS):
        mib = buffers[kv]
        ax.barh(y, mib, height=0.56, color=styles[kv][0], lw=0, zorder=2)
        # the values sit in a column right of the axes, clear of the bars
        ax.text(limit * 1.04, y, f"{mib:,.0f} MiB\n({mib / base * 100:.0f}%)", va="center",
                fontsize=6.4, color=INK, linespacing=1.15, clip_on=False)
    ax.set_ylim(len(K8V4_KVS) - 0.5, -0.5)
    ax.set_yticks(range(len(K8V4_KVS)))
    ax.set_yticklabels(["압축 없음", "K8V4", "4비트"], fontsize=7, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, limit)
    ax.set_xticks((0, 4000, 8000))
    ax.set_xticklabels(("0", "4,000", "8,000"))
    ax.set_xlabel("MiB (GPU 2장 합)")
    _axes(ax, grid="x")
    _panel(ax, "c", f"KV 버퍼 ({SERVER_MAX_CTX:,}칸)")
    fig.legend(handles=[Line2D([], [], color=styles[kv][0], marker=styles[kv][1], lw=1.3, ms=4,
                               mec=SURFACE, mew=0.6, label=styles[kv][2]) for kv in K8V4_KVS],
               loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=3, columnspacing=1.6,
               handletextpad=0.4)
    return _save(fig, stem)


# ---------------------------------------------------------------- build
def build(work: Path, out: Path, font: str | None = None, verifier: dict | None = None,
          depth: dict | None = None) -> list[Path]:
    """Read the inputs under `work` and write the ten figures to `out`; returns the files.
    `verifier` (verifier_details) and `depth` (depth_grids) re-read per-trial results and
    are computed here when not given."""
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
    reallog_counts = read_counts(analysis / "posthoc", REALLOG_COUNT_FILES)
    reallog = {combo: {task: pooled(reallog_counts, ((run_id, job),), combo, F16, task)
                       for task, run_id, job in tasks} for _, combo, tasks in REALLOG_PANELS}
    k8v4 = {scenario: {kv: pooled(reallog_counts, (sources[kv],), "C3", kv, scenario)
                       for kv in K8V4_KVS} for _, scenario, sources, _ in K8V4_PANELS}
    stats6 = read_comparisons(analysis / "posthoc" / "comparisons_batch6.csv")
    for key in (key for *_, keys in K8V4_PANELS for key in keys):
        if key not in stats6:
            raise FigureInputError(f"no comparison {key} (comparisons_batch6.csv)")
    buffers = {kv: read_kv_buffer(work / "results" / run_id / job / "server_logs"
                                  / f"C3_{kv}_ctx{SERVER_MAX_CTX}.log")
               for kv, (run_id, job) in KV_BUFFER_LOGS.items()}
    if verifier is None:
        verifier = verifier_details(work)
    if depth is None:
        depth = depth_grids(work)
    n_s1 = {c: f"길이마다 {s1[c][F16][LENGTHS[0]][1]}번" for c, _ in MODELS}
    n_s1["C3"] += " (과제 3세트)"
    n_s7 = {c: f"길이마다 {s7[c][F16][LENGTHS[0]][1]}번" for c, _ in MODELS}

    out.mkdir(parents=True, exist_ok=True)
    setup_style(font)
    written = figure_memory(memory, fits, out / "fig1_memory")
    written += figure_registered(rates, out / "fig2_registered")
    written += figure_effect_grid(stats, out / "fig3_effects")
    written += figure_curves(s1, {c: stats[S1_STATS[c]] for c, _ in MODELS}, n_s1,
                             out / "fig4_sentence", distractor=False)
    written += figure_depth(depth, out / "fig5_depth")
    written += figure_curves(s7, {c: stats[S7_STATS[c]] for c, _ in MODELS}, n_s7,
                             out / "fig6_similar", distractor=True)
    written += figure_speed(speed, out / "fig7_speed")
    written += figure_verifier(verify_points, verifier, out / "fig8_verifier")
    written += figure_reallog(reallog, out / "fig10_reallog")
    written += figure_k8v4(k8v4, stats6, buffers, out / "fig11_k8v4")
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
