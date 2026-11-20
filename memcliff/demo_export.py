"""`export-demo`: the data file of the offline demo page demo/index.html (docs/plan.md Task 31,
docs/verifier_plan.md): `window.DEMO_DATA = {...};` in one JS file that the page loads with a
<script> tag, so the page works opened as a file (no server, no internet).

Trials shown (select_trials): of each (run, combo, KV condition, scenario), every wrong answer
and CORRECT_PER_LENGTH correct answers per length, those whose sha256 of "<run id>|<trial key>"
is smallest (deterministic, spread over the slots). For each: the model's output, the scoring
result, verify.check's result (the three checks and the warning; the checks of every trial are
verify.check_trials', as analyze-verify computes them, check 3 left out for a job folder run
with attention rotation off), the evidence lines (each cut to EVIDENCE_CHARS around the value,
its context lines to CONTEXT_CHARS) and how many lines hold the value (evidence_total; the page
says when only the first verify.EVIDENCE_MAX_LINES are shown), what to do after a warning
(ask.guidance with the trial's length as the document's tokens: the same sentences as `ask`),
the f16-f16 answer of the same task (same run first, else the first exported run with the same
task folder) and the answer to the SHORT_LENGTH (32K) document of the same needle, position and
repeat (same run and KV condition; "짧은 문서였다면", only for a longer document).

Per task (tasks): the question, the answer, a document excerpt (EXCERPT_CHARS before and after
the needle: the answer's occurrence nearest the task's depth, a log line whole; never the whole
document) and the answers of every KV condition recorded for it in the exported runs, and those
of its 32K task.

Two lengths per model and KV condition (lengths): the document tokens that fit a FIT_GPU_GIB GPU
(fit_lengths of run1's analyze summary.json at RESERVE_GIB reserve, the RESERVE_RANGE_GIB
reserves as its range) and the reliable length per scenario with its interval (the table check 3
uses, memcliff/data/reliable_lengths.json: 90 % success rate).

Warning metrics (metrics): the groups of analyze-verify's summary.json when one is given, else
verify.group_rows on the exported runs' checked trials (the same functions). Run1
(REGISTERED_RUN_ID) is the data the 0.79 threshold was set on, "기준 데이터"; every other run
is "사후 데이터".

Same input, same bytes: no time stamp of its own, keys sorted. The file must stay within
MAX_BYTES (DemoExportError otherwise).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import pandas as pd

from memcliff import ask, verify
from memcliff.analysis import BOOTSTRAP_REPS, _jsonable, load_all
from memcliff.config import (
    COMBOS, CTX_SIZE, DEPTHS, LENGTHS, REGISTERED_RUN_ID, RESERVE_GIB, RESERVE_RANGE_GIB, SEED,
    Scenario,
)
from memcliff.posthoc import ROTATION_ON, _job_meta, rotation_of
from memcliff.tasks import ANSWER_INSTRUCTION, read_tasks, task_key

SCHEMA = 1
SHORT_LENGTH = 32_768
FIT_GPU_GIB = 12
CORRECT_PER_LENGTH = 2
EXCERPT_CHARS = 600
EVIDENCE_CHARS = 300
CONTEXT_CHARS = 160
SNAP_CHARS = 24                  # a cut moves to the nearest space at most this far
CONF_DIGITS = 4
MAX_BYTES = 10_000_000
DEFAULT_RUNS = verify.DEFAULT_REFERENCE      # run1=tasks
DEFAULT_SUMMARY = f"analysis/{REGISTERED_RUN_ID}/summary.json"
DEFAULT_VERIFY_SUMMARY = "analysis/verify/summary.json"
REFERENCE, TEST = verify.REFERENCE, verify.TEST
DATA_LABELS = {REFERENCE: "기준 데이터", TEST: "사후 데이터"}
NO_COMPRESSION = ask.NO_COMPRESSION
# KV conditions from no compression to the most compressed (the page's order)
KV_ORDER = ("f16-f16", "q8_0-q8_0", "q8_0-q4_0", "q4_0-f16", "f16-q4_0", "q4_0-q4_0")
SCENARIO_ORDER = tuple(s.value for s in Scenario)
PREFIX = "window.DEMO_DATA = "
HEADER = ("// 시연 페이지 자료: python -m memcliff export-demo (memcliff/demo_export.py)가 "
          "만든 파일. 손으로 고치지 마세요.\n")
# keys of window.DEMO_DATA that demo/app.js reads, per object (tests/test_demo_export.py
# checks that every object has them and that app.js names them; the data has a few more)
PAGE_KEYS = {
    "top": ("schema", "rules", "sources", "conditions", "trials", "tasks", "lengths", "metrics"),
    "rules": ("conf_threshold", "literal_scenarios", "short_length", "fit_gpu_gib",
              "reserve_gib", "reserve_range_gib", "reliable_threshold", "max_length",
              "correct_per_length", "excerpt_chars", "helpful_min_recall",
              "helpful_max_warn_rate"),
    "source_run": ("run_id", "label", "n_valid", "n_selected"),
    "condition": ("run_id", "n_wrong"),
    "trial": ("id", "run_id", "data", "job", "rotation", "model_id", "kv", "scenario", "length",
              "depth", "rep", "task", "output", "correct", "failure", "check", "evidence",
              "evidence_total", "guidance", "f16", "short"),
    "check": verify.CHECK_KEYS,
    "evidence": ("line", "lines"),
    "segment": ("line", "text", "cut_left", "cut_right"),
    "result": ("run_id", "data", "rotation", "kv", "output", "extracted", "correct", "failure",
               "confidence", "warn", "trial"),
    "task": ("id", "model_id", "scenario", "length", "depth", "rep", "question", "answer",
             "excerpt", "results", "short_results"),
    "excerpt": ("found", "needle_line", "doc_chars", "doc_lines", "lines"),
    "length_row": ("model_id", "kv", "fit", "reliable"),
    "fit": ("doc_length", "lo", "hi", "extrapolated", "capped"),
    "reliable": ("scenario", "length", "reliable_lo", "reliable_hi", "censored", "stop_reason"),
    "metrics": ("source", "path", "created", "sections"),
    "section": ("data", "label", "runs", "missing", "groups"),
    "metrics_run": ("run_id", "tasks_dir", "status", "n_valid"),
    "group": ("group_by", "group", "n", "n_warn", "warn_rate", "warn_rate_ci", "n_wrong",
              "n_target", "n_caught", "recall", "recall_ci", "n_caught_wrong",
              "recall_all_wrong", "precision", "precision_ci", "false_alarm_rate",
              "false_alarm_rate_ci", "auc", "length_comparisons", "stages", "verdicts"),
    "comparison": ("role", "rule", "targets", "n_warn", "warn_rate", "n_targets", "caught",
                   "recall", "recall_ci", "length_recall", "length_recall_ci",
                   "recall_minus_length", "recall_minus_length_ci"),
    "stages": ("n_absent_wrong", "n_low_confidence_wrong", "n_over_reliable"),
    "verdicts": ("helpful", "confidence_beats_length"),
}


class DemoExportError(ValueError):
    """The demo data cannot be made from these inputs (message for the user)."""


# ---------------------------------------------------------------- small helpers
def data_of(run_id: str) -> str:
    """REFERENCE for the registered run (the data the threshold was set on), else TEST."""
    return REFERENCE if run_id == REGISTERED_RUN_ID else TEST


def kv_rank(kv: str) -> tuple:
    return (KV_ORDER.index(kv), kv) if kv in KV_ORDER else (len(KV_ORDER), kv)


def scenario_rank(scenario: str) -> tuple:
    return ((SCENARIO_ORDER.index(scenario), scenario) if scenario in SCENARIO_ORDER
            else (len(SCENARIO_ORDER), scenario))


def pick_order(run_id: str, trial: str) -> str:
    """The order correct answers are picked in: sha256 of "<run id>|<trial key>"."""
    return hashlib.sha256(f"{run_id}|{trial}".encode("utf-8")).hexdigest()


def _missing(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def _opt_bool(v) -> bool | None:
    return None if _missing(v) else bool(v)


def _opt_int(v) -> int | None:
    return None if _missing(v) else int(v)


def _conf(v) -> float | None:
    return None if _missing(v) else round(float(v), CONF_DIGITS)


def prompt_question(prompt: str) -> str:
    """The question of a task prompt: between the blank line after the document and
    ANSWER_INSTRUCTION (as verify.prompt_document cuts the document)."""
    end = prompt.rfind(ANSWER_INSTRUCTION)
    if end < 0:
        raise ValueError("not a task prompt: no answer instruction in it")
    cut = prompt.rfind("\n\n", 0, end)
    return prompt[cut + 2 if cut >= 0 else 0:end].strip()


# ---------------------------------------------------------------- selection
def select_trials(df: pd.DataFrame, per_length: int = CORRECT_PER_LENGTH) -> list:
    """Index labels of the trials to show: per (run_id, combo, kv, scenario) every wrong
    answer, and per length the `per_length` correct answers first in pick_order."""
    keep = []
    for _, part in df.groupby(["run_id", "combo", "kv", "scenario"], sort=True):
        correct = part["correct"].astype(bool)
        keep += part.index[~correct].tolist()
        for _, p in part[correct].groupby("length", sort=True):
            order = sorted(p.index, key=lambda i: pick_order(p.at[i, "run_id"], p.at[i, "trial"]))
            keep += order[:per_length]
    return sorted(keep)


# ---------------------------------------------------------------- text cuts
def _snap_left(text: str, a: int) -> int:
    """A left cut at a moved forward past the next whitespace (at most SNAP_CHARS away), so
    no word is cut; unchanged at a word start or without whitespace nearby."""
    if a <= 0:
        return 0
    if a >= len(text) or text[a - 1].isspace():
        return min(a, len(text))
    for j in range(a, min(len(text), a + SNAP_CHARS)):
        if text[j].isspace():
            return j + 1
    return a


def _snap_right(text: str, b: int) -> int:
    """A right cut at b moved back to the whitespace before it (at most SNAP_CHARS away)."""
    if b >= len(text):
        return len(text)
    if b <= 0 or text[b].isspace():
        return max(b, 0)
    for j in range(b - 1, max(0, b - SNAP_CHARS) - 1, -1):
        if text[j].isspace():
            return j
    return b


def clip(text: str, start: int, end: int) -> dict:
    """text[start:end], each cut moved to a space nearby: {"text", "cut_left", "cut_right"}."""
    a = _snap_left(text, max(0, start))
    b = max(a, _snap_right(text, min(len(text), end)))
    return {"text": text[a:b], "cut_left": a > 0, "cut_right": b < len(text)}


def clip_evidence(evidence: Sequence[Mapping], value: str) -> list[dict]:
    """verify.evidence_lines items cut for the page: {"line", "lines": segments}, the evidence
    line cut to EVIDENCE_CHARS around the value, the line before it to its last and the line
    after it to its first CONTEXT_CHARS characters."""
    out = []
    needle = (value or "").lower()
    for e in evidence:
        lines = []
        for c in e["context"]:
            text = c["text"]
            if c["line"] == e["line"]:
                at = max(0, text.lower().find(needle))
                seg = clip(text, at - EVIDENCE_CHARS, at + len(needle) + EVIDENCE_CHARS)
            elif c["line"] < e["line"]:
                seg = clip(text, len(text) - CONTEXT_CHARS, len(text))
            else:
                seg = clip(text, 0, CONTEXT_CHARS)
            lines.append({"line": c["line"], **seg})
        out.append({"line": e["line"], "lines": lines})
    return out


def _line_offsets(document: str) -> list[tuple[int, str]]:
    """(start offset, text without its line break) of each line, numbered as str.splitlines
    numbers them (verify.evidence_lines)."""
    out, pos = [], 0
    for raw in document.splitlines(keepends=True):
        out.append((pos, raw.splitlines()[0] if raw.splitlines() else ""))
        pos += len(raw)
    return out


def needle_span(document: str, answer: str, depth: float, scenario: str) -> tuple[int, int] | None:
    """Where the needle is: the answer's occurrence (case-insensitive) nearest depth x the
    document's length; S6 (a log line): that whole line. None if the answer is not there."""
    low, value = document.lower(), answer.lower()
    if not value:
        return None
    hits, at = [], low.find(value)
    while at >= 0:
        hits.append(at)
        at = low.find(value, at + 1)
    if not hits:
        return None
    target = depth * len(document)
    at = min(hits, key=lambda h: (abs(h - target), h))
    start, end = at, at + len(value)
    if scenario == Scenario.S6.value:
        start = max(document.rfind("\n", 0, at) + 1, 0)
        nl = document.find("\n", end)
        end = len(document) if nl < 0 else nl
    return start, end


def excerpt(document: str, answer: str, depth: float, scenario: str,
            chars: int = EXCERPT_CHARS) -> dict:
    """The document around the needle (needle_span, `chars` before and after it; the whole
    document never): {"found", "needle_line", "doc_chars", "doc_lines", "lines": segments}.
    Without the answer in it: its first 2 x `chars` characters, found False."""
    lines = _line_offsets(document)
    span = needle_span(document, answer, depth, scenario)
    lo, hi = (span[0] - chars, span[1] + chars) if span else (0, 2 * chars)
    a = _snap_left(document, max(0, lo))
    b = max(a, _snap_right(document, min(len(document), hi)))
    segments, needle_line = [], None
    for i, (start, text) in enumerate(lines):
        stop = start + len(text)
        if span and needle_line is None and start <= span[0] <= stop:
            needle_line = i + 1
        if stop < a or start >= b:
            continue
        s, e = max(a, start) - start, min(b, stop) - start
        if s == e and s > 0:            # only the line break of a line before the window
            continue
        segments.append({"line": i + 1, "text": text[s:e], "cut_left": s > 0,
                         "cut_right": e < len(text)})
    return {"found": span is not None, "needle_line": needle_line, "doc_chars": len(document),
            "doc_lines": len(lines), "lines": segments}


# ---------------------------------------------------------------- runs
def _load_run(results_dir: Path, base_dir: Path, run_id: str, tasks_dir: str,
              table: Mapping | None) -> tuple[dict, list[dict], pd.DataFrame]:
    """(run info, trial records, checked trials) of results_dir/run_id: the valid trials as
    analysis.load_all scores them, each with the check of verify.check_trials (as
    analyze-verify reads a run: check 3 only for job folders run with rotation on)."""
    run_dir = Path(results_dir) / run_id
    if not run_dir.is_dir():
        raise DemoExportError(f"{run_dir} not found (--results-dir, --run {run_id}=...)")
    df = load_all([run_dir], Path(base_dir) / tasks_dir).df
    if not len(df):
        raise DemoExportError(f"no valid trial in {run_dir}")
    rotation = {job: rotation_of(_job_meta(run_dir / job))
                for job in sorted(df["job"].unique())}
    reliable_by_job = {job: table if rot == ROTATION_ON else None for job, rot in rotation.items()}
    checked = verify.check_trials(df, Path(base_dir) / tasks_dir, reliable_by_job)
    keys = ("job", "combo", "kv", "scenario", "length", "depth_idx", "rep")
    checks = {tuple(r[k] for k in keys): {k: r[k] for k in verify.CHECK_KEYS}
              for r in checked.to_dict("records")}
    records = []
    for r in df.to_dict("records"):
        c = checks[tuple(r[k] for k in keys)]
        records.append({
            "run_id": run_id, "tasks_dir": tasks_dir, "job": r["job"],
            "rotation": rotation[r["job"]], "trial": r["trial"], "task_key": r["task_key"],
            "combo": r["combo"], "model_id": r["model_id"], "kv": r["kv"],
            "scenario": r["scenario"], "length": int(r["length"]),
            "depth_idx": int(r["depth_idx"]), "depth": float(r["depth"]), "rep": int(r["rep"]),
            "output": r["output"] if isinstance(r["output"], str) else "",
            "top2": r["top2"], "correct": bool(r["correct"]), "failure": r["failure"],
            "check": {"refusal": bool(c["refusal"]),
                      "extracted": None if _missing(c["extracted"]) else c["extracted"],
                      "absent": _opt_bool(c["absent"]), "confidence": _conf(c["confidence"]),
                      "low_confidence": _opt_bool(c["low_confidence"]),
                      "reliable_length": _opt_int(c["reliable_length"]),
                      "over_reliable": _opt_bool(c["over_reliable"]), "warn": bool(c["warn"])}})
    jobs = [{"job": job, "rotation": rot, "length_check": reliable_by_job[job] is not None}
            for job, rot in rotation.items()]
    info = {"run_id": run_id, "tasks_dir": tasks_dir, "data": data_of(run_id),
            "label": DATA_LABELS[data_of(run_id)], "n_valid": len(records), "jobs": jobs}
    return info, records, checked


def _result(r: Mapping, trial_id: str | None) -> dict:
    """One recorded answer of a task, as the comparison view shows it."""
    c = r["check"]
    return {"run_id": r["run_id"], "data": data_of(r["run_id"]), "job": r["job"],
            "rotation": r["rotation"], "kv": r["kv"], "length": r["length"],
            "output": r["output"], "extracted": c["extracted"], "correct": r["correct"],
            "failure": r["failure"], "confidence": c["confidence"], "refusal": c["refusal"],
            "absent": c["absent"], "low_confidence": c["low_confidence"], "warn": c["warn"],
            "trial": trial_id}


def _trial_id(r: Mapping) -> str:
    return f"{r['run_id']}|{r['trial']}"


def _task_id(tasks_dir: str, key: str) -> str:
    return f"{tasks_dir}|{key}"


# ---------------------------------------------------------------- metrics and lengths
def _section_groups(groups: Sequence[Mapping]) -> list[dict]:
    return [{k: v for k, v in g.items() if k != "data"} for g in groups if g.get("n")]


def _section_missing(data: str, runs: Sequence[Mapping]) -> list[str]:
    """What the post-hoc section lacks of the plan's test data (verify.missing_parts: the
    verdicts are provisional when not []); [] for the reference data."""
    return verify.missing_parts({"runs": list(runs)}) if data == TEST else []


def metrics_from_summary(summary: Mapping, path: str) -> dict:
    """The warning metrics of an analyze-verify summary.json, as written, and per section what
    it lacks of the plan's test data (from its runs' loaded job folders)."""
    sections = []
    for data in (REFERENCE, TEST):
        sec = summary.get(data) or {}
        runs = [{"run_id": r.get("run_id"), "tasks_dir": r.get("tasks_dir"),
                 "status": r.get("status"), "n_valid": r.get("n_valid")}
                for r in sec.get("runs") or []]
        sections.append({"data": data, "label": DATA_LABELS[data], "runs": runs,
                         "missing": _section_missing(data, sec.get("runs") or []),
                         "groups": _section_groups(sec.get("groups") or [])})
    return {"source": "analyze-verify", "path": path, "created": summary.get("created"),
            "sections": sections}


def metrics_computed(checked: Mapping[str, Sequence[pd.DataFrame]],
                     infos: Sequence[Mapping], reps: int, seed: int) -> dict:
    """The warning metrics computed here by verify.group_rows (the functions analyze-verify
    uses) on the checked trials of the exported runs, per data set, and what the post-hoc
    section lacks of the plan's test data."""
    sections = []
    for data in (REFERENCE, TEST):
        frames = list(checked.get(data) or [])
        frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        mine = [i for i in infos if i["data"] == data]
        runs = [{"run_id": i["run_id"], "tasks_dir": i["tasks_dir"], "status": verify.OK,
                 "n_valid": i["n_valid"]} for i in mine]
        loaded = [{"run_id": i["run_id"], "status": verify.OK, "jobs": i["jobs"]} for i in mine]
        sections.append({"data": data, "label": DATA_LABELS[data], "runs": runs,
                         "missing": _section_missing(data, loaded),
                         "groups": _section_groups(verify.group_rows(frame, data, reps, seed))})
    return {"source": "export-demo", "path": None, "created": None, "sections": sections}


def two_lengths(summary: Mapping, table: Mapping) -> list[dict]:
    """Per (combo, kv): the document tokens that fit a FIT_GPU_GIB GPU (summary.json
    fit_lengths at RESERVE_GIB; lo, hi at the RESERVE_RANGE_GIB reserves; capped: the fit
    reached the experiment's ctx, so at least that long) and the reliable lengths of the
    table check 3 uses, per scenario."""
    fits: dict[tuple, dict] = {}
    for f in summary.get("fit_lengths") or []:
        if float(f.get("gpu_gib", -1)) == FIT_GPU_GIB:
            fits.setdefault((f["combo"], f["kv"]), {})[float(f["reserve_gib"])] = f
    lengths = table.get("lengths") or {}
    keys = set(fits) | {(c, kv) for c, kvs in lengths.items() for kv in kvs}
    rows = []
    for combo, kv in sorted(keys, key=lambda k: (k[0], kv_rank(k[1]))):
        by = fits.get((combo, kv), {})
        main = by.get(float(RESERVE_GIB))
        fit = None
        if main is not None:
            small, large = by.get(float(max(RESERVE_RANGE_GIB))), by.get(float(min(RESERVE_RANGE_GIB)))
            fit = {"doc_length": int(main["doc_length"]), "ctx": int(main["ctx"]),
                   "lo": int(small["doc_length"]) if small else None,
                   "hi": int(large["doc_length"]) if large else None,
                   "extrapolated": any(bool(f.get("extrapolated")) for f in by.values()),
                   "capped": int(main["ctx"]) >= CTX_SIZE}
        reliable = [{"scenario": sc, "length": row.get("length"),
                     "reliable_lo": row.get("reliable_lo"), "reliable_hi": row.get("reliable_hi"),
                     "censored": bool(row.get("censored")), "stop_reason": row.get("stop_reason")}
                    for sc, row in sorted((lengths.get(combo) or {}).get(kv, {}).items(),
                                          key=lambda x: scenario_rank(x[0]))]
        model = COMBOS[combo].model.id if combo in COMBOS else None
        rows.append({"combo": combo, "model_id": model, "kv": kv, "fit": fit,
                     "reliable": reliable})
    return rows


# ---------------------------------------------------------------- the data
def build_demo_data(results_dir: Path, runs: Sequence[tuple[str, str]], *,
                    summary: Mapping, summary_path: str,
                    verify_summary: Mapping | None = None, verify_summary_path: str | None = None,
                    base_dir: Path = Path("."), table: Mapping | None = None,
                    reps: int = BOOTSTRAP_REPS, seed: int = SEED) -> dict:
    """window.DEMO_DATA of the runs (run id, task folder relative to base_dir): module
    docstring. summary: run1's analyze summary.json (fit lengths); verify_summary: an
    analyze-verify summary.json (its metrics), or None (computed here)."""
    if not runs:
        raise DemoExportError("no run to export (--run RUN=TASKS)")
    if len({r for r, _ in runs}) != len(runs):
        raise DemoExportError("a run is given twice")
    table = verify.load_reliable_table() if table is None else table
    infos, records, checked = [], [], {REFERENCE: [], TEST: []}
    for run_id, tasks_dir in runs:
        info, recs, chk = _load_run(Path(results_dir), Path(base_dir), run_id, tasks_dir, table)
        infos.append(info)
        records += recs
        checked[info["data"]].append(chk)
    run_rank = {run_id: i for i, (run_id, _) in enumerate(runs)}
    order = lambda r: (run_rank[r["run_id"]], r["combo"], kv_rank(r["kv"]),
                       scenario_rank(r["scenario"]), r["length"], r["depth_idx"], r["rep"])
    records.sort(key=order)
    frame = pd.DataFrame([{k: r[k] for k in ("run_id", "combo", "kv", "scenario", "length",
                                             "trial", "correct")} for r in records])
    chosen = [records[i] for i in select_trials(frame)]
    chosen.sort(key=order)
    chosen_ids = {_trial_id(r) for r in chosen}

    by_task: dict[tuple, list[dict]] = {}
    for r in records:
        by_task.setdefault((r["tasks_dir"], r["task_key"]), []).append(r)

    def same_task(r: Mapping, key: str) -> list[dict]:
        return by_task.get((r["tasks_dir"], key), [])

    def summary_of(r: Mapping | None) -> dict | None:
        if r is None:
            return None
        return _result(r, _trial_id(r) if _trial_id(r) in chosen_ids else None)

    def short_key(r: Mapping) -> str | None:
        if r["length"] <= SHORT_LENGTH:
            return None
        return task_key(r["model_id"], r["scenario"], SHORT_LENGTH, r["depth_idx"], r["rep"])

    # documents of the chosen trials' tasks, one task file at a time
    needed: dict[tuple, set] = {}
    for r in chosen:
        needed.setdefault((r["tasks_dir"], r["model_id"], r["scenario"]), set()).add(r["task_key"])
    docs: dict[tuple, dict] = {}
    for (tasks_dir, model_id, scenario), keys in sorted(needed.items()):
        path = Path(base_dir) / tasks_dir / model_id / f"{scenario}.jsonl"
        for t in read_tasks(path):
            if t.key in keys:
                docs[(tasks_dir, t.key)] = {"document": verify.prompt_document(t.prompt),
                                            "question": prompt_question(t.prompt),
                                            "answer": t.answer}
        missing = keys - {k for d, k in docs if d == tasks_dir}
        if missing:
            raise DemoExportError(f"task {sorted(missing)[0]} is not in {path}")

    trials, tasks = [], {}
    for r in chosen:
        tid = _task_id(r["tasks_dir"], r["task_key"])
        doc = docs[(r["tasks_dir"], r["task_key"])]
        # check() again for its evidence lines (check_trials keeps none); checks 1 and 2 and
        # the value do not depend on the length table
        c = verify.check(scenario=r["scenario"], document=doc["document"], output=r["output"],
                         top2=r["top2"], doc_tokens=r["length"], combo=r["combo"], kv=r["kv"],
                         reliable=None)
        if (c["extracted"], c["warn"]) != (r["check"]["extracted"], r["check"]["warn"]):
            raise DemoExportError(f"{_trial_id(r)}: check() differs from check_trials()")
        siblings = same_task(r, r["task_key"])
        f16 = None
        if r["kv"] != NO_COMPRESSION:
            f16s = [s for s in siblings if s["kv"] == NO_COMPRESSION]
            f16 = next((s for s in f16s if s["run_id"] == r["run_id"]), f16s[0] if f16s else None)
        sk = short_key(r)
        short = None
        if sk is not None:
            short = next((s for s in same_task(r, sk)
                          if s["run_id"] == r["run_id"] and s["kv"] == r["kv"]), None)
        trials.append({
            "id": _trial_id(r), "run_id": r["run_id"], "data": data_of(r["run_id"]),
            "job": r["job"], "rotation": r["rotation"], "combo": r["combo"],
            "model_id": r["model_id"], "kv": r["kv"], "scenario": r["scenario"],
            "length": r["length"], "depth_idx": r["depth_idx"], "depth": r["depth"],
            "rep": r["rep"], "task": tid, "output": r["output"], "correct": r["correct"],
            "failure": r["failure"], "check": r["check"],
            "evidence": clip_evidence(c["evidence"], c["extracted"] or ""),
            "evidence_total": c["evidence_total"],
            "guidance": ask.guidance(r["check"], r["kv"], document_tokens=r["length"],
                                     own_server=True),
            "f16": summary_of(f16), "short": summary_of(short)})
        if tid not in tasks:
            sk_rows = same_task(r, sk) if sk else []
            rank = lambda s: (run_rank[s["run_id"]], kv_rank(s["kv"]), s["job"])
            tasks[tid] = {
                "id": tid, "tasks_dir": r["tasks_dir"], "task_key": r["task_key"],
                "model_id": r["model_id"], "scenario": r["scenario"], "length": r["length"],
                "depth_idx": r["depth_idx"], "depth": r["depth"], "rep": r["rep"],
                "question": doc["question"], "answer": doc["answer"],
                "excerpt": excerpt(doc["document"], doc["answer"], r["depth"], r["scenario"]),
                "results": [summary_of(s) for s in sorted(siblings, key=rank)],
                "short_task": _task_id(r["tasks_dir"], sk) if sk else None,
                "short_results": ([summary_of(s) for s in sorted(sk_rows, key=rank)]
                                  if sk else None)}

    conditions = []
    for r in records:
        key = (r["run_id"], r["combo"], r["kv"], r["scenario"])
        if not conditions or conditions[-1]["_key"] != key:
            conditions.append({"_key": key, "run_id": r["run_id"], "data": data_of(r["run_id"]),
                               "combo": r["combo"], "kv": r["kv"], "scenario": r["scenario"],
                               "n": 0, "n_wrong": 0, "n_selected": 0})
        cond = conditions[-1]
        cond["n"] += 1
        cond["n_wrong"] += not r["correct"]
        cond["n_selected"] += _trial_id(r) in chosen_ids
    for cond in conditions:
        del cond["_key"]
    for info in infos:
        info["n_selected"] = sum(t["run_id"] == info["run_id"] for t in trials)

    if verify_summary is not None:
        metrics = metrics_from_summary(verify_summary, verify_summary_path)
    else:
        metrics = metrics_computed(checked, infos, reps, seed)
    return {
        "schema": SCHEMA,
        "rules": {"conf_threshold": verify.CONF_THRESHOLD,
                  "literal_scenarios": list(verify.LITERAL_SCENARIOS),
                  "short_length": SHORT_LENGTH, "fit_gpu_gib": FIT_GPU_GIB,
                  "reserve_gib": RESERVE_GIB, "reserve_range_gib": list(RESERVE_RANGE_GIB),
                  "reliable_threshold": verify.RELIABLE_THRESHOLD,
                  "lengths": list(LENGTHS), "depths": list(DEPTHS), "max_length": LENGTHS[-1],
                  "correct_per_length": CORRECT_PER_LENGTH, "excerpt_chars": EXCERPT_CHARS,
                  "evidence_chars": EVIDENCE_CHARS, "split_max_tokens": ask.SPLIT_MAX_TOKENS,
                  "registered_fix": ask.REGISTERED_FIX,
                  "registered_fix_counts": ask.REGISTERED_FIX_COUNTS,
                  "helpful_min_recall": float(verify.HELPFUL_MIN_RECALL),
                  "helpful_max_warn_rate": float(verify.HELPFUL_MAX_WARN_RATE)},
        "sources": {"runs": infos, "analysis_summary": summary_path,
                    "analysis_run_id": summary.get("run_id"),
                    "reliable_table": {k: table.get(k) for k in ("source", "run_id", "threshold")},
                    "verify_summary": verify_summary_path if verify_summary is not None else None},
        "conditions": conditions,
        "trials": trials,
        "tasks": tasks,
        "lengths": two_lengths(summary, table),
        "metrics": metrics,
    }


def render(data: Mapping) -> str:
    """The text of the data file: HEADER, then `window.DEMO_DATA = <JSON>;` (keys sorted;
    U+2028 / U+2029 escaped so the file is a valid script in every browser)."""
    text = json.dumps(_jsonable(data), ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)
    text = text.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    return f"{HEADER}{PREFIX}{text};\n"


def parse(text: str) -> dict:
    """window.DEMO_DATA of a data file's text (render's inverse)."""
    at = text.find(PREFIX)
    if at < 0 or not text.rstrip().endswith(";"):
        raise ValueError(f"not a demo data file (no {PREFIX.strip()!r})")
    return json.loads(text[at + len(PREFIX):text.rstrip().rfind(";")])


def _read_json(path: Path, what: str) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise DemoExportError(f"{path} not found ({what})") from None
    except json.JSONDecodeError as e:
        raise DemoExportError(f"{path} is not valid JSON ({what}): {e}") from None


def export_demo(results_dir: Path, out: Path, runs: Sequence[tuple[str, str]] = DEFAULT_RUNS, *,
                summary_path: Path, verify_summary_path: Path | None = None,
                base_dir: Path = Path("."), table: Mapping | None = None,
                reps: int = BOOTSTRAP_REPS, seed: int = SEED,
                max_bytes: int = MAX_BYTES) -> dict:
    """Write the demo data file `out` (render of build_demo_data) and return the data.
    summary_path: run1's analyze summary.json; verify_summary_path: an analyze-verify
    summary.json whose metrics to show (None: computed here). DemoExportError if an input is
    missing or the file would be larger than max_bytes (nothing written then)."""
    summary = _read_json(summary_path, "the run1 analyze summary: fit lengths")
    if summary.get("run_id") != REGISTERED_RUN_ID:
        raise DemoExportError(f"{summary_path} is the analysis of {summary.get('run_id')!r}, "
                              f"not {REGISTERED_RUN_ID}: the fit lengths come from run1")
    vsum = None
    if verify_summary_path is not None:
        vsum = _read_json(verify_summary_path, "the analyze-verify summary")
    data = build_demo_data(results_dir, runs, summary=summary, summary_path=str(summary_path),
                           verify_summary=vsum,
                           verify_summary_path=None if vsum is None else str(verify_summary_path),
                           base_dir=base_dir, table=table, reps=reps, seed=seed)
    text = render(data)
    size = len(text.encode("utf-8"))
    if size > max_bytes:
        raise DemoExportError(f"the demo data would be {size:,} bytes, more than {max_bytes:,}: "
                              "export fewer runs")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    return data


def report_lines(data: Mapping, out: Path) -> list[str]:
    """What export-demo prints."""
    size = Path(out).stat().st_size
    lines = [f"시연 자료: {out} ({size / 1e6:.2f} MB, 상한 {MAX_BYTES / 1e6:.0f} MB)"]
    for info in data["sources"]["runs"]:
        n_wrong = sum(c["n_wrong"] for c in data["conditions"] if c["run_id"] == info["run_id"])
        lines.append(f"  {info['run_id']} ({info['tasks_dir']}, {info['label']}): 유효 시도 "
                     f"{info['n_valid']}개 중 {info['n_selected']}개 (오답 {n_wrong}개 전부 + 맞은 "
                     f"답 길이별 {CORRECT_PER_LENGTH}개)")
    m = data["metrics"]
    source = (f"analyze-verify 결과 ({m['path']})" if m["source"] == "analyze-verify"
              else "이 명령이 verify 함수로 계산")
    lines.append(f"  둘러보기 시도 {len(data['trials'])}개, 같은 질문 비교 과제 {len(data['tasks'])}개, "
                 f"두 길이 모델·압축 {len(data['lengths'])}개, 경고 성적: {source}")
    return lines
