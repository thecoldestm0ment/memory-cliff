"""Answer checks for long documents (docs/verifier_plan.md) and their evaluation.

The rules were fixed on the registered run1 data before any post-hoc run was seen
(docs/verifier_plan.md, commit 83fd2c8); this module does not change them.

check(): three checks of one answer. None of them needs the true answer.
1. String check, literal scenarios only (LITERAL_SCENARIOS: S2, S3, S3c, S6, S7): the value
   scoring grades (scoring.extract_value) is not in the document -> "absent". Compared as
   scoring compares a value with the answer: lowercase (S3c: normalize_s3c of both sides), as
   a substring.
2. Confidence: the mean over the generated tokens of (top-1 - top-2 probability), the third
   value of analysis._margins; at most CONF_THRESHOLD (0.79, the 10th percentile of the 5,800
   valid run1 trials) -> "low_confidence".
3. Length: the document (doc_tokens) is longer than the reliable length run1 measured for the
   same combo, KV condition and scenario (success rate 90 %, memcliff/data/reliable_lengths.json)
   -> "over_reliable". Shown only, never part of the warning; nothing for a condition run1 did
   not measure (S7, rotation off, ...).
warn = 1 or 2. A refusal (nothing extracted; S1: scoring's refusal patterns) is reported on its
own. The evidence lines are the first EVIDENCE_MAX_LINES lines holding the value;
evidence_total counts all of them.

analyze_verify(): the metrics of docs/verifier_plan.md, all descriptive (no test):
- each run's valid trials are read and scored by analysis.load_all (job folders phase<N>), and
  check() runs on each with the document of its task prompt; check 3 is left out for a job
  folder run with attention rotation off (posthoc.rotation_of);
- warn rate, recall of the wrong answers that are not refusals (the main recall; refusals and
  wrong answers in all are counted too), precision (wrong answers, refusals included, among the
  warnings) and false-alarm rate (warnings among the correct answers), each with a slot
  bootstrap 95 % interval: slot = (depth_idx, rep), BOOTSTRAP_REPS resamples of the slots from
  np.random.default_rng(SEED) (as analysis.slot_bootstrap_ci; a resample without any trial in
  the denominator is skipped);
- AUC of the confidence for the wrong answers that are not refusals against the correct ones
  (a lower confidence counts as "wrong"; ties 1/2);
- the length rule: as many warnings as a rule gives, to the longest documents first (trials of
  one length in random order: the expected count), its recall and the difference (rule -
  length rule), with slot bootstrap intervals (LENGTH_COMPARISONS). The primary comparison
  (docs/verifier_plan.md, 명확화) is the confidence rule alone (check 2) at its own warn rate,
  over the wrong answers that are not refusals; the full warning (check 1 or 2) and recall
  over all wrong answers are secondary;
- the two verdicts fixed in the plan: "helpful" (the warning's recall >= 50 % and warn rate
  <= 20 %) and "confidence beats length" (the primary comparison: the confidence rule catches
  more than the length rule); the summary's verdicts say whether they rest on the whole test
  data of the plan ("complete": every job folder of PLANNED_JOBS loaded; "missing": the
  planned job folders not loaded, as "run_post/phase15", and any other run asked for but not
  read; "missing_runs": the runs asked for but not run or not readable) and the console marks
  them provisional (일부 run만 — 잠정) when not; the reference runs' verdicts are shown as a
  reference only (the rules were set on that data);
- for the test runs pooled ("all"), per run and per model (model id); the reference runs
  (run1, "the data the rules were set on") the same way, reported apart.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from memcliff.analysis import (
    BOOTSTRAP_REPS, MAIN_THRESHOLD, AnalysisError, _jsonable, _margins, load_all,
)
from memcliff.config import (
    DEFAULT_TASKS_DIR, POSTHOC_BATCH12_PHASES, REGISTERED_RUN_ID, REPLICATION_PHASES,
    REPLICATION_TASKS_DIR, ROTATION_OFF_PHASES, SEED, Scenario,
)
from memcliff.posthoc import ROTATION_ON, _job_meta, rotation_of
from memcliff.scoring import extract_value, is_refusal, normalize, normalize_s3c
from memcliff.tasks import ANSWER_INSTRUCTION, read_tasks

PLAN = "docs/verifier_plan.md"
CONF_THRESHOLD = 0.79
LITERAL_SCENARIOS = ("S2", "S3", "S3c", "S6", "S7")
EVIDENCE_MAX_LINES = 5
RELIABLE_THRESHOLD = MAIN_THRESHOLD          # run1 reliable lengths at a 90 % success rate
RELIABLE_TABLE = Path(__file__).resolve().parent / "data" / "reliable_lengths.json"
HELPFUL_MIN_RECALL = Fraction(1, 2)
HELPFUL_MAX_WARN_RATE = Fraction(1, 5)
POST_RUN_ID, ROTATION_RUN_ID, REPLICATION_RUN_ID = "run_post", "run_rot", "run_rep2"
DEFAULT_RUNS = ((POST_RUN_ID, DEFAULT_TASKS_DIR), (ROTATION_RUN_ID, DEFAULT_TASKS_DIR),
                (REPLICATION_RUN_ID, REPLICATION_TASKS_DIR))
# The test data of docs/verifier_plan.md (시험 데이터), from config: the job folders each test
# run holds when every post-hoc phase of batches 1-2 (POSTHOC_BATCH12_PHASES; later batches
# are not test data) has run. run_rot: the rotation-off phases of batches 1-2 (not batch 4's
# 24, run_rot4), run_rep2: the replication phases (task set tasks_rep2), run_post: the other
# post-hoc phases (10, 11 of batch 1 and 15, 16 of batch 2). The verdicts are final only when
# all of them are loaded.
PLANNED_JOBS: dict[str, tuple[str, ...]] = {
    POST_RUN_ID: tuple(f"phase{n}" for n in POSTHOC_BATCH12_PHASES
                       if n not in ROTATION_OFF_PHASES and n not in REPLICATION_PHASES),
    ROTATION_RUN_ID: tuple(f"phase{n}" for n in ROTATION_OFF_PHASES
                           if n in POSTHOC_BATCH12_PHASES),
    REPLICATION_RUN_ID: tuple(f"phase{n}" for n in REPLICATION_PHASES),
}
DEFAULT_REFERENCE = ((REGISTERED_RUN_ID, DEFAULT_TASKS_DIR),)
OK, NOT_RUN, ERROR = "ok", "not run", "error"
TEST, REFERENCE = "test", "reference"
DATA_LABELS = {TEST: "시험 데이터 (사후 실행)", REFERENCE: "기준을 정한 데이터"}
# chat-template openings of the user turn in task prompts (tasks.make_prompt through
# llama-server /apply-template): Llama 3.1, Gemma 3
USER_TURN_MARKERS = ("<|start_header_id|>user<|end_header_id|>\n\n", "<start_of_turn>user\n")
CHECK_KEYS = ("refusal", "extracted", "absent", "confidence", "low_confidence",
              "reliable_length", "over_reliable", "warn")
TRIAL_KEYS = ("run_id", "job", "combo", "kv", "model_id", "scenario", "length", "depth_idx",
              "rep", "correct", "failure")
# Length-rule comparisons (rule, targets): rule "confidence" = check 2 alone, "warning" = check
# 1 or 2; targets "non_refusal_wrong" or "all_wrong". The first is the primary one (verdict
# "confidence beats length", docs/verifier_plan.md 명확화), the others are secondary.
PRIMARY, SECONDARY = "primary", "secondary"
LENGTH_COMPARISONS = (("confidence", "non_refusal_wrong"), ("warning", "non_refusal_wrong"),
                      ("confidence", "all_wrong"), ("warning", "all_wrong"))
RULE_LABELS = {"confidence": "확신도 규칙만 (2단계)", "warning": "경고 전체 (1단계 또는 2단계)"}
# metrics.csv: per group one primary row (every metric, the primary comparison, verdicts) and
# one secondary row per secondary comparison (the comparison columns only)
METRIC_COLS = (
    "data", "group_by", "group", "role", "comparison", "rule", "targets",
    "n", "n_slots", "n_warn", "warn_rate", "warn_rate_lo", "warn_rate_hi", "n_wrong",
    "n_refusal", "n_target", "n_caught", "recall", "recall_lo", "recall_hi", "n_caught_wrong",
    "recall_all_wrong", "recall_all_wrong_lo", "recall_all_wrong_hi", "precision",
    "precision_lo", "precision_hi", "n_correct", "n_false_alarm", "false_alarm_rate",
    "false_alarm_rate_lo", "false_alarm_rate_hi", "auc", "auc_all_wrong", "n_no_confidence",
    "rule_n_warn", "rule_warn_rate", "rule_n_targets", "rule_caught", "rule_recall",
    "rule_recall_lo", "rule_recall_hi", "length_caught", "length_recall", "length_recall_lo",
    "length_recall_hi", "recall_minus_length", "recall_minus_length_lo",
    "recall_minus_length_hi", "n_string_check", "n_absent", "n_absent_wrong",
    "n_low_confidence", "n_low_confidence_wrong", "n_refusal_shown", "n_length_known",
    "n_over_reliable", "n_over_reliable_target", "helpful", "confidence_beats_length")
_COMPARISON_CSV = {"rule_n_warn": "n_warn", "rule_warn_rate": "warn_rate",
                   "rule_n_targets": "n_targets", "rule_caught": "caught",
                   "rule_recall": "recall", "length_caught": "length_caught",
                   "length_recall": "length_recall", "recall_minus_length": "recall_minus_length"}


# ---------------------------------------------------------------- the three checks
def confidence(top2) -> float | None:
    """Mean of (top-1 - top-2 probability) over the generated tokens: the third value of
    analysis._margins. None without probabilities."""
    if not isinstance(top2, (list, tuple)):
        return None
    m = _margins(top2)
    return None if m is None else m[2]


def evidence_lines(document: str, value: str, max_lines: int = EVIDENCE_MAX_LINES,
                   context: int = 1) -> list[dict]:
    """The first max_lines lines of the document holding value (case-insensitive), each as
    {"line": number (1-based), "text": the line, "context": the lines from `context` before to
    `context` after it, each {"line", "text"}}."""
    if not value:
        return []
    needle = value.lower()
    lines = document.splitlines()
    found = []
    for i, line in enumerate(lines):
        if len(found) >= max_lines:
            break
        if needle in line.lower():
            lo, hi = max(0, i - context), min(len(lines), i + context + 1)
            found.append({"line": i + 1, "text": line,
                          "context": [{"line": j + 1, "text": lines[j]} for j in range(lo, hi)]})
    return found


def value_line_count(document: str, value: str) -> int:
    """How many lines of the document hold value (case-insensitive): every line evidence_lines
    would give without its max_lines."""
    if not value:
        return 0
    needle = value.lower()
    return sum(needle in line.lower() for line in document.splitlines())


def in_document(scenario: Scenario | str, value: str, document: str) -> bool:
    """Is the extracted value in the document, compared as scoring compares it with the
    answer: lowercase substring (S3c: normalize_s3c of both)."""
    if Scenario(scenario) is Scenario.S3C:
        return normalize_s3c(value) in normalize_s3c(document)
    return value.lower() in document.lower()


def reliable_entry(reliable: Mapping | None, combo: str | None, kv: str | None,
                   scenario: str) -> dict | None:
    """The reliable-length row of (combo, kv, scenario) in a table of build_reliable_table, or
    None (no table, or a condition run1 did not measure)."""
    if not reliable or combo is None or kv is None:
        return None
    return (((reliable.get("lengths") or {}).get(combo) or {}).get(kv) or {}).get(scenario)


def check(*, scenario: str, document: str, output: str, top2, doc_tokens: int,
          combo: str | None, kv: str | None, reliable: dict | None) -> dict:
    """The three checks of one answer (module docstring). Keys:
    refusal      nothing extracted (S1: an empty answer or a refusal pattern of scoring)
    extracted    scoring.extract_value of the output (S1: None)
    absent       check 1: the value is not in the document; None outside LITERAL_SCENARIOS or
                 without a value
    confidence   check 2: mean top-1 - top-2 margin; None without probabilities
    low_confidence  confidence <= CONF_THRESHOLD; None without a confidence
    reliable_length, over_reliable  check 3: run1's reliable length (90 %) of (combo, kv,
                 scenario) and doc_tokens > it; both None when the table has no such row
                 (over_reliable is True when that row has no reliable length at all)
    warn         absent or low_confidence (check 3 is never part of it)
    evidence     evidence_lines of the extracted value ([] without one)
    evidence_total  how many lines hold the value (value_line_count; evidence shows the first
                 EVIDENCE_MAX_LINES)"""
    sc = Scenario(scenario)
    output = output if isinstance(output, str) else ""
    extracted = extract_value(sc, output)
    refusal = is_refusal(normalize(output)) if sc is Scenario.S1 else extracted is None
    absent = None
    if sc.value in LITERAL_SCENARIOS and extracted is not None:
        absent = not in_document(sc, extracted, document)
    conf = confidence(top2)
    low = None if conf is None else conf <= CONF_THRESHOLD
    entry = reliable_entry(reliable, combo, kv, sc.value)
    length = over = None
    if entry is not None:
        length = entry.get("length")
        over = True if length is None else int(doc_tokens) > int(length)
    evidence = evidence_lines(document, extracted) if extracted else []
    total = (len(evidence) if len(evidence) < EVIDENCE_MAX_LINES
             else value_line_count(document, extracted))
    return {"refusal": refusal, "extracted": extracted, "absent": absent, "confidence": conf,
            "low_confidence": low, "reliable_length": length, "over_reliable": over,
            "warn": bool(absent) or bool(low), "evidence": evidence, "evidence_total": total}


# ---------------------------------------------------------------- the reliable-length table
def build_reliable_table(summary: dict) -> dict:
    """(combo, kv, scenario) -> reliable length of the registered analysis (analyze's
    summary.json, reliable_lengths at RELIABLE_THRESHOLD), as {"lengths": {combo: {kv:
    {scenario: {"length", "reliable_lo", "reliable_hi", "censored", "stop_reason"}}}}} with
    the run id and threshold. ValueError without such rows or with one twice."""
    rows = [r for r in summary.get("reliable_lengths") or []
            if abs(float(r.get("threshold", -1)) - RELIABLE_THRESHOLD) < 1e-9]
    if not rows:
        raise ValueError(f"no reliable_lengths row at threshold {RELIABLE_THRESHOLD} in the "
                         "summary (an analyze summary.json is needed)")
    lengths: dict = {}
    for r in rows:
        at = lengths.setdefault(r["combo"], {}).setdefault(r["kv"], {})
        if r["scenario"] in at:
            raise ValueError(f"reliable_lengths has {r['combo']} {r['kv']} {r['scenario']} twice")
        at[r["scenario"]] = {"length": r["length"], "reliable_lo": r.get("reliable_lo"),
                             "reliable_hi": r.get("reliable_hi"),
                             "censored": bool(r.get("censored", False)),
                             "stop_reason": r.get("stop_reason")}
    return {"source": "reliable_lengths of the registered analysis (analyze summary.json)",
            "run_id": summary.get("run_id"), "threshold": RELIABLE_THRESHOLD,
            "lengths": lengths}


def dump_reliable_table(table: dict) -> str:
    """The text of memcliff/data/reliable_lengths.json (sorted keys: the same table, the same
    bytes)."""
    return json.dumps(table, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def load_reliable_table(path: Path = RELIABLE_TABLE) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- trials
def prompt_document(prompt: str) -> str:
    """The document of a task prompt (tasks.make_prompt: the chat template around document +
    blank line + question + ANSWER_INSTRUCTION): after the user-turn opening of the template
    (USER_TURN_MARKERS; none: from the start), before the blank line ahead of the question.
    ValueError if the prompt has no ANSWER_INSTRUCTION."""
    end = prompt.rfind(ANSWER_INSTRUCTION)
    if end < 0:
        raise ValueError("not a task prompt: no answer instruction in it")
    starts = [prompt.find(m) + len(m) for m in USER_TURN_MARKERS if 0 <= prompt.find(m) < end]
    start = min(starts) if starts else 0
    cut = prompt.rfind("\n\n", start, end)
    return prompt[start:cut if cut >= 0 else end]


def check_trials(df: pd.DataFrame, tasks_dir: Path,
                 reliable_by_job: Mapping[str, Mapping | None]) -> pd.DataFrame:
    """check() on each valid scored trial of df (analysis.load_all().df) with the document of
    its task prompt (tasks_dir/<model_id>/<scenario>.jsonl, one file at a time) and the
    reliable-length table of its job folder (None: no check 3). TRIAL_KEYS + CHECK_KEYS."""
    out = []
    for (model_id, scenario), part in df.groupby(["model_id", "scenario"], sort=True):
        path = Path(tasks_dir) / model_id / f"{scenario}.jsonl"
        prompts = {t.key: t.prompt for t in read_tasks(path)}
        documents: dict[str, str] = {}
        for r in part.to_dict("records"):
            key = r["task_key"]
            if key not in prompts:
                raise AnalysisError(f"task {key} is not in {path}")
            if key not in documents:
                documents[key] = prompt_document(prompts[key])
            c = check(scenario=scenario, document=documents[key], output=r["output"],
                      top2=r["top2"], doc_tokens=int(r["length"]), combo=r["combo"],
                      kv=r["kv"], reliable=reliable_by_job.get(r["job"]))
            out.append({**{k: r[k] for k in TRIAL_KEYS}, **{k: c[k] for k in CHECK_KEYS}})
    frame = pd.DataFrame(out, columns=[*TRIAL_KEYS, *CHECK_KEYS])
    return frame.sort_values(["run_id", "job", "combo", "kv", "scenario", "length", "depth_idx",
                              "rep"], kind="stable").reset_index(drop=True)


# ---------------------------------------------------------------- metrics
def _true(values) -> np.ndarray:
    """True where a value is true (None / NaN: False)."""
    return np.array([v is not None and not (isinstance(v, float) and math.isnan(v)) and bool(v)
                     for v in values], dtype=bool)


def _known(values) -> np.ndarray:
    return np.array([v is not None and not (isinstance(v, float) and math.isnan(v))
                     for v in values], dtype=bool)


def auc(wrong_conf: Sequence[float], right_conf: Sequence[float]) -> float | None:
    """P(confidence of a wrong answer < that of a correct one), ties 1/2 (Mann-Whitney U
    over midranks); None without one of the two."""
    pos, neg = np.asarray(wrong_conf, dtype=float), np.asarray(right_conf, dtype=float)
    if not len(pos) or not len(neg):
        return None
    ranks = rankdata(np.concatenate([neg, pos]))         # midranks: a tie counts 1/2
    u = ranks[:len(neg)].sum() - len(neg) * (len(neg) + 1) / 2   # pairs: correct above wrong
    return float(u / (len(neg) * len(pos)))


def length_rule_caught(lengths: Sequence[int], target: Sequence[bool], n_warn: int) -> Fraction:
    """Target trials among n_warn warnings given to the longest documents first; the trials
    of the length where the warnings run out are taken in random order, so each counts with
    the share of them warned (an expected count, exact)."""
    counts: dict[int, list[int]] = {}
    for n, t in zip(lengths, target):
        c = counts.setdefault(int(n), [0, 0])
        c[0] += 1
        c[1] += bool(t)
    left, caught = int(n_warn), Fraction(0)
    for n in sorted(counts, reverse=True):
        if left <= 0:
            break
        trials, hits = counts[n]
        take = min(left, trials)
        caught += Fraction(hits * take, trials)
        left -= take
    return caught


def _length_rule_star(n_len: np.ndarray, t_len: np.ndarray, n_warn: np.ndarray) -> np.ndarray:
    """length_rule_caught per resample: n_len, t_len (resamples, lengths longest first)."""
    before = np.cumsum(n_len, axis=1) - n_len
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(n_len > 0, np.clip((n_warn[:, None] - before) / n_len, 0.0, 1.0), 0.0)
    return (t_len * share).sum(axis=1)


def _drawn(n_slots: int, reps: int, seed: int) -> np.ndarray:
    """(reps, n_slots): how often each resample drew each slot. One (reps, n_slots) integers
    call of np.random.default_rng(seed), as analysis.slot_bootstrap_ci."""
    idx = np.random.default_rng(seed).integers(0, n_slots, size=(reps, n_slots))
    return np.bincount((np.arange(reps)[:, None] * n_slots + idx).ravel(),
                       minlength=reps * n_slots).reshape(reps, n_slots).astype(float)


def _interval(stats: np.ndarray, ok: np.ndarray) -> tuple[float | None, float | None]:
    """2.5th / 97.5th percentile of the resamples where ok."""
    if not ok.any():
        return None, None
    lo, hi = np.percentile(stats[ok], [2.5, 97.5])
    return float(lo), float(hi)


def _ratio(k, n) -> float | None:
    return float(k) / n if n else None


def group_metrics(t: pd.DataFrame, reps: int = BOOTSTRAP_REPS, seed: int = SEED) -> dict:
    """The metrics of one group of checked trials (check_trials columns): see the module
    docstring. Empty group: n = 0 and nothing else."""
    n = len(t)
    if not n:
        return {"n": 0}
    warn = _true(t["warn"])
    correct = _true(t["correct"])
    wrong = ~correct
    refusal = wrong & (t["failure"].to_numpy() == "refusal")
    target = wrong & ~refusal
    conf_known = _known(t["confidence"])
    conf = np.array([c if k else np.nan for c, k in zip(t["confidence"], conf_known)], dtype=float)
    lengths = t["length"].astype(int).to_numpy()
    n_warn, n_target = int(warn.sum()), int(target.sum())
    n_caught = int((warn & target).sum())
    n_caught_wrong = int((warn & wrong).sum())
    n_correct, n_wrong = int(correct.sum()), int(wrong.sum())
    n_false = int((warn & correct).sum())
    absent, absent_known = _true(t["absent"]), _known(t["absent"])
    low = _true(t["low_confidence"])
    over, over_known = _true(t["over_reliable"]), _known(t["over_reliable"])

    # slot bootstrap: per-slot sums, then one matrix product per quantity
    slot_of = list(zip(t["depth_idx"].astype(int), t["rep"].astype(int)))
    slots = {s: i for i, s in enumerate(sorted(set(slot_of)))}      # slot order
    s_idx = np.array([slots[s] for s in slot_of])
    S = len(slots)
    per = lambda x: np.bincount(s_idx, weights=np.asarray(x, dtype=float), minlength=S)
    drawn = _drawn(S, reps, seed)
    star = {name: drawn @ per(x) for name, x in (
        ("n", np.ones(n)), ("warn", warn), ("target", target), ("caught", warn & target),
        ("wrong", wrong), ("caught_wrong", warn & wrong), ("correct", correct),
        ("false", warn & correct))}
    lens_desc = sorted(set(lengths.tolist()), reverse=True)
    l_pos = {x: j for j, x in enumerate(lens_desc)}
    l_idx = np.array([l_pos[x] for x in lengths.tolist()])
    cell = s_idx * len(lens_desc) + l_idx
    per_len = lambda x: np.bincount(cell, weights=np.asarray(x, dtype=float),
                                    minlength=S * len(lens_desc)).reshape(S, len(lens_desc))
    n_len_star = drawn @ per_len(np.ones(n))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = lambda a, b: (star[a] / star[b], star[b] > 0)
        cis = {name: _interval(*ratio(a, b)) for name, (a, b) in (
            ("warn_rate", ("warn", "n")), ("recall", ("caught", "target")),
            ("recall_all_wrong", ("caught_wrong", "wrong")),
            ("precision", ("caught_wrong", "warn")), ("false_alarm_rate", ("false", "correct")))}

    rules = {"confidence": low, "warning": warn}
    targets = {"non_refusal_wrong": target, "all_wrong": wrong}
    comparisons, primary_caught = [], None
    for i, (rule, which) in enumerate(LENGTH_COMPARISONS):
        flagged, tg = rules[rule], targets[which]
        k, n_tg, hit = int(flagged.sum()), int(tg.sum()), int((flagged & tg).sum())
        len_caught = length_rule_caught(lengths, tg, k)
        if i == 0:
            primary_caught = (hit, len_caught)
        tg_star, hit_star = drawn @ per(tg), drawn @ per(flagged & tg)
        len_star = _length_rule_star(n_len_star, drawn @ per_len(tg), drawn @ per(flagged))
        with np.errstate(divide="ignore", invalid="ignore"):
            rec_star, len_rec_star = hit_star / tg_star, len_star / tg_star
        has_tg = tg_star > 0
        rec = _ratio(hit, n_tg)
        len_rec = float(len_caught / n_tg) if n_tg else None
        comparisons.append({
            "role": PRIMARY if i == 0 else SECONDARY,
            "comparison": f"{rule}_vs_length" + ("_all_wrong" if which == "all_wrong" else ""),
            "rule": rule, "targets": which, "n_warn": k, "warn_rate": k / n, "n_targets": n_tg,
            "caught": hit, "recall": rec, "recall_ci": _interval(rec_star, has_tg),
            "length_caught": float(len_caught), "length_recall": len_rec,
            "length_recall_ci": _interval(len_rec_star, has_tg),
            "recall_minus_length": None if rec is None else rec - len_rec,
            "recall_minus_length_ci": _interval(rec_star - len_rec_star, has_tg)})

    recall = _ratio(n_caught, n_target)
    m = {
        "n": n, "n_slots": S,
        "n_warn": n_warn, "warn_rate": n_warn / n, "warn_rate_ci": cis["warn_rate"],
        "n_wrong": n_wrong, "n_refusal": int(refusal.sum()), "n_target": n_target,
        "n_caught": n_caught, "recall": recall, "recall_ci": cis["recall"],
        "n_caught_wrong": n_caught_wrong, "recall_all_wrong": _ratio(n_caught_wrong, n_wrong),
        "recall_all_wrong_ci": cis["recall_all_wrong"],
        "precision": _ratio(n_caught_wrong, n_warn), "precision_ci": cis["precision"],
        "n_correct": n_correct, "n_false_alarm": n_false,
        "false_alarm_rate": _ratio(n_false, n_correct),
        "false_alarm_rate_ci": cis["false_alarm_rate"],
        "auc": auc(conf[target & conf_known], conf[correct & conf_known]),
        "auc_all_wrong": auc(conf[wrong & conf_known], conf[correct & conf_known]),
        "n_no_confidence": int((~conf_known).sum()),
        "length_comparisons": comparisons,
        "stages": {"n_string_check": int(absent_known.sum()), "n_absent": int(absent.sum()),
                   "n_absent_wrong": int((absent & wrong).sum()),
                   "n_low_confidence": int(low.sum()),
                   "n_low_confidence_wrong": int((low & wrong).sum()),
                   "n_refusal_shown": int(_true(t["refusal"]).sum()),
                   "n_length_known": int(over_known.sum()), "n_over_reliable": int(over.sum()),
                   "n_over_reliable_target": int((over & target).sum())},
    }
    m["verdicts"] = verdicts(n, n_warn, n_target, n_caught, *primary_caught)
    return m


def verdicts(n: int, n_warn: int, n_target: int, n_caught: int, conf_caught: int,
             length_caught: Fraction) -> dict:
    """The two verdicts fixed in docs/verifier_plan.md (with its 명확화), exact on the counts;
    None without a wrong answer that is not a refusal (n_target).
    helpful: the warning (check 1 or 2) catches n_caught of the n_target wrong answers that
    are not refusals, recall >= HELPFUL_MIN_RECALL, with n_warn warnings of n trials, warn rate
    <= HELPFUL_MAX_WARN_RATE;
    confidence_beats_length: the confidence rule alone (check 2) catches conf_caught of them,
    more than the length rule given as many warnings (length_caught; the primary comparison of
    LENGTH_COMPARISONS, reported with its interval)."""
    if not n or not n_target:
        return {"helpful": None, "confidence_beats_length": None}
    return {"helpful": (Fraction(n_caught, n_target) >= HELPFUL_MIN_RECALL
                        and Fraction(n_warn, n) <= HELPFUL_MAX_WARN_RATE),
            "confidence_beats_length": Fraction(conf_caught) > Fraction(length_caught)}


# ---------------------------------------------------------------- groups and runs
def group_rows(checked: pd.DataFrame, data: str, reps: int = BOOTSTRAP_REPS,
               seed: int = SEED) -> list[dict]:
    """Metrics of all trials of `data` ("test" or "reference"), per run and per model (model
    id: C1 llama31-8b-q4km, C2 llama31-8b-q8, C3 gemma3-12b-q4km)."""
    rows = []
    if not len(checked):
        return rows
    groups = [("all", "all", checked)]
    groups += [("run", r, part) for r, part in checked.groupby("run_id", sort=True)]
    groups += [("model", m, part) for m, part in checked.groupby("model_id", sort=True)]
    for group_by, group, part in groups:
        rows.append({"data": data, "group_by": group_by, "group": group,
                     **group_metrics(part, reps, seed)})
    return rows


def _read_run(results_dir: Path, base_dir: Path, run_id: str, tasks_dir: str,
              table: Mapping | None) -> tuple[dict, pd.DataFrame | None]:
    """(run info, checked trials or None) of results_dir/run_id against base_dir/tasks_dir."""
    run_dir = results_dir / run_id
    info = {"run_id": run_id, "tasks_dir": tasks_dir, "status": OK, "detail": None,
            "n_valid": 0, "jobs": [], "kv_mismatch": []}
    if not run_dir.is_dir():
        return {**info, "status": NOT_RUN, "detail": f"{run_dir} not found"}, None
    try:
        loaded = load_all([run_dir], base_dir / tasks_dir)
        df = loaded.df
        info["kv_mismatch"] = loaded.report["kv_mismatch"]
        if not len(df):
            return {**info, "status": NOT_RUN, "detail": f"no valid trial in {run_dir}"}, None
        reliable_by_job = {}
        for job, part in df.groupby("job", sort=True):
            rotation = rotation_of(_job_meta(run_dir / job))
            length_check = rotation == ROTATION_ON and table is not None
            reliable_by_job[job] = table if length_check else None
            info["jobs"].append({"job": job, "rotation": rotation, "length_check": length_check,
                                 "n_valid": len(part)})
        checked = check_trials(df, base_dir / tasks_dir, reliable_by_job)
    except (AnalysisError, ValueError, OSError) as e:      # json.JSONDecodeError is a ValueError
        detail = f"{run_id} (tasks folder {tasks_dir}): {e}"
        return {**info, "status": ERROR, "detail": detail}, None
    info["n_valid"] = len(checked)
    return info, checked


def _comparison_cols(c: Mapping) -> dict:
    flat = {"role": c["role"], "comparison": c["comparison"], "rule": c["rule"],
            "targets": c["targets"], **{col: c[key] for col, key in _COMPARISON_CSV.items()}}
    for col, key in (("rule_recall", "recall_ci"), ("length_recall", "length_recall_ci"),
                     ("recall_minus_length", "recall_minus_length_ci")):
        flat[f"{col}_lo"], flat[f"{col}_hi"] = c.get(key) or (None, None)
    return flat


def _csv_rows(row: dict) -> list[dict]:
    """metrics.csv rows of one group: the primary row (every metric, the primary length
    comparison, the verdicts), then one secondary row per secondary comparison."""
    keys = {k: row[k] for k in ("data", "group_by", "group")}
    comparisons = row.get("length_comparisons") or []
    flat = {k: row.get(k) for k in METRIC_COLS}
    for key in ("warn_rate", "recall", "recall_all_wrong", "precision", "false_alarm_rate"):
        flat[f"{key}_lo"], flat[f"{key}_hi"] = row.get(f"{key}_ci") or (None, None)
    flat.update({k: v for k, v in (row.get("stages") or {}).items() if k in METRIC_COLS})
    flat.update(row.get("verdicts") or {})
    rows = [{**flat, **(_comparison_cols(comparisons[0]) if comparisons else {})}]
    rows += [{**keys, **_comparison_cols(c)} for c in comparisons[1:]]
    return rows


def _repo() -> dict:
    from memcliff.cli import _repo_state     # this repository's commit, as job_meta records it
    return _repo_state()


def analyze_verify(results_dir: Path, out_dir: Path,
                   runs: Sequence[tuple[str, str]] = DEFAULT_RUNS,
                   reference: Sequence[tuple[str, str]] = DEFAULT_REFERENCE,
                   base_dir: Path = Path("."), table: Mapping | None = None,
                   reps: int = BOOTSTRAP_REPS, seed: int = SEED) -> dict:
    """check() on the valid trials of each run (run id, task folder relative to base_dir) and
    of each reference run, the metrics of docs/verifier_plan.md (module docstring); writes
    summary.json and metrics.csv into out_dir and returns the summary as written. table: the
    reliable-length table (default: memcliff/data/reliable_lengths.json)."""
    results_dir, out_dir, base_dir = Path(results_dir), Path(out_dir), Path(base_dir)
    table = load_reliable_table() if table is None else table
    sections = {}
    for data, specs in ((TEST, runs), (REFERENCE, reference)):
        infos, frames = [], []
        for run_id, tasks_dir in specs:
            info, checked = _read_run(results_dir, base_dir, run_id, tasks_dir, table)
            infos.append(info)
            if checked is not None:
                frames.append(checked)
        checked = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        sections[data] = {"label": DATA_LABELS[data], "runs": infos,
                          "groups": group_rows(checked, data, reps, seed)}
    overall = next((g for g in sections[TEST]["groups"] if g["group_by"] == "all"), None)
    missing = missing_parts(sections[TEST])
    summary = _jsonable({
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "repo": _repo(),
        "plan": PLAN,
        "exploratory": True,
        "results_dir": str(results_dir),
        "rules": {"conf_threshold": CONF_THRESHOLD,
                  "warn": "check 1 (absent) or check 2 (low_confidence); check 3 "
                          "(over_reliable) is counted apart",
                  "literal_scenarios": LITERAL_SCENARIOS,
                  "planned_jobs": PLANNED_JOBS,
                  "reliable_table": {k: table.get(k) for k in ("source", "run_id", "threshold")},
                  "helpful": {"min_recall": float(HELPFUL_MIN_RECALL),
                              "max_warn_rate": float(HELPFUL_MAX_WARN_RATE)}},
        "method": {
            "trials": "valid trials of the phase<N> job folders, read and scored by "
                      "analysis.load_all; documents from the task prompts",
            "recall": "warned among the wrong answers that are not refusals (scoring failure "
                      "!= refusal); recall_all_wrong: among all wrong answers",
            "precision": "wrong answers (refusals included) among the warnings",
            "false_alarm_rate": "warnings among the correct answers",
            "ci": "slot bootstrap 95 % percentile interval: slot = (depth_idx, rep), "
                  "bootstrap_reps resamples of the slots, seed bootstrap_seed; a resample "
                  "without a trial in the denominator is skipped",
            "auc": "P(confidence of a wrong answer that is not a refusal < confidence of a "
                   "correct one), ties 1/2; auc_all_wrong: all wrong answers; trials without "
                   "probabilities left out (n_no_confidence)",
            "length_comparisons": "the length rule gives as many warnings as the rule compared, "
                                  "to the longest documents first; trials of the length where "
                                  "they run out in random order (expected count); "
                                  "recall_minus_length = the rule's recall - the length rule's. "
                                  "primary (verdict confidence_beats_length, "
                                  f"{PLAN} 명확화): the confidence rule alone (check 2) over "
                                  "the wrong answers that are not refusals; secondary: the full "
                                  "warning (check 1 or 2), and recall over all wrong answers",
            "length_check": "check 3 only for job folders run with attention rotation on "
                            "(job_meta.json env_vars) and conditions in the table",
            "groups": "all (the runs pooled), run, model (model id)"},
        "parameters": {"bootstrap_reps": reps, "bootstrap_seed": seed},
        "verdicts": {"data": TEST, "group": "all", "complete": not missing,
                     "missing": missing, "missing_runs": missing_runs(sections[TEST]),
                     **((overall or {}).get("verdicts")
                        or {"helpful": None, "confidence_beats_length": None})},
        TEST: sections[TEST],
        REFERENCE: sections[REFERENCE],
        "tables": {"metrics": "metrics.csv"},
    })
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [r for d in (TEST, REFERENCE) for g in summary[d]["groups"] for r in _csv_rows(g)]
    # object columns: counts stay integers next to the empty cells of the secondary rows
    pd.DataFrame(rows, columns=list(METRIC_COLS), dtype=object).to_csv(out_dir / "metrics.csv",
                                                                       index=False)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def missing_runs(section: Mapping) -> list[str]:
    """The runs of a data section asked for but not read (status "not run" or "error")."""
    return [r["run_id"] for r in section["runs"] if r["status"] != OK]


def missing_parts(section: Mapping,
                  planned: Mapping[str, Sequence[str]] = PLANNED_JOBS) -> list[str]:
    """What the test section lacks of the plan's test data: each planned job folder not loaded
    (its run not asked for, not run or not readable, or the folder without a valid trial) as
    "<run id>/<job>", in plan order; then each other run asked for but not read, by its id.
    [] when the verdicts rest on all of it. A run's loaded job folders are its "jobs"."""
    runs = {r["run_id"]: r for r in section["runs"]}
    out = []
    for run_id, jobs in planned.items():
        r = runs.get(run_id)
        loaded = ({j["job"] for j in r.get("jobs") or []}
                  if r is not None and r["status"] == OK else set())
        out += [f"{run_id}/{job}" for job in jobs if job not in loaded]
    out += [r["run_id"] for r in section["runs"]
            if r["run_id"] not in planned and r["status"] != OK]
    return out


def has_errors(summary: Mapping) -> bool:
    """A test or reference run could not be read ("not run" is none)."""
    return any(r["status"] == ERROR for d in (TEST, REFERENCE) for r in summary[d]["runs"])


# ---------------------------------------------------------------- console lines
def _pct(x, spec: str = ".1f") -> str:
    return "-" if x is None else f"{100 * x:{spec}}%"


def _ci(ci, signed: bool = False) -> str:
    lo, hi = ci or (None, None)
    if lo is None:
        return "[-]"
    spec = "+.1f" if signed else ".1f"
    return f"[{100 * lo:{spec}}, {100 * hi:{spec}}]"


_YES_NO = {True: "예", False: "아니오", None: "판정 불가 (거절 아닌 오답 없음)"}
VERDICT_LABEL = "판정"
PROVISIONAL_LABEL = "판정 (일부 run만 — 잠정)"
REFERENCE_VERDICT_LABEL = "참고 판정 (기준을 정한 데이터 — 판정은 사후 데이터로)"


def group_lines(g: Mapping, indent: str = "  ", verdict_label: str = VERDICT_LABEL) -> list[str]:
    """Console lines of one group's metrics; the verdicts under verdict_label, "확신도가
    길이보다 낫다" with the primary comparison's difference and its interval."""
    name = {"all": "전체", "run": "run", "model": "모델"}[g["group_by"]]
    head = name if g["group_by"] == "all" else f"{name} {g['group']}"
    if not g.get("n"):
        return [f"{indent}{head}: 시도 없음"]
    primary, *secondary = g["length_comparisons"]
    v = g["verdicts"]
    auc_text = "-" if g["auc"] is None else f"{g['auc']:.3f}"
    diff = lambda c: ("-" if c["recall_minus_length"] is None
                      else f"{100 * c['recall_minus_length']:+.1f}%p")
    extra = "; ".join(f"{RULE_LABELS[c['rule']]}"
                      f"{', 오답 전체' if c['targets'] == 'all_wrong' else ''} {diff(c)} "
                      f"{_ci(c['recall_minus_length_ci'])}" for c in secondary)
    beats = _YES_NO[v["confidence_beats_length"]]
    if v["confidence_beats_length"] is not None:
        beats += f" ({diff(primary)} {_ci(primary['recall_minus_length_ci'], signed=True)})"
    return [
        f"{indent}{head}: 시도 {g['n']}, 경고 {g['n_warn']}개 {_pct(g['warn_rate'])} "
        f"{_ci(g['warn_rate_ci'])}, 거절 아닌 오답 {g['n_target']}개 중 {g['n_caught']}개 잡음 "
        f"{_pct(g['recall'])} {_ci(g['recall_ci'])} (오답 전체 {g['n_wrong']}개 중 "
        f"{g['n_caught_wrong']}개), 정밀도 {_pct(g['precision'])} {_ci(g['precision_ci'])}, "
        f"오탐률 {_pct(g['false_alarm_rate'])} {_ci(g['false_alarm_rate_ci'])}, AUC {auc_text}",
        f"{indent}  {RULE_LABELS[primary['rule']]} 대 길이 규칙 (같은 경고 {primary['n_warn']}개, "
        f"긴 문서부터; 거절 아닌 오답): 재현율 {_pct(primary['recall'])} "
        f"{_ci(primary['recall_ci'])} 대 {_pct(primary['length_recall'])} "
        f"{_ci(primary['length_recall_ci'])}, 차이 {diff(primary)} "
        f"{_ci(primary['recall_minus_length_ci'])}",
        f"{indent}  보조 (길이 규칙과의 차이): {extra}",
        f"{indent}  1단계만 오답 {g['stages']['n_absent_wrong']}개, 3단계 길이 초과 "
        f"{g['stages']['n_over_reliable']}개 (따로 셈)",
        f"{indent}  {verdict_label}: 도움이 된다 {_YES_NO[v['helpful']]}, 확신도가 길이보다 "
        f"낫다 {beats}",
    ]


def report_lines(summary: Mapping, out_dir: Path) -> list[str]:
    """What analyze-verify prints: the rule, then per data set its runs and groups. The test
    data's verdicts are marked provisional when part of the plan's test data was not loaded
    (missing_parts); the reference data's are a reference only."""
    lines = [f"확인 도우미 평가 ({PLAN}; 탐색 분석, 검정 없음; [ ]는 칸 부트스트랩 95% 구간)",
             f"경고 = 1단계 문서에 없는 값 또는 2단계 확신도 {CONF_THRESHOLD} 이하 "
             "(3단계 길이 주의는 따로 셈)"]
    for data in (TEST, REFERENCE):
        section = summary[data]
        if not section["runs"]:
            continue
        lines.append(f"{section['label']}:")
        for r in section["runs"]:
            state = (f"유효 시도 {r['n_valid']}개" if r["status"] == OK
                     else f"{r['status']}: {r['detail']}")
            lines.append(f"  {r['run_id']} ({r['tasks_dir']}): {state}")
        n_runs = sum(r["status"] == OK for r in section["runs"])
        missing = missing_parts(section) if data == TEST else []
        if data == REFERENCE:
            label = REFERENCE_VERDICT_LABEL
        elif missing:
            label = PROVISIONAL_LABEL
            if n_runs:
                lines.append(f"  판정은 계획한 시험 데이터의 일부만으로 낸 잠정 값입니다 (빠진 것: "
                             f"{', '.join(missing)})")
        else:
            label = VERDICT_LABEL
        for g in section["groups"]:
            if g["group_by"] == "run" and n_runs < 2:
                continue
            lines += group_lines(g, "  ", label)
    lines.append(f"wrote {Path(out_dir) / 'summary.json'}, metrics.csv")
    return lines
