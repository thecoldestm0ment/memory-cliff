"""Analysis of experiment results (docs/preregistration.md sections 3, 4 and 6).

`analyze_run` reads results/<run_id>/ (and re-measure runs), scores every answer with
memcliff.scoring against the task files, and writes summary.json plus CSV tables:
success rates with Wilson intervals, reliable lengths (80/90/95 %, each with a slot
bootstrap interval, reliable_lo / reliable_hi), cliffs (H1: judged on the curves H1_JUDGED,
C1 S3 f16-f16 and q4_0-q4_0, and counted over the C1 curves of the core phases 1-3,
H1_ALL_CURVES, so the count does not depend on which optional phases ran; post hoc, the
same counts at the drops CLIFF_SENSITIVITY_DROPS, H1 still judged at 0.5), onset lengths
(per-length exact McNemar, with the Agresti-Min interval of each one-length difference), the three
confirmatory tests (C1 H2/H3/H4, Holm, alpha 0.05), the H3 sensitivity analysis, the 8-bit
equivalence rule, exploratory comparisons, failure shapes (H4: refusal + wrong_value against
partial and the char_match histogram; H7 as a distribution only), fit lengths for small GPUs
(H5: the gap between fit and reliable length), H6 memory ratios (supported below
H6_SUPPORT_BELOW), H8 (is Gemma more sensitive to q4_0-q4_0?), speeds, answer-probability
margins, reproducibility (rerun: the pair again) and split invariance (rerun_1gpu: one GPU
against the pair). The additions of design 12-C are descriptive or exploratory; the
confirmatory tests and their method are those of 12-B.

Pooled paired tests (preregistration 4-1, design 12-B): the same answer is reused at every
length and a slot reads the same text at every length, so pairs are not independent. The
unit is the slot (depth_idx, rep), 25 of them: a slot's sum d holds every paired difference
of that slot, over the lengths and, where a comparison pools scenarios, over the scenarios
too (H2 and the pooled S1+S2+S3 exploratory comparisons; H4 and the one-scenario
exploratory comparisons: over lengths; H3: the quad interactions over lengths), and the
exact two-sided sign-flip test over the slot sums gives p. The 95 % interval of the effect
is a slot bootstrap (BOOTSTRAP_REPS resamples, seed SEED). The exact McNemar p over the
pairs (treated as independent) is reported as p_pairs_mcnemar, for reference only.

Data rules (preregistration section 6):
- a trial with several records (request failures are retried): the last line counts;
- records with valid == false are left out of every rate and counted per condition;
- the unit of kv_mismatch exclusion and replacement is (combo, kv, job folder): a
  "kv_mismatch" status line in experiment job folder J (phase<N>, rerun or rerun_1gpu) of a run
  excludes that condition's records and status lines of J only; its data in the run's
  other job folders is kept (a mismatch in the final rerun does not touch phase data).
  If a later re-measure run holds the same job folder J for that condition without
  kv_mismatch, J's records and status lines for it come from the latest such run, which
  must have records of every scenario the primary J had for the condition (its records and
  the scenarios of J's phase), else AnalysisError. Everything else in a re-measure run is
  ignored and listed. dry_run / copy_check / placement_* folders (placement-check, design
  12-B: they never enter a rate, a kv_mismatch exclusion or a re-measure), folders moved
  aside (e.g. dry_run.old) and a job folder holding nothing but the command lock file
  `.lock` (a command that stopped before the folder's first start) are not experiment jobs;
- a (combo, kv, length) cell is out of memory iff it has no valid record and the length
  is in the oom_lengths of any status line of that condition; "error" and "oom" lines
  never drop a condition (they are listed with their detail);
- trials answered by a server with ctx below their combo's server ctx (config.Combo.ctx:
  CTX_SIZE; C6 QWEN_CTX) are flagged reduced_ctx;
- the code: each job's job_meta commit is compared with the registered one (phase1), and
  the distinct repo_commit of its answer records and status lines (memory curves: start and
  resumes in job_meta) are listed (versions.jobs[].repo_commits); a folder written by more
  than one (resumed after a git pull) is flagged, not dropped;
- which phases ran follows the time rule of design 12-D (cap 80 hours): the confirmatory
  tests, H1 and the 8-bit rule use the core phases 1-3 only (the 8-bit rule pairs phase 2's
  q8_0-q8_0, run on pair B, with phase 1's f16-f16, run on pair A: trials are paired by
  their key, whichever job folder holds them); exploratory comparisons, H8 rows and curves
  exist for the data there is (a pooled S1+S2+S3 comparison only with all three scenarios
  on both sides);
- same ctx only: a pair (H3: a quad) whose trials ran at different server ctx, or with
  no ctx on a side, is dropped from every paired comparison, the onset lengths included,
  and counted (dropped_ctx_mismatch, ctx_mismatch_lengths);
- each experiment job's job_meta.json task sha256s must equal tasks/<model>/manifest.json,
  and each task file read must match its manifest entry; otherwise AnalysisError;
- memory curves follow the same source rule with a run's memory/ folder as the job: a
  condition with a kv_mismatch memory point (status or long_status "kv_mismatch"), or a
  kv_mismatch status line in any experiment job of the same run, loses its whole curve of
  that run (replaced only by a re-measure run's curve of that condition); only
  memory/<combo>.jsonl of config.COMBOS is read; then only points with status == "ok" and
  long_status == "ok" (the server started and its real long request was processed, design
  12-B) enter fits and H6 ratios, with the memory used = peak_mib - idle_mib (points
  written before the long request have long_status null and enter neither). A fit length
  outside the ctx range of the points fitted is flagged "extrapolated". Points that
  started but whose long request ran out of memory are listed as long_oom;
- shared_gpu (status lines, memory points) is true, false or null = unknown (no
  nvidia-smi); a combined value is true if any part is, else null if any part is unknown.
  Fit lengths, H5 rows and H6 ratios carry the combined value of the points they use;
- a confirmatory test is evaluable only with at least one unit and at least half of its
  registered units (H2 600 pairs, H3 200 quads, H4 200 pairs); Holm runs over the evaluable
  tests only, the others get the verdict "not evaluable".

Every number in summary.json sits in an object whose "source" is "measured" (counted or
read in this experiment) or "computed" (small-GPU conversion: fit lengths, H5 usable
lengths, H6 ratios), and result objects carry "exploratory" as the preregistration marks
them. The "parameters" block holds the registered constants.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from fractions import Fraction
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from memcliff.config import (
    COMBOS, CORE_PHASES, CTX_HEADROOM, CTX_SIZE, DEPTHS, GPU_SIZES_GIB, LENGTHS, PHASES, REPS,
    RESERVE_GIB, RESERVE_RANGE_GIB, SEED, Scenario,
)
from memcliff.memory import MemPoint
from memcliff.scoring import normalize_s3c, score
from memcliff.tasks import read_tasks

# ---------------------------------------------------------------- registered constants
ALPHA = 0.05
Z95 = 1.96
MAIN_THRESHOLD = 0.9
THRESHOLDS = (0.8, 0.9, 0.95)
CLIFF_DROP = 0.5
# post hoc (docs/posthoc_plan.md, 2026-11-19, after the run1 results were seen): the cliff is
# also reported at these drops; H1 stays judged at CLIFF_DROP
CLIFF_SENSITIVITY_DROPS = (0.4, 0.5, 0.6)
EVALUABLE_SHARE = 0.5            # a confirmatory test needs this share of its registered units
BOOTSTRAP_REPS = 10_000          # slot bootstrap resamples (seed config.SEED)
EQUIVALENCE_MARGIN = 0.05        # 8-bit: f16 - q8 interval below this -> equivalent (12-C)
EQUIVALENT, UNDETERMINED = "equivalent_within_5pp", "undetermined"
H6_SUPPORT_BELOW = 0.9           # H6 supported only for a ratio below this (12-C)
CHAR_MATCH_BINS = 10             # failure shapes: char_match histogram, bins of 0.1
SLOT_COLS = ("depth_idx", "rep")  # the unit of the pooled paired tests
MCNEMAR_REFERENCE = "reference only (pairs treated as independent)"
# Characters of one trial are correlated, so this interval is far narrower than a real 95 % CI.
CHAR_CI_METHOD = "wilson over pooled characters (S3c: answer words); not independent; descriptive"
RELIABLE_CI_METHOD = ("slot bootstrap: resamples of the slots (bootstrap_reps, seed "
                      "bootstrap_seed), the reliable length of each, 2.5th / 97.5th percentile "
                      "lengths (inverted CDF); null = none (below the threshold at the shortest)")
RESERVES_GIB = (RESERVE_RANGE_GIB[0], RESERVE_GIB, RESERVE_RANGE_GIB[1])
BASELINE_KV = "f16-f16"
Q4_KV = "q4_0-q4_0"
KV_TYPE_RATIO = {"f16": 1.0, "q8_0": 8.5 / 16, "q4_0": 4.5 / 16}
BASIC_SCENARIOS = ("S1", "S2", "S3")
H1_SCENARIOS = ("S1", "S2", "S3", "S3c")
# design 12-C: H1 is judged on these two curves; the C1 curves of H1_SCENARIOS in the core
# phases 1-3 (H1_ALL_CURVES, 14) are counted, whatever optional phases ran
H1_JUDGED = (("C1", BASELINE_KV, "S3"), ("C1", Q4_KV, "S3"))
H1_ALL_CURVES = frozenset((p.combo_id, kv.label, sc.value) for p in PHASES
                          if p.number in CORE_PHASES and p.combo_id == "C1"
                          for kv in p.kvs for sc in p.scenarios if sc.value in H1_SCENARIOS)
H1_DEFINITION = ("a fall of the success rate by >= 0.5 between neighbouring lengths of this grid "
                 "(each length 2x the one before, 98304 -> 129024 1.31x): a cliff at the "
                 "resolution of this grid")
H5_SCENARIOS = ("S1", "S3")      # H5 uses the reliable length of each (12-C)
H8_STATEMENT = ("Gemma is more sensitive to compression: its q4_0-q4_0 / f16-f16 reliable-length "
                "ratio is smaller than Llama's (C3 vs C1)")
MEASURED, COMPUTED = "measured", "computed"

MANIFEST = "manifest.json"
JOB_META = "job_meta.json"
STATUS_FILE = "status.jsonl"
MEMORY_DIR = "memory"
LOCK_FILE = ".lock"     # memcliff.cli: the lock a command holds on its job folder
# experiment job folders (rerun: rerun-subset on the pair; rerun_1gpu: on one GPU, design
# 12-C); any other folder (dry_run*, copy_check, placement_*) is not read
JOB_KINDS = {"phase": re.compile(r"phase(\d+)"), "rerun": re.compile(r"rerun"),
             "rerun_1gpu": re.compile(r"rerun_1gpu")}
RERUN_KINDS = ("rerun", "rerun_1gpu")
SINGLE_GPU_KINDS = ("rerun_1gpu",)  # run on one GPU by design: not flagged by versions()
TRIAL_COLS = ("combo", "kv", "scenario", "length", "depth_idx", "rep")
_EPS = 1e-9

COLUMNS = ("run_id", "job", "trial", "task_key", "combo", "kv", "model_id", "scenario", "length",
           "depth_idx", "depth", "rep", "ctx", "reduced_ctx", "valid", "invalid_reason",
           "output", "answer", "correct", "failure", "extracted", "char_match", "char_units",
           "matched_distractor", "tokens_evaluated", "truncated", "prompt_per_second",
           "predicted_per_second", "top2", "error", "ts")
TABLE_COLS = ("combo", "kv", "scenario", "length", "k", "n", "rate", "ci_low", "ci_high",
              "n_reduced_ctx", "oom")
DEPTH_COLS = ("combo", "kv", "scenario", "length", "depth_idx", "depth", "k", "n", "rate",
              "ci_low", "ci_high", "n_reduced_ctx")

Cond = tuple  # (combo, kv)
Cell = tuple  # (combo, kv, length)
Unit = tuple  # (combo, kv, job): scope of kv_mismatch exclusion and replacement


class AnalysisError(ValueError):
    """Result or task files that cannot be analysed as they are."""


# ---------------------------------------------------------------- small helpers
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_jsonl(path: Path) -> list[dict]:
    """Objects of a JSON-lines file. An unreadable last line (a write cut off by an
    interruption) is ignored; an unreadable earlier line is an error."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    out = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                break
            raise AnalysisError(f"{path}: unreadable JSON on line {i + 1}") from None
        if not isinstance(obj, dict):
            raise AnalysisError(f"{path}: line {i + 1} is not a JSON object")
        out.append(obj)
    return out


def _plain(v):
    return v.value if isinstance(v, Enum) else v


def _values(v) -> tuple:
    if isinstance(v, (list, tuple, set, frozenset)):
        return tuple(sorted(_plain(x) for x in v))
    return (_plain(v),)


def _missing(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def _shared_any(flags: Iterable) -> bool | None:
    """Combined shared_gpu of several status lines or memory points: True if any is true,
    None ("unknown": no nvidia-smi, or an older file without the field) if none is true but
    one is unknown, else False."""
    flags = list(flags)
    if any(f for f in flags if f is not None):
        return True
    if any(f is None for f in flags):
        return None
    return False


def _job_kind(name: str) -> str | None:
    for kind, rx in JOB_KINDS.items():
        if rx.fullmatch(name):
            return kind
    return None


def _job_order(name: str) -> tuple:
    m = JOB_KINDS["phase"].fullmatch(name)
    return (0, int(m.group(1)), name) if m else (1, 0, name)


def _unit(d: Mapping) -> Unit:
    """(combo, kv, job) of a record or status line (both carry the job folder name)."""
    return (d["combo"], d["kv"], d["job"])


def _job_scenarios(job: str) -> set[str]:
    """Scenarios a job folder runs by design: its phase's (config.PHASES), S1-S3 for rerun
    and rerun_1gpu."""
    m = JOB_KINDS["phase"].fullmatch(job)
    if m:
        return {sc.value for p in PHASES if p.number == int(m.group(1)) for sc in p.scenarios}
    return set(BASIC_SCENARIOS) if _job_kind(job) in RERUN_KINDS else set()


def _char_units(scenario: str, answer: str) -> int | None:
    """Units behind char_match: characters (S2/S3/S4/S6), answer words (S3c), none (S1)."""
    if scenario == "S1":
        return None
    if scenario == "S3c":
        return len(normalize_s3c(answer).split())
    return len(answer.strip())


def _exploratory(combo: str, scenario: str) -> bool:
    """Per-curve descriptions: C1 S1-S3 and S3c belong to H1-H4; the rest is exploratory."""
    return not (combo == "C1" and scenario in H1_SCENARIOS)


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (set, frozenset)):
        return [_jsonable(v) for v in sorted(x)]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating, Fraction)):
        f = float(x)
        return f if math.isfinite(f) else None
    if x is pd.NA:
        return None
    return x


def _records(df: pd.DataFrame) -> list[dict]:
    return [_jsonable(r) for r in df.to_dict(orient="records")]


# ---------------------------------------------------------------- tasks and runs
class _Tasks:
    """Task files of tasks_dir, checked against their manifest; answers looked up by key."""

    def __init__(self, tasks_dir: Path):
        self.dir = Path(tasks_dir)
        self._manifests: dict[str, tuple[Path, dict]] = {}
        self._tasks: dict[tuple[str, str], dict[str, tuple]] = {}

    def manifest(self, model_id: str) -> tuple[Path, dict]:
        if model_id not in self._manifests:
            path = self.dir / model_id / MANIFEST
            if not path.is_file():
                raise AnalysisError(f"{path} not found: the task files of {model_id} are needed "
                                    "to score its answers (copy tasks/ from the lab server, or "
                                    "pass --tasks-dir)")
            self._manifests[model_id] = (path, json.loads(path.read_text(encoding="utf-8")))
        return self._manifests[model_id]

    def lookup(self, model_id: str, scenario: str) -> dict[str, tuple]:
        """task key -> (scenario, length, depth_idx, rep, answer, distractors)."""
        key = (model_id, scenario)
        if key not in self._tasks:
            mpath, manifest = self.manifest(model_id)
            name = f"{scenario}.jsonl"
            path = self.dir / model_id / name
            if not path.is_file():
                raise AnalysisError(f"{path} not found (listed for {model_id} in the results)")
            sha = _sha256(path)
            if manifest.get(name) != sha:
                raise AnalysisError(f"{path} (sha256 {sha[:12]}) differs from its entry in {mpath} "
                                    f"({str(manifest.get(name))[:12]}): the file changed after "
                                    "gen-tasks; restore the file the experiment used")
            self._tasks[key] = {t.key: (t.scenario.value, t.length, t.depth_idx, t.rep, t.answer,
                                        t.distractors) for t in read_tasks(path)}
        return self._tasks[key]


@dataclass
class _Run:
    run_id: str
    path: Path
    jobs: dict[str, Path]       # experiment job folder name -> folder
    metas: dict[str, dict]      # job name -> job_meta.json
    status: list[dict]          # status lines of every experiment job (+ run_id, job)
    mismatch: set               # (combo, kv, job) units with a kv_mismatch line in this run
    memory_metas: dict          # "memory/<combo>" -> memory/job_meta_<combo>.json (versions only)


@dataclass
class Loaded:
    """One kind of job folders ("phase", "rerun" or "rerun_1gpu") of a primary run and its
    re-measure runs."""
    df: pd.DataFrame            # valid records only, scored
    df_all: pd.DataFrame        # last record per trial of the used conditions, invalid included
    oom: set                    # out-of-memory cells (combo, kv, length)
    status: list[dict]          # status lines of the used units, from their source run
    sources: dict               # (combo, kv, job) -> run_id its records and lines come from
    scenarios: dict             # condition -> scenarios (records and status-line phases)
    report: dict                # conditions, kv_mismatch, ignored_remeasure, status_problems


class _RunSet:
    """A primary run folder (results/<run_id>) followed by re-measure run folders."""

    def __init__(self, run_dirs: Sequence[Path], tasks_dir: Path):
        if not run_dirs:
            raise AnalysisError("no run folder given")
        self.tasks = _Tasks(tasks_dir)
        self.runs = [self._scan(Path(p)) for p in run_dirs]
        ids = [r.run_id for r in self.runs]
        if len(set(ids)) != len(ids):
            raise AnalysisError(f"a run folder is given twice: {ids}")

    # -------------------------------------------------------- scanning
    def _scan(self, path: Path) -> _Run:
        if not path.is_dir():
            raise AnalysisError(f"run folder {path} not found")
        jobs = _experiment_jobs(path)
        metas = {name: self._check_meta(d) for name, d in jobs.items()}
        status = _status_lines(path, jobs)
        mismatch = _mismatched(status)
        memory_metas = {}
        for combo in sorted(COMBOS):       # like _read_memory: only memory/job_meta_<combo>.json
            f = path / MEMORY_DIR / f"job_meta_{combo}.json"
            if not f.is_file():
                continue
            try:
                memory_metas[f"{MEMORY_DIR}/{combo}"] = json.loads(f.read_text())
            except json.JSONDecodeError as e:
                raise AnalysisError(f"{f} is not valid JSON: {e}") from None
        return _Run(path.name, path, jobs, metas, status, mismatch, memory_metas)

    def _check_meta(self, job_dir: Path) -> dict:
        path = job_dir / JOB_META
        if not path.is_file():
            raise AnalysisError(f"{path} not found: cannot tell which task files {job_dir} was "
                                "run with")
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise AnalysisError(f"{path} is not valid JSON: {e}") from None
        tasks = meta.get("tasks") if isinstance(meta, dict) else None
        model_id = (tasks or {}).get("model_id")
        files = (tasks or {}).get("files")
        if not model_id or not isinstance(files, dict) or not files:
            raise AnalysisError(f"{path} lists no task files (tasks.model_id, tasks.files)")
        mpath, manifest = self.tasks.manifest(model_id)
        bad = sorted(name for name, sha in files.items() if manifest.get(name) != sha)
        if bad:
            detail = "; ".join(f"{n}: run with {str(files[n])[:12]}, manifest has "
                               f"{str(manifest.get(n))[:12]}" for n in bad)
            raise AnalysisError(f"{path}: task file sha256 differ from {mpath} ({detail}). These "
                                f"results were produced with other task files than {self.tasks.dir} "
                                "holds; analyse them with the matching tasks (analyze: "
                                "--tasks-dir; analyze-verify, export-demo: --run RUN=TASKS; "
                                "analyze-posthoc: the task folders of the working folder)")
        return meta

    def _job_records(self, run: _Run, kind: str) -> tuple[dict, dict, list[dict]]:
        """(trial -> last record, (combo, kv, job) -> superseded record count, status lines)
        of the jobs of `kind` in `run`."""
        last: dict[str, dict] = {}
        owner: dict[str, str] = {}
        superseded: dict[Unit, int] = {}
        for name, d in run.jobs.items():
            if _job_kind(name) != kind:
                continue
            tasks_meta = run.metas[name]["tasks"]
            for path in sorted(d.glob("answers_*.jsonl")):
                for rec in _read_jsonl(path):
                    need = [k for k in ("trial", "task_key", "combo", "kv", "model_id", "scenario",
                                        "length", "depth_idx", "rep", "valid") if k not in rec]
                    if need:
                        raise AnalysisError(f"{path}: a record lacks {', '.join(need)}")
                    if (rec["model_id"] != tasks_meta["model_id"]
                            or f"{rec['scenario']}.jsonl" not in tasks_meta["files"]):
                        raise AnalysisError(f"{path}: record {rec['trial']} ({rec['model_id']}, "
                                            f"{rec['scenario']}) is not covered by the task files "
                                            f"in {d / JOB_META}")
                    t = rec["trial"]
                    if owner.get(t, name) != name:
                        raise AnalysisError(f"trial {t} is recorded in both {owner[t]} and {name} "
                                            f"of {run.path}")
                    if t in last:
                        unit = (rec["combo"], rec["kv"], name)
                        superseded[unit] = superseded.get(unit, 0) + 1
                    owner[t] = name
                    last[t] = {**rec, "run_id": run.run_id, "job": name}
        lines = [s for s in run.status if _job_kind(s["job"]) == kind]
        return last, superseded, lines

    # -------------------------------------------------------- loading
    def load(self, kind: str = "phase") -> Loaded:
        if kind not in JOB_KINDS:
            raise ValueError(f"kind must be one of {sorted(JOB_KINDS)}")
        primary = self.runs[0]
        per_run = {run.run_id: self._job_records(run, kind) for run in self.runs}
        present = {rid: {_unit(r) for r in recs.values()} | {_unit(s) for s in lines}
                   for rid, (recs, _, lines) in per_run.items()}
        mismatch = {run.run_id: {u for u in run.mismatch if _job_kind(u[2]) == kind}
                    for run in self.runs}

        def unit_records(rid: str, unit: Unit) -> list[dict]:
            return [r for r in per_run[rid][0].values() if _unit(r) == unit]

        sources, replacements, unused = _choose_sources(
            [r.run_id for r in self.runs], present, mismatch)
        kv_rows = []
        for unit, repl in replacements:
            if repl is not None:
                _check_replacement(primary.run_id, unit_records(primary.run_id, unit),
                                   repl, unit_records(repl, unit), unit)
            lines = [s for s in primary.status
                     if _unit(s) == unit and s.get("status") == "kv_mismatch"]
            kv_rows.append({"combo": unit[0], "kv": unit[1], "job": unit[2],
                            "run_id": primary.run_id,
                            "detail": next((s.get("detail") for s in lines if s.get("detail")), None),
                            "replaced_by": repl,
                            "n_records_excluded": len(unit_records(primary.run_id, unit)),
                            "source": MEASURED})
        ignored = [{"combo": unit[0], "kv": unit[1], "job": unit[2], "run_id": rid,
                    "n_records": len(unit_records(rid, unit)), "reason": reason,
                    "source": MEASURED}
                   for rid, unit, reason in unused]

        rows = []
        for rid, (recs, _, _) in per_run.items():
            rows += [self._row(r) for r in recs.values() if sources.get(_unit(r)) == rid]
        used_lines = [s for rid, (_, _, lines) in per_run.items() for s in lines
                      if sources.get(_unit(s)) == rid]
        df_all = pd.DataFrame(rows, columns=list(COLUMNS))
        df = _typed(df_all[df_all["valid"].astype(bool)])
        oom = _oom_from_lines(used_lines, df)

        conds = sorted({u[:2] for u in sources})
        scenarios: dict[Cond, set] = {c: set() for c in conds}
        for r in rows:
            scenarios[(r["combo"], r["kv"])].add(r["scenario"])
        phases = {p.number: p for p in PHASES}
        for s in used_lines:
            ph = phases.get(s.get("phase")) if isinstance(s.get("phase"), int) else None
            if ph is not None:
                scenarios[(s["combo"], s["kv"])] |= {sc.value for sc in ph.scenarios}

        conditions = []
        for cond in conds:
            units = sorted((u for u in sources if u[:2] == cond), key=lambda u: _job_order(u[2]))
            mine = [r for r in rows if (r["combo"], r["kv"]) == cond]
            lines = [s for s in used_lines if (s["combo"], s["kv"]) == cond]
            conditions.append({
                "combo": cond[0], "kv": cond[1],
                "run_by_job": {u[2]: sources[u] for u in units},
                "n_trials": len(mine),
                "n_valid": sum(r["valid"] for r in mine),
                "n_invalid": sum(not r["valid"] and r["invalid_reason"] != "request" for r in mine),
                "n_request_failed": sum(r["invalid_reason"] == "request" for r in mine),
                "n_superseded": sum(per_run[sources[u]][1].get(u, 0) for u in units),
                "n_reduced_ctx": sum(bool(r["valid"] and r["reduced_ctx"]) for r in mine),
                "shared_gpu": _shared_any(s.get("shared_gpu") for s in lines),
                "source": MEASURED})
        problems = [{"run_id": s["run_id"], "job": s["job"], "phase": s.get("phase"),
                     "combo": s["combo"], "kv": s["kv"], "status": s.get("status"),
                     "detail": s.get("detail"), "ctx_used": s.get("ctx_used"),
                     "oom_lengths": s.get("oom_lengths"), "shared_gpu": s.get("shared_gpu"),
                     "ts": s.get("ts"), "source": MEASURED}
                    for s in used_lines if s.get("status") in ("error", "oom")]
        report = {"conditions": conditions, "kv_mismatch": kv_rows, "ignored_remeasure": ignored,
                  "status_problems": problems}
        return Loaded(df, df_all, oom, used_lines, sources, scenarios, report)

    def _row(self, rec: dict) -> dict:
        valid = bool(rec.get("valid"))
        reason = None if valid else (rec.get("failure") or "invalid")
        tasks = self.tasks.lookup(rec["model_id"], rec["scenario"])
        task = tasks.get(rec["task_key"])
        if task is None:
            raise AnalysisError(f"record {rec['trial']} refers to task {rec['task_key']}, which is "
                                f"not in {self.tasks.dir / rec['model_id'] / (rec['scenario'] + '.jsonl')}")
        sc, n, d, r, answer, distractors = task
        if (sc, n, d, r) != (rec["scenario"], rec["length"], rec["depth_idx"], rec["rep"]):
            raise AnalysisError(f"record {rec['trial']} and its task {rec['task_key']} disagree on "
                                "scenario/length/depth/rep")
        ctx = rec.get("ctx")
        combo = COMBOS.get(rec.get("combo"))
        full_ctx = CTX_SIZE if combo is None else combo.ctx
        row = {k: rec.get(k) for k in COLUMNS}
        row.update(run_id=rec["run_id"], job=rec["job"], valid=valid, invalid_reason=reason,
                   depth=DEPTHS[d] if 0 <= d < len(DEPTHS) else None, ctx=ctx,
                   reduced_ctx=ctx is not None and ctx < full_ctx, answer=answer,
                   char_units=_char_units(sc, answer))
        if valid:
            s = score(Scenario(sc), answer, rec.get("output") or "", distractors)
            row.update(correct=s.correct, failure=s.failure, extracted=s.extracted,
                       char_match=s.char_match, matched_distractor=s.matched_distractor)
        else:
            row.update(correct=None, failure=None, extracted=None, char_match=None,
                       matched_distractor=None)
        return row

    # -------------------------------------------------------- versions and memory
    def versions(self) -> dict:
        """Repository commit of each experiment job and memory curve against the registered
        commit (the primary run's phase1/job_meta.json); differences are flagged, not errors.
        Each job also shows its GPUs (job_meta "gpus", "gpu_names"); experiment jobs whose
        GPU count or GPU model differ are flagged (the GPU numbers may differ: two pairs run
        side by side; memory curves and rerun_1gpu run on one GPU by design and are not
        compared). (Task files are checked strictly when loading.)

        job_meta.json keeps the commit a folder was started with; a folder resumed after a
        `git pull` goes on with newer code (preregistration appendix A). So each job also lists
        "repo_commits": the distinct "repo_commit" of its answer records and status lines
        (memory curves: of their start and resumes in job_meta), and a folder with more than
        one is flagged."""
        primary = self.runs[0]
        registered = ((primary.metas.get("phase1") or {}).get("repo") or {}).get("commit")
        flags, jobs = [], []
        if registered is None:
            flags.append(f"{primary.path / 'phase1' / JOB_META} has no commit: the registered "
                         "code version is unknown")
        servers: dict = {}
        gpu_setups: dict = {}
        for run in self.runs:
            for name, meta in {**run.metas, **run.memory_metas}.items():
                repo = meta.get("repo") or {}
                commit, dirty = repo.get("commit"), repo.get("dirty")
                version = meta.get("llama_server_version")
                gpus, gpu_names = meta.get("gpus"), meta.get("gpu_names")
                if name in run.metas:
                    written = _record_commits(run.jobs[name],
                                              [s for s in run.status if s["job"] == name])
                else:
                    written = _meta_commits(meta)
                jobs.append({"run_id": run.run_id, "job": name, "commit": commit, "dirty": dirty,
                             "repo_commits": written, "llama_server_version": version,
                             "model_file": (meta.get("model") or {}).get("file"),
                             "gpus": gpus, "gpu_names": gpu_names,
                             "created": meta.get("created"), "source": MEASURED})
                if registered is not None and commit != registered:
                    flags.append(f"{run.run_id}/{name}: commit {commit} differs from the registered "
                                 f"commit {registered}")
                if len(written) > 1:
                    flags.append(f"{run.run_id}/{name}: written by {len(written)} code versions "
                                 f"(repo_commit {', '.join(written)}): resumed after a git pull; "
                                 "each record carries its own")
                if dirty:
                    flags.append(f"{run.run_id}/{name}: run with uncommitted changes (repo.dirty)")
                servers.setdefault(version, []).append(f"{run.run_id}/{name}")
                if name in run.metas and _job_kind(name) not in SINGLE_GPU_KINDS:
                    setup = (len(gpus) if isinstance(gpus, list) else None,
                             json.dumps(gpu_names, ensure_ascii=False))
                    gpu_setups.setdefault(setup, []).append(f"{run.run_id}/{name}")
        if len(servers) > 1:
            flags.append("llama-server --version differs between jobs: " + "; ".join(
                f"{v!r}: {', '.join(js)}" for v, js in servers.items()))
        if len(gpu_setups) > 1:
            flags.append("GPU count or GPU model (job_meta gpus, gpu_names) differs between "
                         "experiment jobs: " + "; ".join(
                             f"{n} GPU(s) {names}: {', '.join(js)}"
                             for (n, names), js in gpu_setups.items()))
        return {"registered_commit": registered, "jobs": jobs, "flags": flags}

    def memory(self) -> tuple[list[MemPoint], dict]:
        return _select_memory([(run.run_id, _read_memory(run.path), {u[:2] for u in run.mismatch})
                               for run in self.runs])


def _record_commits(job_dir: Path, status: Iterable[dict]) -> list[str]:
    """The distinct "repo_commit" values (memcliff.cli: the short commit of the code that wrote
    the line, "-dirty" with uncommitted changes) of a job folder's answer records and its
    status lines, sorted; lines written before the field existed have none."""
    found = {s.get("repo_commit") for s in status}
    for path in sorted(job_dir.glob("answers_*.jsonl")):
        found |= {r.get("repo_commit") for r in _read_jsonl(path)}
    return sorted(c for c in found if isinstance(c, str) and c)


def _meta_commits(meta: Mapping) -> list[str]:
    """A memory curve's code versions: the commit of its start and of every resume recorded
    in memory/job_meta_<combo>.json, labelled like repo_commit, distinct and sorted."""
    found = set()
    for repo in [meta.get("repo")] + [r.get("repo") for r in meta.get("resumes") or []
                                      if isinstance(r, dict)]:
        commit = (repo or {}).get("commit") if isinstance(repo, dict) else None
        if isinstance(commit, str) and commit:
            found.add(commit[:7] + ("-dirty" if repo.get("dirty") else ""))
    return sorted(found)


def _experiment_jobs(run_dir: Path) -> dict[str, Path]:
    """Experiment job folders (phase<N>, rerun) of a run, phases in number order; a folder
    holding only the lock file (its command stopped before writing job_meta.json) is none."""
    return {d.name: d for d in sorted(run_dir.iterdir(), key=lambda d: _job_order(d.name))
            if d.is_dir() and _job_kind(d.name)
            and {p.name for p in d.iterdir()} != {LOCK_FILE}}


def _status_lines(run_dir: Path, jobs: Mapping[str, Path]) -> list[dict]:
    lines = []
    for name, d in jobs.items():
        if (d / STATUS_FILE).exists():
            lines += [{**line, "run_id": run_dir.name, "job": name}
                      for line in _read_jsonl(d / STATUS_FILE) if "combo" in line and "kv" in line]
    return lines


def _mismatched(status: Iterable[dict]) -> set:
    """(combo, kv, job) units with a kv_mismatch status line."""
    return {_unit(s) for s in status if s.get("status") == "kv_mismatch"}


def _choose_sources(run_ids: Sequence[str], present: Mapping[str, set],
                    mismatch: Mapping[str, set]) -> tuple[dict, list[tuple], list[tuple]]:
    """The data-source rule of preregistration section 6, shared by trials and memory points.

    A unit (trials: (combo, kv, job folder); memory: (combo, kv) of the memory/ folder)
    comes from the primary run (run_ids[0]) unless it has a kv_mismatch there; then from the
    latest re-measure run that holds it without kv_mismatch, or from no run at all.
    Returns (unit -> run_id, [(unit, replacing run_id or None)] for the primary run's
    kv_mismatch units, [(run_id, unit, reason)] for re-measure data left unused)."""
    primary, others = run_ids[0], run_ids[1:]
    sources = {u: primary for u in present[primary] if u not in mismatch[primary]}
    replacements = []
    for unit in sorted(mismatch[primary]):
        repl = next((r for r in reversed(others)
                     if unit in present[r] and unit not in mismatch[r]), None)
        replacements.append((unit, repl))
        if repl is not None:
            sources[unit] = repl
    unused = []
    for rid in others:
        for unit in sorted(present[rid]):
            if sources.get(unit) == rid:
                continue
            if unit not in mismatch[primary]:
                reason = "no kv_mismatch for it in the primary run"
            elif unit in mismatch[rid]:
                reason = "kv_mismatch in this run too"
            else:
                reason = f"replaced by the later run {sources[unit]}"
            unused.append((rid, unit, reason))
    return sources, replacements, unused


def _check_replacement(primary: str, primary_recs: list[dict], repl: str,
                       repl_recs: list[dict], unit: Unit) -> None:
    """A re-measure job replaces the primary job's data of one condition: it must hold
    records of every scenario the primary job had for it (its records and its phase's
    scenarios, so a kv_mismatch at the first answer still counts), else AnalysisError."""
    combo, kv, job = unit
    had = {r["scenario"] for r in primary_recs} | _job_scenarios(job)
    missing = sorted(had - {r["scenario"] for r in repl_recs})
    if missing:
        raise AnalysisError(
            f"{repl}/{job} replaces {primary}/{job} for {combo} {kv} (kv_mismatch in {primary}), "
            f"but it has no records of {', '.join(missing)}, which {primary}/{job} had for that "
            f"condition. A re-measure must repeat the whole condition of that job folder: finish "
            f"it (the same command again with --run-id {repl}), or leave {repl} out of "
            "--remeasure-run-id")


def _select_memory(per_run: Sequence[tuple[str, list[MemPoint], set]]) -> tuple[list[MemPoint], dict]:
    """Memory points under the trial rule (_choose_sources), unit (combo, kv) of a run's
    memory/ folder. A condition counts as kv_mismatch in a run if its memory curve there has
    a kv_mismatch point (at start-up, status, or after its long request, long_status) or an
    experiment status line of that run says kv_mismatch. A condition known only from such a
    status line is present too, so a re-measured curve replaces it even when the primary run
    has no point of it.
    per_run: (run_id, points, status-line kv_mismatch conditions), primary first.
    Returns (points used, {"kv_mismatch": rows, "ignored_remeasure": rows})."""
    ids = [rid for rid, _, _ in per_run]
    points = {rid: pts for rid, pts, _ in per_run}
    by_status = {rid: set(mm) for rid, _, mm in per_run}
    present = {rid: {(p.combo_id, p.kv) for p in pts} | by_status[rid]
               for rid, pts in points.items()}
    by_point = {rid: {(p.combo_id, p.kv) for p in pts
                      if "kv_mismatch" in (p.status, p.long_status)}
                for rid, pts in points.items()}
    sources, replacements, unused = _choose_sources(
        ids, present, {rid: by_point[rid] | by_status[rid] for rid in ids})

    def count(rid: str, cond: Cond) -> int:
        return sum(1 for p in points[rid] if (p.combo_id, p.kv) == cond)

    kv_rows = [{"combo": cond[0], "kv": cond[1], "run_id": ids[0],
                "evidence": [name for name, conds in (("memory point", by_point[ids[0]]),
                                                      ("status line", by_status[ids[0]]))
                             if cond in conds],
                "replaced_by": repl, "n_points_excluded": count(ids[0], cond), "source": MEASURED}
               for cond, repl in replacements]
    ignored = [{"combo": cond[0], "kv": cond[1], "run_id": rid, "n_points": count(rid, cond),
                "reason": reason, "source": MEASURED} for rid, cond, reason in unused]
    chosen = [p for rid, pts, _ in per_run for p in pts
              if sources.get((p.combo_id, p.kv)) == rid]
    return chosen, {"kv_mismatch": kv_rows, "ignored_remeasure": ignored}


def _read_memory(run_dir: Path) -> list[MemPoint]:
    """Points of memory/<combo>.jsonl for the combos of config.COMBOS. Any other file or
    folder there (an aborted curve moved aside, runbook step 10) is not read."""
    points = []
    for combo in sorted(COMBOS):
        f = run_dir / MEMORY_DIR / f"{combo}.jsonl"
        if not f.is_file():
            continue
        for d in _read_jsonl(f):
            try:
                points.append(MemPoint(**d))
            except TypeError:
                raise AnalysisError(f"{f}: not a memory point: {d}") from None
    return points


def _typed(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ("correct", "matched_distractor", "reduced_ctx", "valid"):
        df[col] = df[col].astype(bool)
    for col in ("length", "depth_idx", "rep"):
        df[col] = df[col].astype(int)
    for col in ("char_match", "depth"):
        df[col] = df[col].astype(float)
    return df.reset_index(drop=True)


def _oom_from_lines(lines: Iterable[dict], df: pd.DataFrame | None = None) -> set:
    cells = {(s["combo"], s["kv"], int(n)) for s in lines for n in (s.get("oom_lengths") or [])}
    if df is not None and len(df):
        if "valid" in df.columns:
            df = df[df["valid"].astype(bool)]
        cells -= set(zip(df["combo"], df["kv"], (int(n) for n in df["length"])))
    return cells


# ---------------------------------------------------------------- public loading API
def load_all(run_dirs: Sequence[Path], tasks_dir: Path, kind: str = "phase") -> Loaded:
    """Load `kind` job folders ("phase" = phase<N>, "rerun", "rerun_1gpu") of run_dirs[0]
    (the primary run, results/<run_id>) and run_dirs[1:] (re-measure runs, in order) under
    the data rules of the module docstring."""
    return _RunSet(run_dirs, tasks_dir).load(kind)


def load_results(run_dirs: Sequence[Path], tasks_dir: Path, kind: str = "phase") -> pd.DataFrame:
    """Valid trials, scored: the record fields plus answer, correct, failure (correct |
    partial | wrong_value | refusal), extracted, char_match, char_units,
    matched_distractor, depth, run_id, job and reduced_ctx. See load_all."""
    return load_all(run_dirs, tasks_dir, kind).df


def oom_cells(status_files: Iterable[Path], df: pd.DataFrame | None = None) -> set:
    """(combo, kv, length) cells from the status lines' oom_lengths. With `df` (the valid
    trials), cells holding any valid record are removed (preregistration section 6)."""
    lines = [line for p in status_files for line in _read_jsonl(Path(p))
             if "combo" in line and "kv" in line]
    return _oom_from_lines(lines, df)


def load_memory_points(run_dirs: Sequence[Path]) -> list[MemPoint]:
    """Memory points under the trial rule: from the primary run, except kv_mismatch
    conditions (a kv_mismatch memory point or experiment status line in that run), which
    come from the latest re-measure run that holds them without kv_mismatch, or are left
    out. Fits and H6 still use only points with status and long_status "ok" (_ok)."""
    runs = [Path(p) for p in run_dirs]
    for p in runs:
        if not p.is_dir():
            raise AnalysisError(f"run folder {p} not found")
    return _select_memory([(p.name, _read_memory(p),
                            {u[:2] for u in _mismatched(_status_lines(p, _experiment_jobs(p)))})
                           for p in runs])[0]


# ---------------------------------------------------------------- rates and curves
def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials."""
    if n <= 0:
        raise ValueError("wilson interval needs n > 0")
    if not 0 <= k <= n:
        raise ValueError(f"k = {k} outside 0..{n}")
    p = k / n
    z2 = z * z
    denom = 1 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    lo = 0.0 if k == 0 else max(0.0, center - half)
    hi = 1.0 if k == n else min(1.0, center + half)
    return lo, hi


def _rate_cols(k: int, n: int) -> tuple[float, float, float]:
    if n <= 0:
        return math.nan, math.nan, math.nan
    lo, hi = wilson(k, n)
    return k / n, lo, hi


def success_table(df: pd.DataFrame, oom: set | None = None,
                  scenarios: Mapping | None = None) -> pd.DataFrame:
    """Per (combo, kv, scenario, length): k, n, rate, Wilson ci_low/ci_high, n_reduced_ctx and
    oom. Out-of-memory cells get a row with n = 0 and an empty rate for each scenario of the
    condition (from `scenarios`, else from df)."""
    keys = ["combo", "kv", "scenario", "length"]
    rows = []
    if len(df):
        d = df.assign(_red=df["reduced_ctx"].astype(bool) if "reduced_ctx" in df else False)
        g = d.groupby(keys, sort=True).agg(k=("correct", "sum"), n=("correct", "size"),
                                           n_reduced_ctx=("_red", "sum")).reset_index()
        for r in g.itertuples(index=False):
            rate, lo, hi = _rate_cols(int(r.k), int(r.n))
            rows.append({"combo": r.combo, "kv": r.kv, "scenario": r.scenario,
                         "length": int(r.length), "k": int(r.k), "n": int(r.n), "rate": rate,
                         "ci_low": lo, "ci_high": hi, "n_reduced_ctx": int(r.n_reduced_ctx),
                         "oom": False})
    if oom:
        have = {(r["combo"], r["kv"], r["scenario"], r["length"]) for r in rows}
        for combo, kv, n in sorted(oom):
            if scenarios is not None:
                scs = scenarios.get((combo, kv), set())
            else:
                scs = set(df.loc[(df["combo"] == combo) & (df["kv"] == kv), "scenario"]) if len(df) else set()
            for sc in sorted(scs):
                if (combo, kv, sc, n) not in have:
                    rows.append({"combo": combo, "kv": kv, "scenario": sc, "length": int(n),
                                 "k": 0, "n": 0, "rate": math.nan, "ci_low": math.nan,
                                 "ci_high": math.nan, "n_reduced_ctx": 0, "oom": True})
    out = pd.DataFrame(rows, columns=list(TABLE_COLS))
    return out.sort_values(keys, kind="stable").reset_index(drop=True)


def success_by_depth(df: pd.DataFrame) -> pd.DataFrame:
    """Per (combo, kv, scenario, length, depth): k, n (5 reps), rate and Wilson interval."""
    keys = ["combo", "kv", "scenario", "length", "depth_idx"]
    rows = []
    if len(df):
        d = df.assign(_red=df["reduced_ctx"].astype(bool) if "reduced_ctx" in df else False)
        g = d.groupby(keys, sort=True).agg(k=("correct", "sum"), n=("correct", "size"),
                                           n_reduced_ctx=("_red", "sum")).reset_index()
        for r in g.itertuples(index=False):
            rate, lo, hi = _rate_cols(int(r.k), int(r.n))
            rows.append({"combo": r.combo, "kv": r.kv, "scenario": r.scenario,
                         "length": int(r.length), "depth_idx": int(r.depth_idx),
                         "depth": DEPTHS[int(r.depth_idx)], "k": int(r.k), "n": int(r.n),
                         "rate": rate, "ci_low": lo, "ci_high": hi,
                         "n_reduced_ctx": int(r.n_reduced_ctx)})
    return pd.DataFrame(rows, columns=list(DEPTH_COLS))


def curves(table: pd.DataFrame) -> dict[tuple, dict[int, float | None]]:
    """(combo, kv, scenario) -> {length: rate, or None when unmeasured/out of memory} over LENGTHS."""
    out: dict[tuple, dict[int, float | None]] = {}
    for (combo, kv, sc), part in table.groupby(["combo", "kv", "scenario"], sort=True):
        rates: dict[int, float | None] = {n: None for n in LENGTHS}
        for r in part[~part["oom"].astype(bool) & (part["n"] > 0)].itertuples(index=False):
            rates[int(r.length)] = float(r.rate)
        out[(combo, kv, sc)] = rates
    return out


def reliable_detail(rates: Mapping[int, float | None], threshold: float = MAIN_THRESHOLD,
                    oom_lengths: Iterable[int] = ()) -> dict:
    """Walk the lengths from the shortest. length = the last one reached with rate >=
    threshold at it and every shorter length (None: already below at the shortest).
    A missing rate (None) stops the walk: censored, stop_reason "oom" when that length is
    in oom_lengths ("X or more, out of memory from the next length"), else "missing"."""
    oom_lengths = set(oom_lengths)
    best = None
    for n in sorted(rates):
        r = rates[n]
        if _missing(r):
            return {"length": best, "censored": True, "stop_length": n,
                    "stop_reason": "oom" if n in oom_lengths else "missing"}
        if r < threshold - _EPS:
            return {"length": best, "censored": False, "stop_length": n,
                    "stop_reason": "below_threshold"}
        best = n
    return {"length": best, "censored": False, "stop_length": None, "stop_reason": None}


def reliable_length(rates: Mapping[int, float | None], threshold: float = MAIN_THRESHOLD) -> int | None:
    """The last length, walking up from the shortest, at which it and every shorter
    length have rate >= threshold; None if the shortest is already below."""
    return reliable_detail(rates, threshold)["length"]


def _slot_resamples(df_curve: pd.DataFrame, reps: int = BOOTSTRAP_REPS,
                    seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """(successes, trials), each of shape (reps, len(LENGTHS)): per resample and length, the
    sums over the slots drawn. Each resample draws as many slots (depth_idx, rep) as the
    curve has, with replacement, from np.random.default_rng(seed) (one (reps, slots)
    integers call, slots in slot order, as slot_bootstrap_ci)."""
    if df_curve.duplicated(["length", *SLOT_COLS]).any():
        raise ValueError("a curve has one trial per (length, depth_idx, rep): pass the valid "
                         "trials of one (combo, kv, scenario)")
    slots = sorted(set(zip(*(df_curve[c].astype(int) for c in SLOT_COLS))))
    row = {s: i for i, s in enumerate(slots)}
    col = {n: j for j, n in enumerate(LENGTHS)}
    succ = np.zeros((len(slots), len(LENGTHS)))
    tried = np.zeros_like(succ)
    for d, r, n, ok in zip(df_curve["depth_idx"], df_curve["rep"], df_curve["length"],
                           df_curve["correct"]):
        i, j = row[(int(d), int(r))], col[int(n)]
        succ[i, j] += bool(ok)
        tried[i, j] += 1
    idx = np.random.default_rng(seed).integers(0, len(slots), size=(reps, len(slots)))
    # how often each resample drew each slot, so the sums are one matrix product each
    drawn = np.bincount((np.arange(reps)[:, None] * len(slots) + idx).ravel(),
                        minlength=reps * len(slots)).reshape(reps, len(slots)).astype(float)
    return drawn @ succ, drawn @ tried


def _resampled_interval(succ: np.ndarray, tried: np.ndarray,
                        threshold: float) -> tuple[int | None, int | None]:
    """2.5th / 97.5th percentile (inverted CDF) of the reliable lengths of the resamples
    (reliable_detail's walk: a length passes with trials and rate >= threshold; the walk
    stops at the first that does not, so a length without trials, out of memory or not
    measured, stops it as it stops the point estimate); None for "none"."""
    passed = (tried > 0) & (succ >= (threshold - _EPS) * tried)
    walked = np.logical_and.accumulate(passed, axis=1).sum(axis=1)    # lengths passed in a row
    found = np.where(walked > 0, np.asarray(LENGTHS)[np.maximum(walked - 1, 0)], 0)
    lo, hi = np.percentile(found, [2.5, 97.5], method="inverted_cdf")
    return int(lo) or None, int(hi) or None


def reliable_length_interval(df_curve: pd.DataFrame, reps: int = BOOTSTRAP_REPS, seed: int = SEED,
                             threshold: float = MAIN_THRESHOLD) -> tuple[int | None, int | None]:
    """Slot bootstrap interval of the reliable length of one curve (design 12-C): df_curve
    holds the valid trials of one (combo, kv, scenario) (columns length, depth_idx, rep,
    correct; several trials per (length, slot): ValueError). Each of `reps` resamples draws
    the curve's slots (depth_idx, rep) with replacement from np.random.default_rng(seed),
    recomputes every length's rate from the drawn slots' trials (successes / trials) and the
    reliable length from those rates (the walk of reliable_detail over LENGTHS). Returns
    (lo, hi), the 2.5th and 97.5th percentile lengths (inverted CDF, so lengths of the
    grid); None where that is "none" (below the threshold at the shortest length); (None,
    None) without trials. Like any percentile interval it usually, not necessarily,
    contains the point estimate."""
    if not len(df_curve):
        return None, None
    return _resampled_interval(*_slot_resamples(df_curve, reps, seed), threshold)


def find_cliff(rates: Mapping[int, float | None], drop: float = CLIFF_DROP) -> tuple[int, int] | None:
    """First pair of neighbouring lengths (shortest first) whose rate falls by >= drop;
    pairs with a missing (out-of-memory) side are not judged."""
    ns = sorted(rates)
    for a, b in zip(ns, ns[1:]):
        ra, rb = rates[a], rates[b]
        if _missing(ra) or _missing(rb):
            continue
        if ra - rb >= drop - _EPS:
            return a, b
    return None


# ---------------------------------------------------------------- paired tests
def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar: binomtest(b, b + c, 0.5); 1.0 when b + c = 0."""
    if b < 0 or c < 0:
        raise ValueError("discordant counts must be >= 0")
    if b + c == 0:
        return 1.0
    return float(min(1.0, binomtest(b, b + c, 0.5).pvalue))


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def agresti_min_ci(b: int, c: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Agresti-Min interval for the paired difference rate_a - rate_b: add 0.5 to each of
    the four cells of the 2x2 table (n + 2 pairs), then the Wald interval."""
    if n <= 0:
        return math.nan, math.nan
    m = n + 2
    p12, p21 = (b + 0.5) / m, (c + 0.5) / m
    d = p12 - p21
    half = z * math.sqrt(max(0.0, ((p12 + p21) - d * d) / m))
    return max(-1.0, d - half), min(1.0, d + half)


def sign_flip_p(d: Sequence[int]) -> float:
    """Two-sided exact sign-flip test of the slot sums d_i: under the null every sign vector
    eps in {-1, +1}^n is equally likely, S = sum(eps_i * d_i), p = P(|S| >= |sum(d)|).

    The distribution of S is built exactly, one slot at a time, as integer counts of sign
    vectors per integer sum (each slot moves every sum by +|d_i| and by -|d_i|), so 25 slots
    need no 2^25 enumeration; the comparison with |sum(d)| is on integers. 1.0 when d is
    empty or all zero."""
    if any(int(x) != x for x in d):
        raise ValueError("slot sums must be integers")
    vals = [abs(int(x)) for x in d]
    if not any(vals):
        return 1.0
    counts = {0: 1}           # sum -> number of sign vectors of the slots so far
    for v in vals:
        nxt: dict[int, int] = {}
        for s, c in counts.items():
            nxt[s + v] = nxt.get(s + v, 0) + c
            nxt[s - v] = nxt.get(s - v, 0) + c
        counts = nxt
    observed = abs(sum(int(x) for x in d))
    return sum(c for s, c in counts.items() if abs(s) >= observed) / 2 ** len(vals)


def slot_bootstrap_ci(d: Sequence[int], n: Sequence[int], reps: int = BOOTSTRAP_REPS,
                      seed: int = SEED) -> tuple[float, float]:
    """95 % percentile interval (2.5th, 97.5th) of sum(d*) / sum(n*) over `reps` resamples
    of the slots with replacement: each resample draws len(d) slot indices from
    np.random.default_rng(seed) (one (reps, len(d)) integers call), slots in the order
    given (callers pass slot order). Every slot holds at least one pair or quad (n_i >= 1,
    else ValueError), so sum(n*) >= 1 in every resample and none is skipped. (nan, nan)
    without slots."""
    if len(d) != len(n):
        raise ValueError("d and n need one value per slot")
    if not len(d):
        return math.nan, math.nan
    dd, nn = np.asarray(d, dtype=float), np.asarray(n, dtype=float)
    if (nn < 1).any():
        raise ValueError("every slot needs at least one pair or quad (n >= 1)")
    idx = np.random.default_rng(seed).integers(0, len(dd), size=(reps, len(dd)))
    stats = dd[idx].sum(axis=1) / nn[idx].sum(axis=1)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def _slot_sums(m: pd.DataFrame, x: pd.Series) -> tuple[list[int], list[int]]:
    """Per slot (depth_idx, rep) of the rows of m, in slot order: (sum of x, number of rows)."""
    g = x.groupby([m[c] for c in SLOT_COLS], sort=True)
    return [int(v) for v in g.sum()], [int(v) for v in g.size()]


def _slot_test(m: pd.DataFrame, x: pd.Series) -> dict:
    """Slot-level test of the per-row differences x (pairs or quads of m): n_slots, the
    sign-flip p over the slot sums and the slot bootstrap interval of sum(x) / rows."""
    d, n = _slot_sums(m, x)
    lo, hi = slot_bootstrap_ci(d, n)
    return {"n_slots": len(d), "p": sign_flip_p(d), "diff_ci_low": lo, "diff_ci_high": hi}


@dataclass(frozen=True)
class PairedResult:
    b: int                       # pairs where only A succeeded
    c: int                       # pairs where only B succeeded
    p: float                     # two-sided exact McNemar
    diff: float                  # (b - c) / n = rate_a - rate_b
    diff_ci: tuple[float, float]  # Agresti-Min 95 %
    n: int = 0                   # pairs
    rate_a: float = math.nan
    rate_b: float = math.nan


def _pair_key(cond_a: Mapping, cond_b: Mapping) -> list[str]:
    """Trial columns both sides share: every column the two conditions set differently
    (e.g. kv for H2/H4, scenario for H3) is left out of the pairing key."""
    differ = {k for k in set(cond_a) | set(cond_b) if _values(cond_a.get(k)) != _values(cond_b.get(k))}
    return [c for c in TRIAL_COLS if c not in differ]


def _select(df: pd.DataFrame, cond: Mapping) -> pd.DataFrame:
    mask = np.ones(len(df), dtype=bool)
    for col, v in cond.items():
        mask &= df[col].isin(list(_values(v))).to_numpy()
    return df[mask]


def _same_ctx(m: pd.DataFrame, cols: Sequence[str]) -> pd.Series:
    """Rows of m whose ctx columns all hold the same value; a missing ctx counts as
    different."""
    c = m[list(cols)]
    return c.notna().all(axis=1) & c.eq(c.iloc[:, 0], axis=0).all(axis=1)


def _pairs(df: pd.DataFrame, cond_a: Mapping, cond_b: Mapping,
           lengths: Sequence[int] | None = None,
           extra: Sequence[str] = ()) -> tuple[list[str], pd.DataFrame, pd.DataFrame]:
    """(key, pairs, ctx_mismatch). When df has a ctx column, pairs whose two trials ran at
    different server ctx (or that lack ctx on a side) are moved from pairs to ctx_mismatch."""
    key = _pair_key(cond_a, cond_b)
    has_ctx = "ctx" in df.columns
    extra = list(dict.fromkeys([*extra, *(["ctx"] if has_ctx else [])]))
    cols = key + ["correct", *extra]
    narrow = df[list(dict.fromkeys([*TRIAL_COLS, *cond_a, *cond_b, "correct", *extra]))]
    sides = []
    for cond in (cond_a, cond_b):
        s = _select(narrow, cond)
        if lengths is not None:
            s = s[s["length"].isin(list(lengths))]
        if s.duplicated(key).any():
            raise AnalysisError(f"condition {dict(cond)} has several trials per pairing key "
                                f"{key}: name every column that differs between the two sides")
        sides.append(s[cols])
    m = sides[0].merge(sides[1], on=key, suffixes=("_a", "_b"))
    if not has_ctx or not len(m):
        return key, m, m.iloc[0:0]
    same = _same_ctx(m, ("ctx_a", "ctx_b"))
    return key, m[same], m[~same]


def _mismatch_lengths(mismatch: pd.DataFrame) -> list[int]:
    return sorted({int(n) for n in mismatch["length"]}) if "length" in mismatch else []


def _paired_result(m: pd.DataFrame) -> PairedResult:
    n = len(m)
    if n == 0:
        return PairedResult(0, 0, 1.0, math.nan, (math.nan, math.nan), 0)
    ca = m["correct_a"].to_numpy(dtype=bool)
    cb = m["correct_b"].to_numpy(dtype=bool)
    b, c = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    return PairedResult(b, c, mcnemar_exact(b, c), (b - c) / n, agresti_min_ci(b, c, n), n,
                        float(ca.mean()), float(cb.mean()))


def paired_compare(df: pd.DataFrame, cond_a: Mapping, cond_b: Mapping,
                   lengths: Sequence[int] | None = None) -> PairedResult:
    """Pair the valid trials of condition A with those of B on the same remaining trial
    coordinates (same document and answer, "same board"); b = only A correct, c = only B
    correct. A condition is a {column: value or list of values} filter. Pairs missing a
    side (invalid or out of memory) are dropped by the pairing, and so are pairs whose
    trials ran at different server ctx. p is the exact McNemar and diff_ci the Agresti-Min
    interval: meant for one length (25 pairs, one per slot)."""
    return _paired_result(_pairs(df, cond_a, cond_b, lengths)[1])


ONSET_FIELDS = ("n", "b", "c", "p", "diff", "diff_ci_low", "diff_ci_high")


def _onset(df: pd.DataFrame, cond: Mapping, baseline: Mapping,
           alpha: float) -> tuple[int | None, list[int], int, list[dict]]:
    """(onset length, lengths judged up to it, pairs dropped for a ctx mismatch, per length).
    Per length with pairs (25, one per slot): n, b, c, the exact McNemar p and the
    difference rate_cond - rate_baseline with its Agresti-Min 95 % interval
    (preregistration 4-2: the interval of a one-length comparison)."""
    judged: list[int] = []
    onset = None
    per_length = []
    _, pairs, mismatch = _pairs(df, cond, baseline, LENGTHS)
    by_length = dict(tuple(pairs.groupby("length")))
    for n in LENGTHS:
        r = _paired_result(by_length.get(n, pairs.iloc[0:0]))
        if r.n == 0:      # out of memory (or no valid trial) on a side: not judged
            continue
        per_length.append({"length": n, "n": r.n, "b": r.b, "c": r.c, "p": r.p, "diff": r.diff,
                           "diff_ci_low": r.diff_ci[0], "diff_ci_high": r.diff_ci[1],
                           "source": MEASURED})
        if onset is None:
            judged.append(n)
            if r.p < alpha and r.b < r.c:
                onset = n
    return onset, judged, len(mismatch), per_length


def onset_length(df: pd.DataFrame, cond: Mapping, baseline: Mapping,
                 alpha: float = ALPHA) -> int | None:
    """Shortest length where the paired McNemar test against the baseline (25 pairs, one per
    slot, so pairs and slots coincide) has p < alpha and the condition succeeds less often;
    lengths without pairs are skipped. Pairs at different server ctx are dropped."""
    return _onset(df, cond, baseline, alpha)[0]


@dataclass(frozen=True)
class Comparison:
    name: str
    a: Mapping
    b: Mapping
    direction: int        # -1: A expected to succeed less often than B; +1: more often
    description: str


@dataclass(frozen=True)
class InteractionComparison:
    """Interaction of one combo's four conditions on the same (length, depth, rep): per quad
    x = (x_base - x_test) - (y_base - y_test), the kv_base -> kv_test drop of scen_x minus
    that of scen_y (success 0/1 each)."""
    name: str
    combo: str
    kv_base: str
    kv_test: str
    scen_x: str
    scen_y: str
    direction: int        # +1: the drop of scen_x is expected larger; -1: smaller
    description: str


def _cond(combo: str, kv: str, scenario) -> dict:
    return {"combo": combo, "kv": kv, "scenario": scenario}


CONFIRMATORY: tuple[Comparison | InteractionComparison, ...] = (
    Comparison("H2", _cond("C1", "q4_0-q4_0", BASIC_SCENARIOS), _cond("C1", BASELINE_KV, BASIC_SCENARIOS),
               -1, "C1 q4_0-q4_0 vs f16-f16, S1+S2+S3 pooled over all lengths, paired by "
                   "(scenario, length, depth, rep); expected: q4_0-q4_0 succeeds less often"),
    InteractionComparison("H3", "C1", BASELINE_KV, "q4_0-q4_0", "S3", "S3c", +1,
                          "C1 f16-f16 -> q4_0-q4_0 drop of S3 (hash) minus that of S3c "
                          "(length-matched phrase), quads by (length, depth, rep) over all "
                          "lengths; expected: the hash drops more"),
    Comparison("H4", _cond("C1", "q4_0-f16", "S3"), _cond("C1", "f16-q4_0", "S3"),
               -1, "C1 S3: q4_0-f16 (K only) vs f16-q4_0 (V only), paired by (length, depth, rep) "
                   "over all lengths; expected: K only succeeds less often"),
)


def _label(cond: Mapping) -> str:
    return " ".join("+".join(map(str, _values(cond[k]))) for k in ("combo", "kv", "scenario") if k in cond)


def _expected_keys(cmp: Comparison, lengths: Sequence[int]) -> tuple[list[str], set | None]:
    key = _pair_key(cmp.a, cmp.b)
    axes = []
    for col in key:
        if col == "length":
            axes.append(tuple(lengths))
        elif col == "depth_idx":
            axes.append(tuple(range(len(DEPTHS))))
        elif col == "rep":
            axes.append(tuple(range(REPS)))
        elif col in cmp.a:
            axes.append(_values(cmp.a[col]))
        else:
            return key, None
    return key, set(itertools.product(*axes))


def run_comparison(df: pd.DataFrame, cmp: Comparison, oom: set | None = None,
                   lengths: Sequence[int] = LENGTHS) -> dict:
    """One paired comparison, pooled over `lengths`, with its grid accounting.

    p: exact sign-flip test over the slot sums of correct_a - correct_b (unit = slot
    (depth_idx, rep); a slot sums every pair of it: scenarios and lengths); n_slots; diff:
    rate_a - rate_b over the pairs, with the slot bootstrap 95 % interval; p_pairs_mcnemar:
    exact McNemar over b and c with the pairs treated as independent (reference only).
    Accounting: n_expected pairs of the design, n_pairs used, the dropped ones split into
    different server ctx (dropped_ctx_mismatch, at ctx_mismatch_lengths), out-of-memory
    cells and the rest (invalid or missing trials)."""
    oom = oom or set()
    extra = ("reduced_ctx",) if "reduced_ctx" in df.columns else ()
    key, m, mismatch = _pairs(df, cmp.a, cmp.b, lengths, extra)
    res = _paired_result(m)
    slot = _slot_test(m, m["correct_a"].astype(int) - m["correct_b"].astype(int))
    _, expected = _expected_keys(cmp, lengths)
    n_expected = n_dropped = dropped_oom = dropped_other = None
    if expected is not None:
        paired = set(m[key].itertuples(index=False, name=None))
        moved = set(mismatch[key].itertuples(index=False, name=None))
        missing = expected - paired - moved
        li = key.index("length")
        sides = [(combo, kv) for cond in (cmp.a, cmp.b)
                 for combo in _values(cond.get("combo")) for kv in _values(cond.get("kv"))]
        dropped_oom = sum(1 for k in missing if any((c, kv, k[li]) in oom for c, kv in sides))
        n_expected, n_dropped = len(expected), len(expected - paired)
        dropped_other = len(missing) - dropped_oom
    n_reduced = None
    if extra:
        n_reduced = int((m["reduced_ctx_a"].astype(bool) | m["reduced_ctx_b"].astype(bool)).sum())
    direction_ok = bool(res.n > 0 and np.sign(res.b - res.c) == cmp.direction)
    return {"name": cmp.name, "description": cmp.description, "cond_a": _label(cmp.a),
            "cond_b": _label(cmp.b),
            "paired_by": [c for c in key if c not in cmp.a or len(_values(cmp.a[c])) > 1],
            "n_expected": n_expected, "n_pairs": res.n, "n_slots": slot["n_slots"],
            "n_dropped": n_dropped, "dropped_oom": dropped_oom,
            "dropped_ctx_mismatch": len(mismatch), "ctx_mismatch_lengths": _mismatch_lengths(mismatch),
            "dropped_invalid_or_missing": dropped_other,
            "n_reduced_ctx_pairs": n_reduced, "b": res.b, "c": res.c,
            "rate_a": res.rate_a, "rate_b": res.rate_b, "p": slot["p"],
            "p_pairs_mcnemar": res.p, "diff": res.diff,
            "diff_ci_low": slot["diff_ci_low"], "diff_ci_high": slot["diff_ci_high"],
            "expected_direction": "a_fewer_successes" if cmp.direction < 0 else "a_more_successes",
            "direction_ok": direction_ok}


_QUAD_KEY = ["length", "depth_idx", "rep"]
_QUAD_SIDES = ("x_base", "x_test", "y_base", "y_test")


def _quads(df: pd.DataFrame, cmp: InteractionComparison,
           lengths: Sequence[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(quads, ctx_mismatch) of `cmp` over `lengths`: one row per (length, depth_idx, rep)
    with the four valid trials (scen_x, scen_y) x (kv_base, kv_test), columns <col>_<side>
    (col: correct, and ctx / reduced_ctx when df has them; side: _QUAD_SIDES). When df has a
    ctx column, quads whose four trials did not all run at one server ctx (or lack ctx)
    are moved to ctx_mismatch."""
    has_ctx, has_red = "ctx" in df.columns, "reduced_ctx" in df.columns
    cols = ["correct", *(["ctx"] if has_ctx else []), *(["reduced_ctx"] if has_red else [])]
    q = None
    for side, sc, kv in zip(_QUAD_SIDES, (cmp.scen_x, cmp.scen_x, cmp.scen_y, cmp.scen_y),
                            (cmp.kv_base, cmp.kv_test, cmp.kv_base, cmp.kv_test)):
        s = _select(df, _cond(cmp.combo, kv, sc))
        s = s[s["length"].isin(list(lengths))]
        if s.duplicated(_QUAD_KEY).any():
            raise AnalysisError(f"condition {_cond(cmp.combo, kv, sc)} has several trials per "
                                f"(length, depth_idx, rep)")
        s = s[_QUAD_KEY + cols].rename(columns={c: f"{c}_{side}" for c in cols})
        q = s if q is None else q.merge(s, on=_QUAD_KEY)
    mismatch = q.iloc[0:0]
    if has_ctx and len(q):
        same = _same_ctx(q, [f"ctx_{s}" for s in _QUAD_SIDES])
        q, mismatch = q[same], q[~same]
    return q, mismatch


def run_interaction(df: pd.DataFrame, cmp: InteractionComparison, oom: set | None = None,
                    lengths: Sequence[int] = LENGTHS) -> dict:
    """The interaction test of `cmp`, pooled over `lengths`, with its grid accounting.

    A quad is the four valid trials (scen_x, scen_y) x (kv_base, kv_test) of one (length,
    depth_idx, rep), all at the same server ctx when df has a ctx column. Per quad
    x = (x_base - x_test) - (y_base - y_test); p: exact sign-flip test over the slot sums of
    x (a slot sums its quads over the lengths); diff: mean x (= drop_x - drop_y, the drops
    being the mean success losses from kv_base to kv_test) with the slot bootstrap 95 %
    interval. Accounting: n_expected = len(lengths) x 25 quads, n_quads used, the dropped
    ones split into different ctx, out-of-memory cells (kv_base or kv_test at that length)
    and the rest (invalid or missing trials)."""
    oom = oom or set()
    has_red = "reduced_ctx" in df.columns
    q, mismatch = _quads(df, cmp, lengths)
    v = {s: q[f"correct_{s}"].astype(int) for s in _QUAD_SIDES}
    drop_x, drop_y = v["x_base"] - v["x_test"], v["y_base"] - v["y_test"]
    x = drop_x - drop_y
    n = len(q)
    slot = _slot_test(q, x)
    expected = set(itertools.product(lengths, range(len(DEPTHS)), range(REPS)))
    present = set(q[_QUAD_KEY].itertuples(index=False, name=None))
    moved = set(mismatch[_QUAD_KEY].itertuples(index=False, name=None))
    missing = expected - present - moved
    dropped_oom = sum(1 for k in missing
                      if any((cmp.combo, kv, k[0]) in oom for kv in (cmp.kv_base, cmp.kv_test)))
    n_reduced = None
    if has_red:
        n_reduced = int(q[[f"reduced_ctx_{s}" for s in _QUAD_SIDES]].astype(bool).any(axis=1).sum())
    mean = lambda s: float(s.mean()) if n else math.nan
    return {"name": cmp.name, "description": cmp.description,
            "contrast": f"{cmp.combo} ({cmp.scen_x} drop) - ({cmp.scen_y} drop), "
                        f"{cmp.kv_base} -> {cmp.kv_test}",
            "combo": cmp.combo, "kv_base": cmp.kv_base, "kv_test": cmp.kv_test,
            "scen_x": cmp.scen_x, "scen_y": cmp.scen_y, "paired_by": list(_QUAD_KEY),
            "n_expected": len(expected), "n_quads": n, "n_slots": slot["n_slots"],
            "n_dropped": len(expected - present), "dropped_oom": dropped_oom,
            "dropped_ctx_mismatch": len(mismatch), "ctx_mismatch_lengths": _mismatch_lengths(mismatch),
            "dropped_invalid_or_missing": len(missing) - dropped_oom,
            "n_reduced_ctx_quads": n_reduced, "drop_x": mean(drop_x), "drop_y": mean(drop_y),
            "p": slot["p"], "diff": mean(x),
            "diff_ci_low": slot["diff_ci_low"], "diff_ci_high": slot["diff_ci_high"],
            "expected_direction": "x_drops_more" if cmp.direction > 0 else "x_drops_less",
            "direction_ok": bool(n > 0 and np.sign(int(x.sum())) == cmp.direction)}


def _evaluable(n_units: int, n_expected: int | None) -> bool:
    """At least one unit (pair or quad) and at least EVALUABLE_SHARE of the registered units."""
    if n_units <= 0:
        return False
    return n_expected is None or n_units >= EVALUABLE_SHARE * n_expected


def _confirmatory_rows(df: pd.DataFrame, oom: set | None = None) -> list[dict]:
    rows = [{"hypothesis": cmp.name,
             **(run_interaction(df, cmp, oom) if isinstance(cmp, InteractionComparison)
                else run_comparison(df, cmp, oom))} for cmp in CONFIRMATORY]
    for r in rows:
        r["evaluable"] = _evaluable(r["n_quads"] if "n_quads" in r else r["n_pairs"],
                                    r["n_expected"])
        r["p_holm"] = None
    evaluable = [r for r in rows if r["evaluable"]]
    for r, p in zip(evaluable, holm([r["p"] for r in evaluable])):
        r["p_holm"] = p
    for r in rows:
        r["supported"] = bool(r["evaluable"] and r["p_holm"] < ALPHA and r["direction_ok"])
        r["verdict"] = ("not evaluable" if not r["evaluable"]
                        else "supported" if r["supported"] else "not supported")
    return rows


def confirmatory_tests(df: pd.DataFrame, oom: set | None = None) -> pd.DataFrame:
    """The three registered tests (C1): H2 and H4 by run_comparison (pairs), H3 by
    run_interaction (quads); p is the slot-level exact sign-flip test. A test is evaluable
    with at least one unit and at least half of its registered units (H2 600 pairs, H3 200
    quads, H4 200 pairs); Holm runs over the evaluable tests only (p_holm None for the
    others). verdict: "supported" iff evaluable, Holm p < ALPHA and the effect has the
    hypothesised sign; "not supported"; or "not evaluable". Units with an invalid or
    out-of-memory trial, or with trials at different server ctx, are dropped and counted."""
    return pd.DataFrame(_confirmatory_rows(df, oom))


def h3_sensitivity(df: pd.DataFrame, registered: Mapping | None = None,
                   lengths: Sequence[int] = LENGTHS) -> dict:
    """Exploratory sensitivity analysis of H3 (design 12-C, "H3 sensitivity"): the hash is
    harder than the phrase already without compression, so a larger drop may only mean it
    starts nearer its threshold. Of the registered H3 quads (CONFIRMATORY's interaction:
    C1, S3 and S3c under f16-f16 and q4_0-q4_0, one (length, depth_idx, rep), all four
    trials valid and at one server ctx) only those where f16-f16 got both S3 and S3c right
    are kept, and there q4_0-q4_0's S3 (a) is compared with its S3c (b): per quad the
    success difference S3 - S3c, the exact sign-flip p over its slot sums and the slot
    bootstrap interval of the mean difference, as for the confirmatory tests; b / c = quads
    where only S3 / only S3c was right. (In these quads the registered x equals S3c - S3.)
    Expected direction, as H3: the hash succeeds less often. significant: p < ALPHA,
    uncorrected. With `registered` (the H3 row of the confirmatory tests), scale_dependent
    is True when the two disagree in direction or in significance (registered: Holm p <
    ALPHA), False when they agree, None when the registered test is missing or not
    evaluable or no quad is kept here."""
    cmp = next(c for c in CONFIRMATORY if c.name == "H3")
    q, mismatch = _quads(df, cmp, lengths)
    kept = q[q["correct_x_base"].astype(bool) & q["correct_y_base"].astype(bool)]
    a, b_side = kept["correct_x_test"].astype(int), kept["correct_y_test"].astype(int)
    diff = a - b_side
    n = len(kept)
    slot = _slot_test(kept, diff)
    b, c = int(((a == 1) & (b_side == 0)).sum()), int(((a == 0) & (b_side == 1)).sum())
    direction_ok = bool(n > 0 and np.sign(int(diff.sum())) == -1)
    significant = bool(n > 0 and slot["p"] < ALPHA)
    reg = scale_dependent = None
    if registered is not None:
        evaluable = bool(registered.get("evaluable"))
        reg = {"direction_ok": bool(registered["direction_ok"]) if evaluable else None,
               "significant": bool(registered["p_holm"] < ALPHA) if evaluable else None,
               "verdict": registered.get("verdict")}
        if evaluable and n > 0:
            scale_dependent = (reg["direction_ok"] != direction_ok
                               or reg["significant"] != significant)
    return {"name": "H3 sensitivity",
            "description": f"{cmp.combo} {cmp.kv_test}: {cmp.scen_x} (hash) vs {cmp.scen_y} "
                           f"(phrase) on the H3 quads where {cmp.kv_base} got both right; "
                           "expected: the hash succeeds less often",
            "cond_a": _label(_cond(cmp.combo, cmp.kv_test, cmp.scen_x)),
            "cond_b": _label(_cond(cmp.combo, cmp.kv_test, cmp.scen_y)),
            "paired_by": list(_QUAD_KEY),
            "n_quads_complete": len(q), "n_quads": n,
            "n_excluded_f16_not_both_correct": len(q) - n,
            "dropped_ctx_mismatch": len(mismatch),
            "ctx_mismatch_lengths": _mismatch_lengths(mismatch), "n_slots": slot["n_slots"],
            "b": b, "c": c, "rate_a": float(a.mean()) if n else math.nan,
            "rate_b": float(b_side.mean()) if n else math.nan,
            "diff": (b - c) / n if n else math.nan,
            "diff_ci_low": slot["diff_ci_low"], "diff_ci_high": slot["diff_ci_high"],
            "p": slot["p"], "expected_direction": "a_fewer_successes",
            "direction_ok": direction_ok, "significant": significant, "registered": reg,
            "scale_dependent": scale_dependent, "source": MEASURED, "exploratory": True}


EIGHT_BIT = Comparison("8-bit equivalence", _cond("C1", BASELINE_KV, BASIC_SCENARIOS),
                       _cond("C1", "q8_0-q8_0", BASIC_SCENARIOS), +1,
                       "C1 f16-f16 vs q8_0-q8_0, S1+S2+S3 pooled over all lengths, paired by "
                       "(scenario, length, depth, rep): diff = f16 - q8 with the slot bootstrap "
                       "95 % interval")


def equivalence_verdict(ci_high: float, margin: float = EQUIVALENCE_MARGIN) -> str:
    """Design 12-C, 8-bit rule: "equivalent_within_5pp" when the upper end of the 95 %
    interval of the success-rate difference f16 - q8 is below `margin` (q8 is at most that
    much worse), else "undetermined" (also without an interval)."""
    return EQUIVALENT if not _missing(ci_high) and ci_high < margin else UNDETERMINED


def eight_bit_equivalence(df: pd.DataFrame, oom: set | None = None) -> dict | None:
    """The 8-bit rule of design 12-C (exploratory): C1 f16-f16 vs q8_0-q8_0, S1+S2+S3
    pooled over all lengths, as run_comparison pairs them (same ctx rule, slot bootstrap
    interval of diff = rate f16 - rate q8), and verdict = equivalence_verdict of the upper
    end of that interval. None when C1 has no f16-f16 or no q8_0-q8_0 trial of S1-S3."""
    have = set(zip(df["combo"], df["kv"], df["scenario"])) if len(df) else set()
    if not all(any(("C1", kv, sc) in have for sc in BASIC_SCENARIOS)
               for kv in (BASELINE_KV, "q8_0-q8_0")):
        return None
    r = run_comparison(df, EIGHT_BIT, oom)
    keep = ("name", "description", "cond_a", "cond_b", "paired_by", "n_expected", "n_pairs",
            "n_slots", "n_dropped", "dropped_oom", "dropped_ctx_mismatch",
            "ctx_mismatch_lengths", "dropped_invalid_or_missing", "n_reduced_ctx_pairs", "b",
            "c", "rate_a", "rate_b", "diff", "diff_ci_low", "diff_ci_high")
    return {**{k: r[k] for k in keep}, "margin": EQUIVALENCE_MARGIN,
            "verdict": equivalence_verdict(r["diff_ci_high"]), "source": MEASURED,
            "exploratory": True}


def exploratory_comparisons(df: pd.DataFrame) -> list[Comparison]:
    """Uncorrected comparisons of preregistration 4-1/4-2 that have data on both sides:
    each KV condition vs f16-f16 per scenario and pooled over S1-S3 (H2 per scenario, the
    8-bit check, C2, C3, S3c, S4, S6), H4 on S1/S2, the H3 order (S3 vs S2, S2 vs S1) and
    the H3 level, S3c vs S3, under each basic KV condition (under q4_0-q4_0 the former
    confirmatory H3 comparison). Which comparisons exist follows the phases that ran
    (design 12-D): a pooled S1+S2+S3 comparison needs data of each of S1, S2 and S3 on both
    sides (else it would repeat a one-scenario comparison under a pooled name)."""
    have = set(zip(df["combo"], df["kv"], df["scenario"])) if len(df) else set()

    def has(cond: Mapping) -> bool:
        return any((c, k, s) in have for c in _values(cond["combo"]) for k in _values(cond["kv"])
                   for s in _values(cond["scenario"]))

    def has_each(cond: Mapping) -> bool:
        return all(has({**cond, "scenario": s}) for s in _values(cond["scenario"]))

    out: list[Comparison] = []
    combos = sorted({c for c, _, _ in have})
    for combo in combos:
        kvs = sorted({k for c, k, _ in have if c == combo and k != BASELINE_KV})
        scs = sorted({s for c, _, s in have if c == combo})
        for kv in kvs:
            for sc in scs:
                out.append(Comparison(f"{combo} {kv} vs f16-f16 [{sc}]", _cond(combo, kv, sc),
                                      _cond(combo, BASELINE_KV, sc), -1,
                                      f"{combo} {sc}: {kv} vs f16-f16 over all lengths"))
            pooled = (_cond(combo, kv, BASIC_SCENARIOS), _cond(combo, BASELINE_KV, BASIC_SCENARIOS))
            if not (combo == "C1" and kv == "q4_0-q4_0") and all(map(has_each, pooled)):
                out.append(Comparison(f"{combo} {kv} vs f16-f16 [S1+S2+S3]", *pooled, -1,
                                      f"{combo}: {kv} vs f16-f16, S1+S2+S3 pooled over all lengths"))
    for sc in ("S1", "S2"):
        out.append(Comparison(f"H4 [{sc}]", _cond("C1", "q4_0-f16", sc), _cond("C1", "f16-q4_0", sc),
                              -1, f"C1 {sc}: K only vs V only (H4 repeated on another scenario)"))
    for kv in ("f16-f16", "q8_0-q8_0", "q4_0-q4_0"):
        out.append(Comparison(f"H3 order [{kv}: S3 vs S2]", _cond("C1", kv, "S3"), _cond("C1", kv, "S2"),
                              -1, f"C1 {kv}: hash vs number (H3 order)"))
        out.append(Comparison(f"H3 order [{kv}: S2 vs S1]", _cond("C1", kv, "S2"), _cond("C1", kv, "S1"),
                              -1, f"C1 {kv}: number vs sentence (H3 order)"))
        out.append(Comparison(f"H3 level [{kv}]: S3c vs S3", _cond("C1", kv, "S3c"),
                              _cond("C1", kv, "S3"), +1,
                              f"C1 {kv}: S3c (phrase) vs S3 (hash), success level; under "
                              "q4_0-q4_0 the H3 comparison registered before 12-B (H3 is now "
                              "the f16-f16 -> q4_0-q4_0 interaction)"))
    return [c for c in out if has(c.a) and has(c.b)]


def exploratory_tests(df: pd.DataFrame, oom: set | None = None) -> pd.DataFrame:
    """run_comparison of every exploratory comparison (slot-level p, reference McNemar),
    uncorrected: p_below_alpha_uncorrected."""
    rows = []
    for cmp in exploratory_comparisons(df):
        r = run_comparison(df, cmp, oom)
        r["p_below_alpha_uncorrected"] = bool(r["p"] < ALPHA)
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- failure shapes, speed, probabilities
def _char_match_hist(values: Iterable[float]) -> list[int]:
    """Counts of char_match values in CHAR_MATCH_BINS equal bins over [0, 1]: bin i holds
    i/10 <= v < (i+1)/10, the last one also 1.0. A value a rounding error below an edge
    (1 - 3/10 may come out as 0.6999...) counts in the bin above it."""
    counts = [0] * CHAR_MATCH_BINS
    for v in values:
        i = math.floor(float(v) * CHAR_MATCH_BINS + _EPS)
        counts[min(CHAR_MATCH_BINS - 1, max(0, i))] += 1
    return counts


def failure_shapes(df: pd.DataFrame) -> pd.DataFrame:
    """Per (combo, kv, scenario), among failed trials: refusal / partial / wrong_value counts
    and shares with Wilson intervals (the failure-shape distribution; H7 is described by it
    alone, design 12-C), the H4 grouping of design 12-C, "not found or another value"
    (refusal + wrong_value: n_not_found, not_found_rate) against "a few characters wrong"
    (partial), matched distractors, mean char_match, char_match_hist (the char_match of the
    n_fail_with_char_match failures that gave a value, CHAR_MATCH_BINS bins of 0.1: [0, 0.1),
    ..., [0.9, 1.0]), and the character-level match rate (matched characters / answer
    characters over failures with an extracted value; answer words for S3c) with a Wilson
    interval that treats characters as independent: descriptive only, labelled in every row
    by char_ci_method (CHAR_CI_METHOD)."""
    rows = []
    for (combo, kv, sc), part in df.groupby(["combo", "kv", "scenario"], sort=True):
        fail = part[~part["correct"].astype(bool)]
        nf = len(fail)
        counts = {k: int((fail["failure"] == k).sum()) for k in ("refusal", "partial", "wrong_value")}
        counts["not_found"] = counts["refusal"] + counts["wrong_value"]
        row = {"combo": combo, "kv": kv, "scenario": sc, "n": len(part), "n_fail": nf,
               "n_refusal": counts["refusal"], "n_partial": counts["partial"],
               "n_wrong_value": counts["wrong_value"], "n_not_found": counts["not_found"],
               "n_matched_distractor": int(fail["matched_distractor"].astype(bool).sum())
               if "matched_distractor" in fail else 0}
        for name in ("refusal", "partial", "wrong_value", "not_found"):
            rate, lo, hi = _rate_cols(counts[name], nf)
            row.update({f"{name}_rate": rate, f"{name}_ci_low": lo, f"{name}_ci_high": hi})
        cm = pd.to_numeric(fail["char_match"], errors="coerce")
        row["n_fail_with_char_match"] = int(cm.notna().sum())
        row["char_match_hist"] = _char_match_hist(cm.dropna())
        units = pd.to_numeric(fail["char_units"], errors="coerce") if "char_units" in fail else cm * np.nan
        ok = cm.notna() & units.notna()
        matched = int(sum(round(a * u) for a, u in zip(cm[ok], units[ok])))
        total = int(units[ok].sum())
        row["char_match_mean"] = float(cm.mean()) if cm.notna().any() else math.nan
        row["char_units_matched"], row["char_units_total"] = matched, total
        rate, lo, hi = _rate_cols(matched, total)
        row.update({"char_rate": rate, "char_ci_low": lo, "char_ci_high": hi,
                    "char_ci_method": CHAR_CI_METHOD})
        rows.append(row)
    return pd.DataFrame(rows)


def speed_table(df: pd.DataFrame) -> pd.DataFrame:
    """Median prompt / generation speed per (combo, kv, length), with f16-f16 alongside."""
    if not len(df):
        return pd.DataFrame()
    g = df.groupby(["combo", "kv", "length"], sort=True).agg(
        n=("correct", "size"), prompt_per_second=("prompt_per_second", "median"),
        predicted_per_second=("predicted_per_second", "median")).reset_index()
    base = g[g["kv"] == BASELINE_KV][["combo", "length", "prompt_per_second", "predicted_per_second"]]
    base = base.rename(columns={"prompt_per_second": "f16_prompt_per_second",
                                "predicted_per_second": "f16_predicted_per_second"})
    return g.merge(base, on=["combo", "length"], how="left")


def _speed_overall(df: pd.DataFrame) -> list[dict]:
    """Median speeds per condition over the lengths it shares with f16-f16 of its combo."""
    rows = []
    if not len(df):
        return rows
    for (combo, kv), part in df.groupby(["combo", "kv"], sort=True):
        base = df[(df["combo"] == combo) & (df["kv"] == BASELINE_KV)]
        common = sorted(set(part["length"]) & set(base["length"]))
        if not common:
            continue
        p, b = part[part["length"].isin(common)], base[base["length"].isin(common)]
        rows.append({"combo": combo, "kv": kv, "lengths": [int(n) for n in common], "n": len(p),
                     "prompt_per_second": float(p["prompt_per_second"].median()),
                     "predicted_per_second": float(p["predicted_per_second"].median()),
                     "f16_prompt_per_second": float(b["prompt_per_second"].median()),
                     "f16_predicted_per_second": float(b["predicted_per_second"].median())})
    return rows


def _margins(top2) -> tuple[float, float, float] | None:
    """(first-token top-1 prob, first-token top1 - top2 margin, mean margin over tokens)."""
    steps = [s for s in (top2 or []) if s]
    if not steps:
        return None
    m = [s[0][1] - (s[1][1] if len(s) > 1 else 0.0) for s in steps]
    return steps[0][0][1], m[0], sum(m) / len(m)


def answer_confidence(df: pd.DataFrame) -> pd.DataFrame:
    """Exploratory early-warning table (preregistration 4-2): per (combo, kv, scenario,
    length), means over trials of the first generated token's top-1 probability and
    top-1 minus top-2 margin, and of the per-trial mean margin over generated tokens."""
    rows = []
    for (combo, kv, sc, n), part in df.groupby(["combo", "kv", "scenario", "length"], sort=True):
        vals = [v for v in (_margins(t) for t in part["top2"]) if v is not None]
        mean = (lambda i: float(np.mean([v[i] for v in vals])) if vals else math.nan)
        rows.append({"combo": combo, "kv": kv, "scenario": sc, "length": int(n), "n": len(part),
                     "n_with_probs": len(vals), "first_top1_mean": mean(0),
                     "first_margin_mean": mean(1), "mean_margin_mean": mean(2)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- memory (H5, H6)
def _ok(points: Iterable[MemPoint]) -> list[MemPoint]:
    """The points that enter fits and H6 ratios (preregistration 3-5, 3-6): the server
    started (status "ok") and the real long request of that ctx was processed (long_status
    "ok"; null in files written before it)."""
    return [p for p in points if p.status == "ok" and p.long_status == "ok"]


def fit_line(points: Sequence[MemPoint]) -> tuple[Fraction, Fraction]:
    """Exact least-squares line used_mib = intercept + slope * ctx through the _ok points of
    one (combo, kv) condition, with used_mib = peak_mib - idle_mib (the peak while the long
    request's document was processed)."""
    ok = _ok(points)
    conds = {(p.combo_id, p.kv) for p in ok}
    if len(conds) > 1:
        raise ValueError(f"points of several conditions: {sorted(conds)}")
    if len({p.ctx for p in ok}) < 2:
        raise ValueError("a line needs points at two or more ctx sizes whose server started "
                         "and whose long request was processed (status and long_status ok)")
    xs = [Fraction(p.ctx) for p in ok]
    ys = [Fraction(p.peak_mib) - Fraction(p.idle_mib) for p in ok]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return slope, my - slope * mx


def fit_length_detail(points: Sequence[MemPoint], gpu_gib: float,
                      reserve_gib: float) -> tuple[int, bool]:
    """(ctx, extrapolated): the server ctx at which the fitted line reaches (gpu_gib -
    reserve_gib) x 1024 MiB, rounded down to a multiple of 1024 and clipped to 0..CTX_SIZE
    (preregistration 3-5); extrapolated is True when that ctx lies outside [smallest,
    largest] ctx of the points fitted (e.g. 24 GiB from a curve measured on a 16 GB card)."""
    slope, intercept = fit_line(points)
    if slope <= 0:
        raise ValueError(f"memory does not grow with ctx (slope {float(slope):.6f} MiB/token)")
    target = (Fraction(gpu_gib) - Fraction(reserve_gib)) * 1024
    ctx = int(min(max(math.floor((target - intercept) / slope / 1024) * 1024, 0), CTX_SIZE))
    measured = [p.ctx for p in _ok(points)]
    return ctx, not min(measured) <= ctx <= max(measured)


def fit_length(points: Sequence[MemPoint], gpu_gib: float, reserve_gib: float) -> int:
    """The ctx of fit_length_detail, without its extrapolation flag."""
    return fit_length_detail(points, gpu_gib, reserve_gib)[0]


def fit_doc_length(ctx: int) -> int:
    """Document length that fits a server of `ctx`: ctx - CTX_HEADROOM (question and answer)."""
    return max(0, int(ctx) - CTX_HEADROOM)


def theory_ratio(kv_label: str) -> float:
    """Theoretical KV-cache size relative to f16: mean of the K and V type ratios."""
    try:
        k, v = kv_label.split("-")
        return (KV_TYPE_RATIO[k] + KV_TYPE_RATIO[v]) / 2
    except (ValueError, KeyError):
        raise ValueError(f"no theoretical ratio for KV condition {kv_label!r}") from None


def _h6_parts(points: Sequence[MemPoint], kv_label: str, ctx: int) -> tuple[float, float]:
    ok = [p for p in _ok(points) if p.ctx == ctx]
    base = [p for p in ok if p.kv == BASELINE_KV]
    cond = [p for p in ok if p.kv == kv_label]
    if not base or not cond:
        raise ValueError(f"no point with status and long_status ok for f16-f16 and {kv_label} "
                         f"at ctx {ctx}")
    combos = {p.combo_id for p in base + cond}
    if len(combos) > 1:
        raise ValueError(f"points of several combos: {sorted(combos)}")
    used = lambda pts: float(np.mean([p.peak_mib - p.idle_mib for p in pts]))
    actual = used(base) - used(cond)
    theory = float(np.mean([p.kv_mib for p in base])) * (1 - theory_ratio(kv_label))
    if theory <= 0:
        raise ValueError(f"no theoretical KV saving for {kv_label}")
    return actual, theory


def h6_ratio(points: Sequence[MemPoint], kv_label: str, ctx: int) -> float:
    """(Actual GPU memory saved vs f16-f16) / (theoretical KV-cache saving) at one ctx of one
    combo: actual = used(f16) - used(kv) with used = peak_mib - idle_mib of the _ok points,
    theory = kv_mib(f16) x (1 - theory_ratio(kv))."""
    actual, theory = _h6_parts(points, kv_label, ctx)
    return actual / theory


# ---------------------------------------------------------------- reproducibility
def _reproducibility_detail(original: pd.DataFrame, rerun: pd.DataFrame) -> dict:
    """Trials in both frames (same trial key): n, same (identical outputs), rate,
    correct_agreement (when both have correct) and by_condition (per (combo, kv) of the
    original, when it has those columns)."""
    cols = ["trial", "output"] + (["correct"] if "correct" in original and "correct" in rerun else [])
    keys = [c for c in ("combo", "kv") if c in original]
    m = original[cols + keys].merge(rerun[cols], on="trial", suffixes=("_o", "_r"))
    out_o = m["output_o"].fillna("").astype(str)
    out_r = m["output_r"].fillna("").astype(str)
    same_out = out_o == out_r
    same = int(same_out.sum())
    detail = {"n": len(m), "same": same, "rate": same / len(m) if len(m) else math.nan}
    if "correct_o" in m:
        agree = int((m["correct_o"].astype(bool) == m["correct_r"].astype(bool)).sum())
        detail["correct_agreement"] = agree / len(m) if len(m) else math.nan
    if len(keys) == 2:
        detail["by_condition"] = [
            {"combo": combo, "kv": kv, "n": len(g), "same": int(g.sum()), "rate": float(g.mean()),
             "source": MEASURED}
            for (combo, kv), g in same_out.groupby([m["combo"], m["kv"]], sort=True)]
    return detail


def reproducibility(original: pd.DataFrame, rerun: pd.DataFrame) -> float:
    """Share of trials (same trial key, valid in both) whose outputs are identical."""
    d = _reproducibility_detail(original, rerun)
    if d["n"] == 0:
        raise ValueError("no trial is in both frames")
    return d["rate"]


def split_invariance(original: pd.DataFrame, single: pd.DataFrame) -> dict:
    """Design 12-C: of the trials run again on one GPU (rerun_1gpu, `single`) that are also
    in `original` (the phase trials, run on the GPU pair; same trial key, valid in both),
    the share whose output is identical character for character: n, same, rate,
    correct_agreement and by_condition (n, same, rate per (combo, kv))."""
    return _reproducibility_detail(original, single)


# ---------------------------------------------------------------- whole run
def _cliff_rows(curve_map: dict, drop: float = CLIFF_DROP) -> list[dict]:
    rows = []
    for (combo, kv, sc), rates in curve_map.items():
        cl = find_cliff(rates, drop)
        row = {"combo": combo, "kv": kv, "scenario": sc, "cliff": cl is not None,
               "from_length": None, "to_length": None, "length_ratio": None, "rate_from": None,
               "rate_to": None, "drop": None,
               "not_judged_pairs": [[a, b] for a, b in zip(LENGTHS, LENGTHS[1:])
                                    if _missing(rates.get(a)) or _missing(rates.get(b))],
               "source": MEASURED, "exploratory": _exploratory(combo, sc)}
        if cl is not None:
            a, b = cl
            row.update(from_length=a, to_length=b, length_ratio=b / a, rate_from=rates[a],
                       rate_to=rates[b], drop=rates[a] - rates[b])
        rows.append(row)
    return rows


def _with_worst_depth(table: pd.DataFrame, by_depth: pd.DataFrame) -> pd.DataFrame:
    """Add worst_depth_idx / worst_depth_rate (lowest per-depth rate of the length, first
    depth on ties): a descriptive aid for "only one depth collapses" (preregistration 3-1
    registers no threshold for it, so nothing is flagged automatically)."""
    keys = ["combo", "kv", "scenario", "length"]
    if not len(by_depth):
        return table.assign(worst_depth_idx=pd.array([pd.NA] * len(table), dtype="Int64"),
                            worst_depth_rate=np.nan)
    worst = (by_depth.sort_values(["rate", "depth_idx"], kind="stable")
             .groupby(keys, sort=False).first().reset_index()[keys + ["depth_idx", "rate"]]
             .rename(columns={"depth_idx": "worst_depth_idx", "rate": "worst_depth_rate"}))
    out = table.merge(worst, on=keys, how="left")
    out["worst_depth_idx"] = out["worst_depth_idx"].astype("Int64")
    return out


def _oom_lengths(oom: set, combo: str, kv: str) -> set:
    return {n for c, k, n in oom if (c, k) == (combo, kv)}


def _h1_sections(cliffs: list[dict]) -> tuple[dict, dict]:
    """(h1_judged, h1_all), design 12-C. h1_judged: the cliff rows of the H1_JUDGED curves
    ("measured": false, cliff None for a curve without data), how many have a cliff and
    cliff_observed (None when neither was measured). h1_all: how many of the measured C1
    curves of the core phases 1-3 (H1_ALL_CURVES) have a cliff, and which; curves of the
    optional phases (7: K8V4 S3, 8: K only / V only S1, S2) are not counted, so N does not
    depend on how many of them ran."""
    by_curve = {(c["combo"], c["kv"], c["scenario"]): c for c in cliffs}
    rows = []
    for combo, kv, sc in H1_JUDGED:
        c = by_curve.get((combo, kv, sc))
        rows.append({**c, "measured": True} if c is not None else
                    {"combo": combo, "kv": kv, "scenario": sc, "measured": False, "cliff": None,
                     "source": MEASURED, "exploratory": False})
    measured = [r for r in rows if r["measured"]]
    judged = {"curves": rows, "n_curves": len(rows), "n_measured": len(measured),
              "n_with_cliff": sum(bool(r["cliff"]) for r in measured),
              "cliff_observed": any(r["cliff"] for r in measured) if measured else None,
              "definition": H1_DEFINITION, "source": MEASURED, "exploratory": False}
    family = [c for c in cliffs if (c["combo"], c["kv"], c["scenario"]) in H1_ALL_CURVES]
    every = {"n_curves": len(family), "n_with_cliff": sum(c["cliff"] for c in family),
             "with_cliff": [f"{c['combo']} {c['kv']} {c['scenario']}"
                            for c in family if c["cliff"]],
             "family": ("C1 curves of the core phases 1-3 ("
                        + ", ".join(H1_SCENARIOS) + "; optional phases not counted)"),
             "source": MEASURED, "exploratory": False}
    return judged, every


def _cliff_sensitivity(curve_map: dict) -> dict:
    """Post-hoc sensitivity of the cliff drop (docs/posthoc_plan.md, added 2026-11-19 after
    the run1 results were seen): at each drop of CLIFF_SENSITIVITY_DROPS, the H1 counts
    (h1_judged, h1_all) and the first cliff of every curve. H1 stays judged at CLIFF_DROP;
    the other drops are described, not judged."""
    by_drop = []
    for drop in CLIFF_SENSITIVITY_DROPS:
        rows = _cliff_rows(curve_map, drop)
        judged, every = _h1_sections(rows)
        by_drop.append({
            "drop": drop, "registered": abs(drop - CLIFF_DROP) < _EPS,
            "h1_judged_n_with_cliff": judged["n_with_cliff"],
            "h1_judged_n_measured": judged["n_measured"],
            "h1_judged_where": [f"{c['kv']} {c['from_length']} -> {c['to_length']}"
                                for c in judged["curves"] if c["cliff"]],
            "h1_all_n_with_cliff": every["n_with_cliff"], "h1_all_n_curves": every["n_curves"],
            "h1_all_with_cliff": every["with_cliff"],
            "curves_with_cliff": [{k: r[k] for k in ("combo", "kv", "scenario", "from_length",
                                                     "to_length", "drop", "source", "exploratory")}
                                  for r in rows if r["cliff"]],
            "source": MEASURED, "exploratory": True})
    return {"drops": list(CLIFF_SENSITIVITY_DROPS), "registered_drop": CLIFF_DROP,
            "by_drop": by_drop, "post_hoc": True,
            "added": "2026-11-19, after the run1 results were seen (docs/posthoc_plan.md)",
            "note": "H1 is judged at the registered drop only; the other drops are described",
            "source": MEASURED, "exploratory": True}


def _h8_rows(details: dict, onset_of: dict) -> list[dict]:
    """H8 (exploratory, design 12-C) per basic scenario with data of both models: the
    q4_0-q4_0 / f16-f16 ratio of the reliable lengths (MAIN_THRESHOLD) of C1 (Llama) and C3
    (Gemma) side by side, and gemma_more_sensitive = C3's ratio < C1's. A ratio needs both
    lengths (None: a length is "none" or missing); gemma_more_sensitive is None without both
    ratios or when one of the four lengths is censored (it stopped at an out-of-memory or
    unmeasured length, so it is only a lower bound). Design 12-D: phase 4 gives C3 S3 (the S3
    row alone), phase 9 S1 and S2."""
    rows = []
    for sc in BASIC_SCENARIOS:
        row = {"scenario": sc, "kv": Q4_KV, "statement": H8_STATEMENT}
        ratios, censored, seen = {}, False, True
        for combo in ("C1", "C3"):
            base = details.get((combo, BASELINE_KV, sc, MAIN_THRESHOLD))
            mine = details.get((combo, Q4_KV, sc, MAIN_THRESHOLD))
            seen &= base is not None or mine is not None
            censored |= any(d["censored"] for d in (base, mine) if d is not None)
            f16, q4 = (base or {}).get("length"), (mine or {}).get("length")
            ratios[combo] = q4 / f16 if f16 and q4 is not None else None
            key = combo.lower()
            row.update({f"{key}_reliable_f16": f16, f"{key}_reliable_q4": q4,
                        f"{key}_ratio_q4_over_f16": ratios[combo],
                        f"{key}_onset_length": onset_of.get((combo, Q4_KV, sc))})
        if not seen:
            continue
        more = (None if ratios["C1"] is None or ratios["C3"] is None or censored
                else bool(ratios["C3"] < ratios["C1"]))
        rows.append({**row, "censored": censored, "gemma_more_sensitive": more,
                     "source": MEASURED, "exploratory": True})
    return rows


def _curve_sections(df: pd.DataFrame, table: pd.DataFrame, oom: set) -> dict:
    """Reliable lengths (80/90/95 %, each with its slot bootstrap interval reliable_lo /
    reliable_hi), their f16 ratios, cliffs, H1 (h1_judged, h1_all), onset lengths, H8."""
    curve_map = curves(table)
    groups = dict(tuple(df.groupby(["combo", "kv", "scenario"], sort=True))) if len(df) else {}
    reliable, details = [], {}
    for (combo, kv, sc), rates in curve_map.items():
        part = groups.get((combo, kv, sc))
        resampled = _slot_resamples(part) if part is not None and len(part) else None
        for th in THRESHOLDS:
            d = reliable_detail(rates, th, _oom_lengths(oom, combo, kv))
            details[(combo, kv, sc, th)] = d
            lo, hi = _resampled_interval(*resampled, th) if resampled else (None, None)
            reliable.append({"combo": combo, "kv": kv, "scenario": sc, "threshold": th, **d,
                             "reliable_lo": lo, "reliable_hi": hi,
                             "interval_method": RELIABLE_CI_METHOD,
                             "source": MEASURED, "exploratory": _exploratory(combo, sc)})
    ratios = []
    for (combo, kv, sc) in curve_map:
        base = details.get((combo, BASELINE_KV, sc, MAIN_THRESHOLD))
        if kv == BASELINE_KV or base is None:
            continue
        mine = details[(combo, kv, sc, MAIN_THRESHOLD)]
        ratio = (base["length"] / mine["length"]
                 if base["length"] is not None and mine["length"] else None)
        # every ratio is per scenario, so exploratory: the H2 effect size is the pooled
        # S1+S2+S3 paired difference of the confirmatory test (preregistration 4-2)
        ratios.append({"combo": combo, "kv": kv, "scenario": sc, "threshold": MAIN_THRESHOLD,
                       "reliable_f16": base["length"], "reliable_kv": mine["length"],
                       "ratio_f16_over_kv": ratio,
                       "censored": bool(base["censored"] or mine["censored"]),
                       "source": MEASURED, "exploratory": True})
    cliffs = _cliff_rows(curve_map)
    h1_judged, h1_all = _h1_sections(cliffs)
    onsets = []
    for (combo, kv, sc) in curve_map:
        if kv == BASELINE_KV or (combo, BASELINE_KV, sc) not in curve_map:
            continue
        onset, judged, n_mismatch, per_length = _onset(df, _cond(combo, kv, sc),
                                                       _cond(combo, BASELINE_KV, sc), ALPHA)
        # the comparison at the onset length (None without an onset), then every length
        at = next((p for p in per_length if p["length"] == onset), {})
        onsets.append({"combo": combo, "kv": kv, "scenario": sc, "baseline": BASELINE_KV,
                       "onset_length": onset, "lengths_judged": judged,
                       **{k: at.get(k) for k in ONSET_FIELDS},
                       "per_length": per_length,
                       "dropped_ctx_mismatch": n_mismatch, "source": MEASURED,
                       "exploratory": True})
    onset_of = {(o["combo"], o["kv"], o["scenario"]): o["onset_length"] for o in onsets}
    return {"curve_map": curve_map, "details": details, "reliable_lengths": reliable,
            "reliable_ratios": ratios, "cliffs": cliffs, "h1_judged": h1_judged,
            "h1_all": h1_all, "cliff_sensitivity": _cliff_sensitivity(curve_map),
            "onset_lengths": onsets, "h8": _h8_rows(details, onset_of)}


def _failure_sections(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict], list[dict]]:
    """Failure shapes per condition and the H7 failure-shape distribution per combo (design
    12-C: a description only, no threshold). The C1 K-only / V-only rows on S3 are the H4
    failure-shape description (preregistration 2 and 4-1: description under a confirmatory
    hypothesis tested on S3, like H1), so they are not exploratory; the rest is, K only /
    V only on S1 and S2 included (H7)."""
    shapes = failure_shapes(df)
    h4_kvs = {"q4_0-f16", "f16-q4_0"}
    shape_rows = []
    for r in _records(shapes):
        h4 = r["combo"] == "C1" and r["kv"] in h4_kvs and r["scenario"] == "S3"
        shape_rows.append({**r, "h4_description": h4, "source": MEASURED, "exploratory": not h4})
    h7 = []
    for combo, part in (df.groupby("combo", sort=True) if len(df) else []):
        fail = part[~part["correct"]]
        row = {"combo": combo, "n_fail": len(fail)}
        for name in ("refusal", "partial", "wrong_value"):
            k = int((fail["failure"] == name).sum())
            rate, lo, hi = _rate_cols(k, len(fail))
            row.update({f"n_{name}": k, f"{name}_rate": rate, f"{name}_ci_low": lo,
                        f"{name}_ci_high": hi})
        h7.append({**row, "source": MEASURED, "exploratory": True})
    return shapes, shape_rows, h7


def _memory_sections(mem: list[MemPoint], curve_map: dict, details: dict) -> dict:
    """Fit lengths for GPU_SIZES_GIB x RESERVES_GIB, the H5 table and H6 ratios. Each of
    these rows carries shared_gpu over the memory points it was computed from (_shared_any:
    true if any point had other GPU processes, null if unknown); fit and H5 rows carry
    "extrapolated" (fit_length_detail).

    H5 (design 12-C), per curve of H5_SCENARIOS (S1 and S3, each): gap = fit_doc_length -
    reliable_length ("none" counts as 0; positive: more fits than is read reliably),
    gap_censored when the reliable length is censored (then the gap is an upper bound), and
    the f16-f16 row's gap of the same combo, scenario, GPU size and reserve alongside
    (gap_f16, gap_f16_censored; None on the f16-f16 rows). H6: judged at the largest ctx
    where both conditions have usable points; supported iff ratio < H6_SUPPORT_BELOW."""
    by_cond: dict[Cond, list[MemPoint]] = {}
    for p in mem:
        by_cond.setdefault((p.combo_id, p.kv), []).append(p)
    fits, unavailable = [], []
    for (combo, kv), pts in sorted(by_cond.items()):
        try:
            slope, intercept = fit_line(pts)
            if slope <= 0:
                raise ValueError(f"memory does not grow with ctx (slope {float(slope):.6f})")
        except ValueError as e:
            unavailable.append({"combo": combo, "kv": kv, "reason": str(e)})
            continue
        shared = _shared_any(p.shared_gpu for p in _ok(pts))
        for g in GPU_SIZES_GIB:
            for r in RESERVES_GIB:
                ctx, extrapolated = fit_length_detail(pts, g, r)
                fits.append({"combo": combo, "kv": kv, "gpu_gib": g, "reserve_gib": r, "ctx": ctx,
                             "doc_length": fit_doc_length(ctx), "extrapolated": extrapolated,
                             "n_points": len(_ok(pts)),
                             "slope_mib_per_token": slope, "intercept_mib": intercept,
                             "shared_gpu": shared, "source": COMPUTED, "exploratory": True})
    fit_of = {(f["combo"], f["kv"], f["gpu_gib"], f["reserve_gib"]): f for f in fits}
    h5 = []
    for (combo, kv, sc) in curve_map:
        if sc not in H5_SCENARIOS:
            continue
        d = details[(combo, kv, sc, MAIN_THRESHOLD)]
        for g in GPU_SIZES_GIB:
            for r in RESERVES_GIB:
                f = fit_of.get((combo, kv, g, r))
                if f is None:
                    continue
                rel = d["length"]
                h5.append({"combo": combo, "scenario": sc, "kv": kv, "gpu_gib": g, "reserve_gib": r,
                           "fit_ctx": f["ctx"], "fit_doc_length": f["doc_length"],
                           "extrapolated": f["extrapolated"],
                           "reliable_length": {"value": rel, "censored": d["censored"],
                                               "source": MEASURED},
                           "usable_length": min(f["doc_length"], rel or 0),
                           "usable_censored": bool(d["censored"] and f["doc_length"] > (rel or 0)),
                           "gap": f["doc_length"] - (rel or 0), "gap_censored": bool(d["censored"]),
                           "gap_f16": None, "gap_f16_censored": None,
                           "shared_gpu": f["shared_gpu"], "source": COMPUTED, "exploratory": True})
    h5_base = {(h["combo"], h["scenario"], h["gpu_gib"], h["reserve_gib"]): h
               for h in h5 if h["kv"] == BASELINE_KV}
    for h in h5:
        base = h5_base.get((h["combo"], h["scenario"], h["gpu_gib"], h["reserve_gib"]))
        if h["kv"] == BASELINE_KV or base is None:
            continue
        h["gap_f16"], h["gap_f16_censored"] = base["gap"], base["gap_censored"]
    h6_rows, h6_judge = [], []
    ok_mem = _ok(mem)
    for combo in sorted({p.combo_id for p in ok_mem}):
        pts = [p for p in ok_mem if p.combo_id == combo]
        base_ctx = {p.ctx for p in pts if p.kv == BASELINE_KV}
        for kv in sorted({p.kv for p in pts} - {BASELINE_KV}):
            ctxs = sorted({p.ctx for p in pts if p.kv == kv} & base_ctx)
            per_ctx = {}
            for ctx in ctxs:
                # per-field sources: the actual saving is a difference of GPU readings
                # (measured); the theoretical saving and the ratio are computed
                actual, theory = _h6_parts(pts, kv, ctx)
                used = [p for p in pts if p.ctx == ctx and p.kv in (BASELINE_KV, kv)]
                per_ctx[ctx] = {"combo": combo, "kv": kv, "ctx": ctx,
                                "actual_saving_mib": {"value": actual, "source": MEASURED},
                                "theoretical_saving_mib": {"value": theory, "source": COMPUTED},
                                "ratio": actual / theory,
                                "shared_gpu": _shared_any(p.shared_gpu for p in used),
                                "source": COMPUTED, "exploratory": True}
                h6_rows.append(per_ctx[ctx])
            if ctxs:      # judged at the largest ctx where both are "ok"
                top = per_ctx[max(ctxs)]
                h6_judge.append({**top, "supported": bool(top["ratio"] < H6_SUPPORT_BELOW)})
    return {"fit_lengths": fits, "fit_unavailable": unavailable, "h5": h5,
            "h6": {"ratios": h6_rows, "judgement": h6_judge}}


def analyze_run(results_dir: Path, run_id: str, tasks_dir: Path, out_dir: Path,
                remeasure_run_ids: tuple[str, ...] = ()) -> dict:
    """Analyse results/<run_id> (plus re-measure runs, oldest first) and write summary.json,
    success_by_length.csv, success_by_depth.csv, failure_shapes.csv and
    answer_confidence.csv into out_dir. Returns the summary as written."""
    results_dir, out_dir = Path(results_dir), Path(out_dir)
    runs = _RunSet([results_dir / r for r in (run_id, *remeasure_run_ids)], tasks_dir)
    if not any(_job_kind(j) == "phase" for j in runs.runs[0].jobs):
        raise AnalysisError(f"no phase<N> result folder in {runs.runs[0].path}")
    main = runs.load("phase")
    rerun, single = runs.load("rerun"), runs.load("rerun_1gpu")
    df, oom = main.df, main.oom
    shared = {(c["combo"], c["kv"]): c["shared_gpu"] for c in main.report["conditions"]}
    full_n = len(DEPTHS) * REPS

    table = success_table(df, oom, main.scenarios)
    table["shared_gpu"] = [shared.get((c, k)) for c, k in zip(table["combo"], table["kv"])]
    by_depth = success_by_depth(df)
    table = _with_worst_depth(table, by_depth)
    cs = _curve_sections(df, table, oom)
    # rows as dicts (not through a DataFrame): H3 has quads and no b / c, the others pairs
    conf_rows = [{**_jsonable(r), "source": MEASURED, "exploratory": False}
                 for r in _confirmatory_rows(df, oom)]
    h3_sens = h3_sensitivity(df, next(r for r in conf_rows if r["hypothesis"] == "H3"))
    expl_rows = [{**r, "source": MEASURED, "exploratory": True}
                 for r in _records(exploratory_tests(df, oom))]
    shapes, shape_rows, h7 = _failure_sections(df)
    mem, mem_report = runs.memory()
    fitted = _ok(mem)               # the points fits and H6 use; the others are listed
    ms = _memory_sections(mem, cs["curve_map"], cs["details"])
    flag_shared = lambda rows: [{**r, "shared_gpu": shared.get((r["combo"], r["kv"])),
                                 "source": MEASURED, "exploratory": True} for r in rows]

    def against_phases(again: Loaded, measure) -> dict | None:
        """Outputs of a rerun-subset folder against the phase trials; None without it.
        n_rerun_reduced_ctx: its valid trials answered at a server ctx below their combo's
        (Combo.ctx; flagged reduced_ctx): one 16 GB GPU may run out of memory where the pair
        did not."""
        if not (len(again.df_all) or again.status):
            return None
        return {**measure(df, again.df), "n_rerun_valid": len(again.df),
                "n_rerun_invalid": int((~again.df_all["valid"].astype(bool)).sum()),
                "n_rerun_reduced_ctx": int(again.df["reduced_ctx"].sum()) if len(again.df) else 0,
                "kv_mismatch": again.report["kv_mismatch"], "source": MEASURED,
                "exploratory": True}

    summary = {
        "run_id": run_id,
        "remeasure_run_ids": list(remeasure_run_ids),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "preregistration": "docs/preregistration.md",
        "parameters": {"alpha": ALPHA, "correction": "holm", "evaluable_share": EVALUABLE_SHARE,
                       "z": Z95, "thresholds": THRESHOLDS,
                       "main_threshold": MAIN_THRESHOLD, "cliff_drop": CLIFF_DROP,
                       "cliff_sensitivity_drops": CLIFF_SENSITIVITY_DROPS,
                       "h1_judged_curves": [" ".join(c) for c in H1_JUDGED],
                       "equivalence_margin": EQUIVALENCE_MARGIN,
                       "h5_scenarios": H5_SCENARIOS, "h6_support_below": H6_SUPPORT_BELOW,
                       "char_match_bins": CHAR_MATCH_BINS, "gpu_sizes_gib": GPU_SIZES_GIB,
                       "reserves_gib": RESERVES_GIB, "ctx_size": CTX_SIZE,
                       "ctx_headroom": CTX_HEADROOM, "lengths": LENGTHS, "depths": DEPTHS,
                       "reps": REPS, "bootstrap_reps": BOOTSTRAP_REPS, "bootstrap_seed": SEED},
        "paired_methods": {
            "applies_to": ["confirmatory.tests", "exploratory_tests", "h3_sensitivity",
                           "eight_bit"],
            "unit": "slot (depth_idx, rep), 25 slots",
            "p": "exact two-sided sign-flip test over the slot sums of the paired differences "
                 "(a slot's sum holds every pair of that slot: over lengths, and over "
                 "scenarios where a comparison pools them, as H2 and the S1+S2+S3 "
                 "exploratory comparisons do; H3: the quad interactions x = (S3 drop) - "
                 "(S3c drop), over lengths)",
            "diff_ci": "slot bootstrap 95 % percentile interval (bootstrap_reps resamples of "
                       "the slots, seed bootstrap_seed)",
            "p_pairs_mcnemar": MCNEMAR_REFERENCE,
            "same_ctx": "pairs (H3: quads) whose trials ran at different server ctx are "
                        "dropped and counted: dropped_ctx_mismatch, ctx_mismatch_lengths",
            "onset_lengths": "per length: exact McNemar over the 25 pairs (one per slot) and "
                             "the Agresti-Min 95 % interval of the difference (per_length; "
                             "n, diff and interval of the onset length on the row), same ctx "
                             "rule"},
        "tables": {"success_by_length": "success_by_length.csv",
                   "success_by_depth": "success_by_depth.csv",
                   "failure_shapes": "failure_shapes.csv",
                   "answer_confidence": "answer_confidence.csv"},
        "versions": runs.versions(),
        "data": {
            "conditions": main.report["conditions"],
            "totals": {"n_trials": len(main.df_all), "n_valid": len(df),
                       "n_invalid": len(main.df_all) - len(df),
                       "n_reduced_ctx": int(df["reduced_ctx"].sum()) if len(df) else 0,
                       "n_oom_cells": len(oom),
                       "n_cells_below_full_n": int(((table["n"] > 0) & (table["n"] < full_n)).sum()),
                       "source": MEASURED},
            "kv_mismatch": main.report["kv_mismatch"],
            "ignored_remeasure": main.report["ignored_remeasure"],
            "status_problems": main.report["status_problems"],
            "oom_cells": [{"combo": c, "kv": k, "length": n, "shared_gpu": shared.get((c, k)),
                           "source": MEASURED} for c, k, n in sorted(oom)],
            "incomplete_cells": [{"combo": r["combo"], "kv": r["kv"], "scenario": r["scenario"],
                                  "length": r["length"], "n": r["n"], "source": MEASURED}
                                 for r in _records(table) if 0 < r["n"] < full_n],
        },
        "confirmatory": {"test": "exact two-sided sign-flip test over the 25 slots (see "
                                 "paired_methods); H3: interaction of quads",
                         "correction": "holm over the evaluable tests among H2, H3, H4",
                         "evaluable_rule": "at least 1 unit and at least half of the registered "
                                           "units (H2 600 pairs, H3 200 quads, H4 200 pairs)",
                         "n_tests": len(conf_rows),
                         "n_evaluable": sum(bool(r["evaluable"]) for r in conf_rows),
                         "source": MEASURED, "tests": conf_rows},
        "h1_judged": cs["h1_judged"],
        "h1_all": cs["h1_all"],
        "h3_sensitivity": h3_sens,
        "eight_bit": eight_bit_equivalence(df, oom),
        "exploratory_tests": expl_rows,
        "reliable_lengths": cs["reliable_lengths"],
        "reliable_ratios": cs["reliable_ratios"],
        "cliffs": cs["cliffs"],
        "cliff_sensitivity": cs["cliff_sensitivity"],
        "onset_lengths": cs["onset_lengths"],
        "fit_lengths": ms["fit_lengths"],
        "h5": ms["h5"],
        "h6": ms["h6"],
        "memory": {"kv_mismatch": mem_report["kv_mismatch"],
                   "ignored_remeasure": mem_report["ignored_remeasure"],
                   "fit_unavailable": ms["fit_unavailable"],
                   "excluded_points": [{"combo": p.combo_id, "kv": p.kv, "ctx": p.ctx,
                                        "status": p.status, "long_status": p.long_status,
                                        "source": MEASURED}
                                       for p in mem if p not in fitted],
                   # the server starts at this ctx, but cannot process a document that long
                   "long_oom": [{"combo": p.combo_id, "kv": p.kv, "ctx": p.ctx,
                                 "length": fit_doc_length(p.ctx), "shared_gpu": p.shared_gpu,
                                 "source": MEASURED}
                                for p in mem if p.status == "ok" and p.long_status == "oom"]},
        "speed": {"overall": flag_shared(_speed_overall(df)),
                  "by_length": flag_shared(_records(speed_table(df)))},
        "failure_shapes": shape_rows,
        "h7": h7,
        "h8": cs["h8"],
        "reproducibility": against_phases(rerun, _reproducibility_detail),    # on the pair
        "split_invariance": against_phases(single, split_invariance),        # one GPU (12-C)
    }
    summary = _jsonable(summary)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "success_by_length.csv", index=False)
    by_depth.to_csv(out_dir / "success_by_depth.csv", index=False)
    shapes.to_csv(out_dir / "failure_shapes.csv", index=False)
    answer_confidence(df).to_csv(out_dir / "answer_confidence.csv", index=False)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return summary
