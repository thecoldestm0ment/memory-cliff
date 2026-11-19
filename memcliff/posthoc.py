"""Post-hoc comparisons across runs (docs/posthoc_plan.md).

The registered experiment (run1, phases 1-9) is analysed by memcliff.analysis.analyze_run,
which this module leaves as it is. The post-hoc runs (run_post, run_rot, run_rep2) are
compared here, with each other and with run1, by the comparisons fixed in
docs/posthoc_plan.md before they ran (POSTHOC_COMPARISONS; the difference is A - B), with
the method of the registered confirmatory tests:

- each side's trials are read and scored by analysis.load_all (its data rules: the last
  record of a trial counts, invalid records are left out, a kv_mismatch excludes its
  condition of that job folder, task files are checked against their manifest) from the
  side's run folder <results_dir>/<run_id> against its task folder (tasks or tasks_rep2,
  relative to the working folder, base_dir), then narrowed to the side's job folder, combo,
  KV condition and scenarios;
- analysis.run_comparison pairs the two sides by (scenario, length, depth_idx, rep), drops
  pairs whose trials ran at different server ctx, and gives b (only A correct), c (only B
  correct), the rates of A and B over the pairs, p of the exact sign-flip test over the 25
  slot sums (sign_flip_p) and the slot bootstrap 95 % interval of the difference
  (slot_bootstrap_ci: BOOTSTRAP_REPS resamples, seed config.SEED);
- Holm (alpha 0.05) over every primary comparison (the 9 of the plan), one whose status is
  not "ok" counted as p = 1, so the family never shrinks; the secondary ones are described
  without correction (no holm_p). The summary is "interim" while a primary comparison is
  not "ok" or has fewer pairs than the design (n_pairs < n_expected).
- n_matched_distractor (described, not tested): the valid trials that answered a distractor
  value (scoring.matched_distractor, S4 and S7; 0 elsewhere), per side in summary.json and
  per length in success_by_length.csv.

Status of a comparison: "not run" while a side has no result folder or no trial of its
condition (the trial counts are reported); "error" when a side cannot be read, ran with
attention rotation other than the comparison needs (job_meta.json env_vars: rotation off
when LLAMA_ATTN_ROT_DISABLE is set and atoi(value) != 0, as llama.cpp b12342 reads it; unset
or 0: on), has its condition excluded by a kv_mismatch status line, reads a task folder
holding the other task set (tasks_rep2: manifest "seed" REPLICATION_SEED and "doc_shift"
REPLICATION_DOC_SHIFT; any other folder: neither key), when sides from different job
folders ran with a different llama-server, build or model (job_meta.json
llama_server_version, build_options, model), when sides from different runs or task folders
used different task files (the sha256 of each scenario's file, from each side's
job_meta.json, else its manifest), or when no trial pairs; else "ok". Comparisons name job
folders only: their phase numbers are not looked up in config.PHASES.

f16_rotation_check: llama.cpp b12342 rotates quantized KV only, so f16-f16 should answer the
same with rotation off. It matches the C1 f16-f16 answers of run_rot/dry_run (rotation off)
and run1/dry_run by trial key and counts identical outputs; the two dry runs must have used
the same llama-server (llama_server_version) and GPU model (gpu_names).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import pandas as pd

from memcliff.analysis import (
    ALPHA, BOOTSTRAP_REPS, JOB_META, MANIFEST, MEASURED, TRIAL_COLS, AnalysisError, Comparison,
    Loaded, _jsonable, _read_jsonl, holm, load_all, run_comparison, success_table,
)
from memcliff.config import (
    COMBOS, DEFAULT_TASKS_DIR, REGISTERED_RUN_ID, REPLICATION_DOC_SHIFT, REPLICATION_SEED,
    REPLICATION_TASKS_DIR, ROTATION_OFF_VAR, SEED,
)

PLAN = "docs/posthoc_plan.md"
PRIMARY, SECONDARY = "primary", "secondary"
ROTATION_ON, ROTATION_OFF = "on", "off"
OK, NOT_RUN, ERROR = "ok", "not run", "error"
ROTATION_RUN_ID = "run_rot"
DRY_RUN_FOLDER = "dry_run"          # memcliff.cli: C1's dry-run folder
F16_CHECK_COMBO, F16_CHECK_KV = "C1", "f16-f16"
# job_meta.json entries two sides from different job folders must share (recorded per side)
IDENTITY_KEYS = ("llama_server_version", "build_options", "model")
# job_meta.json entries the two dry runs of f16_rotation_check must share
F16_CHECK_KEYS = ("llama_server_version", "gpu_names")

# fields of analysis.run_comparison kept for a comparison (None unless its status is "ok")
TEST_FIELDS = ("paired_by", "n_expected", "n_pairs", "n_slots", "n_dropped", "dropped_oom",
               "dropped_ctx_mismatch", "ctx_mismatch_lengths", "dropped_invalid_or_missing",
               "n_reduced_ctx_pairs", "b", "c", "rate_a", "rate_b", "diff", "diff_ci_low",
               "diff_ci_high", "p", "p_pairs_mcnemar")
COMPARISON_COLS = ("id", "family", "status", "detail", "cond_a", "cond_b", "rotation_a",
                   "rotation_b", "n_trials_a", "n_valid_a", "n_trials_b", "n_valid_b",
                   *TEST_FIELDS, "holm_p")
LENGTH_COLS = ("run_id", "job", "combo", "kv", "scenario", "length", "k", "n", "rate",
               "n_matched_distractor")
# scenarios with distractor values (scoring.matched_distractor); counted as 0 elsewhere
DISTRACTOR_SCENARIOS = ("S4", "S7")
# columns of the two sides' trials that run_comparison reads
PAIR_COLS = ("run_id", "job", *TRIAL_COLS, "correct", "ctx", "reduced_ctx")


@dataclass(frozen=True)
class Side:
    """One side of a comparison: the trials of one condition in one job folder of a run."""
    run_id: str
    job: str                      # job folder, e.g. "phase9"
    combo: str
    kv: str                       # e.g. "q4_0-q4_0"
    scenarios: tuple[str, ...]
    tasks_dir: str                # "tasks" or "tasks_rep2" (the replication task set),
                                  # relative to the working folder
    rotation: str                 # "on" or "off": attention rotation the side must have run with

    def __post_init__(self):
        if self.rotation not in (ROTATION_ON, ROTATION_OFF):
            raise ValueError(f"rotation must be {ROTATION_ON!r} or {ROTATION_OFF!r}")
        if not self.scenarios:
            raise ValueError("a side needs at least one scenario")

    @property
    def where(self) -> str:
        return f"{self.run_id}/{self.job}"

    @property
    def label(self) -> str:
        return f"{self.where} {self.combo} {self.kv} {'+'.join(self.scenarios)}"


@dataclass(frozen=True)
class PosthocComparison:
    id: str
    family: str                   # "primary" (Holm) or "secondary" (described only)
    a: Side
    b: Side
    description: str

    def __post_init__(self):
        if self.family not in (PRIMARY, SECONDARY):
            raise ValueError(f"family must be {PRIMARY!r} or {SECONDARY!r}")
        if self.a.scenarios != self.b.scenarios:
            raise ValueError(f"{self.id}: both sides need the same scenarios (pairs by "
                             "scenario, length, depth_idx, rep)")


S1 = ("S1",)
S1_S3 = ("S1", "S2", "S3")
S7 = ("S7",)


def _side(run_id: str, phase: int, combo: str, kv: str, scenarios: tuple[str, ...],
          tasks_dir: str = DEFAULT_TASKS_DIR, rotation: str = ROTATION_ON) -> Side:
    return Side(run_id, f"phase{phase}", combo, kv, scenarios, tasks_dir, rotation)


_GEMMA_F16 = _side(REGISTERED_RUN_ID, 9, "C3", "f16-f16", S1)
_GEMMA_KONLY = _side("run_post", 11, "C3", "q4_0-f16", S1)
_GEMMA_VONLY = _side("run_post", 11, "C3", "f16-q4_0", S1)
_LLAMA_Q4_ROT_OFF = _side(ROTATION_RUN_ID, 13, "C1", "q4_0-q4_0", S1_S3, rotation=ROTATION_OFF)
_GEMMA_Q4_ROT_OFF = _side(ROTATION_RUN_ID, 14, "C3", "q4_0-q4_0", S1, rotation=ROTATION_OFF)

# docs/posthoc_plan.md, "비교 목록": the 11 comparisons, in its order
POSTHOC_COMPARISONS: tuple[PosthocComparison, ...] = (
    PosthocComparison("gemma_q8_vs_f16_S1", PRIMARY,
                      _side("run_post", 10, "C3", "q8_0-q8_0", S1), _GEMMA_F16,
                      "Gemma (C3) S1: 8-bit KV q8_0-q8_0 vs f16-f16 (run1)"),
    PosthocComparison("gemma_konly_vs_f16_S1", PRIMARY, _GEMMA_KONLY, _GEMMA_F16,
                      "Gemma (C3) S1: K only 4-bit q4_0-f16 vs f16-f16 (run1)"),
    PosthocComparison("gemma_vonly_vs_f16_S1", PRIMARY, _GEMMA_VONLY, _GEMMA_F16,
                      "Gemma (C3) S1: V only 4-bit f16-q4_0 vs f16-f16 (run1)"),
    PosthocComparison("gemma_konly_vs_vonly_S1", PRIMARY, _GEMMA_KONLY, _GEMMA_VONLY,
                      "Gemma (C3) S1: K only q4_0-f16 vs V only f16-q4_0"),
    PosthocComparison("llama_q4_rotoff_vs_f16_S1S2S3", PRIMARY, _LLAMA_Q4_ROT_OFF,
                      _side(REGISTERED_RUN_ID, 1, "C1", "f16-f16", S1_S3),
                      "Llama (C1) S1+S2+S3: q4_0-q4_0 with rotation off vs f16-f16 (run1; "
                      "f16 KV is not rotated)"),
    PosthocComparison("gemma_q4_rotoff_vs_f16_S1", PRIMARY, _GEMMA_Q4_ROT_OFF, _GEMMA_F16,
                      "Gemma (C3) S1: q4_0-q4_0 with rotation off vs f16-f16 (run1; f16 KV "
                      "is not rotated)"),
    PosthocComparison("gemma_q4_vs_f16_S1_rep2", PRIMARY,
                      _side("run_rep2", 12, "C3", "q4_0-q4_0", S1, REPLICATION_TASKS_DIR),
                      _side("run_rep2", 12, "C3", "f16-f16", S1, REPLICATION_TASKS_DIR),
                      f"Gemma (C3) S1 replication on new tasks ({REPLICATION_TASKS_DIR}: seed "
                      f"{REPLICATION_SEED}, doc_shift {REPLICATION_DOC_SHIFT}): q4_0-q4_0 vs "
                      "f16-f16"),
    PosthocComparison("llama_q4_vs_f16_S7", PRIMARY,
                      _side("run_post", 15, "C1", "q4_0-q4_0", S7),
                      _side("run_post", 15, "C1", "f16-f16", S7),
                      "Llama (C1) S7 (multi-key): q4_0-q4_0 vs f16-f16"),
    PosthocComparison("gemma_q4_vs_f16_S7", PRIMARY,
                      _side("run_post", 16, "C3", "q4_0-q4_0", S7),
                      _side("run_post", 16, "C3", "f16-f16", S7),
                      "Gemma (C3) S7 (multi-key): q4_0-q4_0 vs f16-f16"),
    PosthocComparison("llama_q4_rotoff_vs_roton_S1S2S3", SECONDARY, _LLAMA_Q4_ROT_OFF,
                      _side(REGISTERED_RUN_ID, 1, "C1", "q4_0-q4_0", S1_S3),
                      "Llama (C1) S1+S2+S3: q4_0-q4_0 with rotation off vs on (run1)"),
    PosthocComparison("gemma_q4_rotoff_vs_roton_S1", SECONDARY, _GEMMA_Q4_ROT_OFF,
                      _side(REGISTERED_RUN_ID, 9, "C3", "q4_0-q4_0", S1),
                      "Gemma (C3) S1: q4_0-q4_0 with rotation off vs on (run1)"),
)


# ---------------------------------------------------------------- rotation
def _atoi(text: str) -> int:
    """C atoi: leading whitespace, an optional sign, then digits; 0 without digits."""
    m = re.match(r"\s*([+-]?\d+)", text)
    return int(m.group(1)) if m else 0


def rotation_value(meta: Mapping | None) -> str | None:
    """LLAMA_ATTN_ROT_DISABLE as a job_meta.json recorded it (env_vars), or None if unset."""
    env = (meta or {}).get("env_vars") or {}
    return env.get(ROTATION_OFF_VAR) if isinstance(env, Mapping) else None


def rotation_of(meta: Mapping | None) -> str:
    """Attention rotation a job folder ran with, from its job_meta.json: "off" when
    LLAMA_ATTN_ROT_DISABLE was set and atoi(value) != 0 (llama.cpp b12342), else "on" (unset,
    0, or no env_vars recorded)."""
    value = rotation_value(meta)
    return ROTATION_OFF if value is not None and _atoi(str(value)) != 0 else ROTATION_ON


def _job_meta(job_dir: Path) -> dict:
    path = job_dir / JOB_META
    if not path.is_file():
        return {}
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise AnalysisError(f"{path} is not valid JSON: {e}") from None
    return meta if isinstance(meta, dict) else {}


# ---------------------------------------------------------------- reading the sides
@dataclass
class _SideData:
    status: str                   # OK, NOT_RUN or ERROR
    detail: str | None = None
    rotation: str | None = None   # what the job folder ran with
    meta: dict | None = None      # its job_meta.json
    df: pd.DataFrame | None = None  # its valid trials of the side's condition, scored
    oom: frozenset = frozenset()  # out-of-memory cells (combo, kv, length) of the condition
    n_trials: int = 0             # trials recorded (last record per trial), invalid included
    n_valid: int = 0


class _Reader:
    """Runs loaded once per (run_id, tasks_dir); sides read once each."""

    def __init__(self, results_dir: Path, base_dir: Path):
        self.results_dir, self.base_dir = results_dir, base_dir
        self._runs: dict[tuple[str, str], Loaded | str] = {}
        self._sides: dict[Side, _SideData] = {}
        self._manifests: dict[Path, dict | None] = {}

    def _run(self, run_id: str, tasks_dir: str) -> Loaded:
        key = (run_id, tasks_dir)
        if key not in self._runs:
            try:
                self._runs[key] = load_all([self.results_dir / run_id], self.base_dir / tasks_dir)
            except AnalysisError as e:
                self._runs[key] = str(e)
            except json.JSONDecodeError as e:     # load_all reads task manifests unguarded
                self._runs[key] = (f"a task manifest under {self.base_dir / tasks_dir} is not "
                                   f"valid JSON: {e}")
        got = self._runs[key]
        if isinstance(got, str):
            raise AnalysisError(got)
        return got

    def manifest(self, path: Path) -> dict | None:
        """The task manifest at `path`, None if there is none; AnalysisError if unreadable."""
        if path not in self._manifests:
            if not path.is_file():
                self._manifests[path] = None
            else:
                try:
                    manifest = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError) as e:
                    raise AnalysisError(f"{path} cannot be read as JSON: {e}") from None
                if not isinstance(manifest, dict):
                    raise AnalysisError(f"{path} is not a task manifest (a JSON object)")
                self._manifests[path] = manifest
        return self._manifests[path]

    def side(self, side: Side) -> _SideData:
        if side not in self._sides:
            self._sides[side] = self._read(side)
        return self._sides[side]

    def _read(self, side: Side) -> _SideData:
        job_dir = self.results_dir / side.run_id / side.job
        if not job_dir.is_dir():
            return _SideData(NOT_RUN, f"{side.where} not found")
        try:
            loaded = self._run(side.run_id, side.tasks_dir)
            meta = _job_meta(job_dir)
            other_set = self.task_set_problem(side)
        except AnalysisError as e:
            return _SideData(ERROR, f"{side.run_id} (tasks folder {side.tasks_dir}): {e}")
        if not meta:      # only the lock file: its command stopped before starting
            return _SideData(NOT_RUN, f"{side.where} has not started (no {JOB_META})")

        def mine(df: pd.DataFrame) -> pd.DataFrame:
            mask = ((df["job"] == side.job) & (df["combo"] == side.combo) & (df["kv"] == side.kv)
                    & df["scenario"].isin(side.scenarios))
            return df[mask]

        df, n_trials = mine(loaded.df), len(mine(loaded.df_all))
        oom = frozenset(c for c in loaded.oom if c[:2] == (side.combo, side.kv))
        data = _SideData(OK, None, rotation_of(meta), meta, df, oom, n_trials, len(df))
        # analysis.load_all leaves out a condition with a kv_mismatch line in its job folder
        mismatch = [r for r in loaded.report["kv_mismatch"]
                    if (r["combo"], r["kv"], r["job"]) == (side.combo, side.kv, side.job)]
        if data.rotation != side.rotation:
            value = rotation_value(meta)
            found = f"{ROTATION_OFF_VAR} unset" if value is None else f"{ROTATION_OFF_VAR}={value}"
            data.status, data.detail = ERROR, (
                f"rotation mismatch: {side.where} ran with attention rotation {data.rotation} "
                f"({found}), this comparison needs it {side.rotation}")
        elif mismatch:
            m = mismatch[0]
            data.status, data.detail = ERROR, (
                f"kv_mismatch: {side.combo} {side.kv} of {side.where} is excluded (a kv_mismatch "
                f"status line; {m['n_records_excluded']} records left out"
                + (f"; {m['detail']}" if m.get("detail") else "") + ")")
        elif other_set:
            data.status, data.detail = ERROR, other_set
        elif not n_trials:
            data.status, data.detail = NOT_RUN, (f"no trial of {side.combo} {side.kv} "
                                                 f"{'+'.join(side.scenarios)} in {side.where}")
        return data

    def task_set_problem(self, side: Side) -> str | None:
        """Why the side's task folder holds another task set than it names, or None:
        REPLICATION_TASKS_DIR needs a manifest with "seed" REPLICATION_SEED and "doc_shift"
        REPLICATION_DOC_SHIFT (gen-tasks --seed --doc-shift), any other folder one without
        these keys (the default task set). No manifest: not judged (scoring the side's trials
        needs it, load_all names it). AnalysisError if it cannot be read."""
        from memcliff.cli import MANIFEST_DOC_SHIFT, MANIFEST_SEED   # its manifest keys
        path = self.base_dir / side.tasks_dir / COMBOS[side.combo].model.id / MANIFEST
        manifest = self.manifest(path)
        if manifest is None:
            return None
        built = {k: manifest[k] for k in (MANIFEST_SEED, MANIFEST_DOC_SHIFT) if k in manifest}
        needed = ({MANIFEST_SEED: REPLICATION_SEED, MANIFEST_DOC_SHIFT: REPLICATION_DOC_SHIFT}
                  if side.tasks_dir == REPLICATION_TASKS_DIR else {})
        if built == needed:
            return None

        def task_set(keys: dict) -> str:
            return (f"seed {keys.get(MANIFEST_SEED, SEED)}, doc_shift "
                    f"{keys.get(MANIFEST_DOC_SHIFT, 0)}" if keys else "the default task set")
        return (f"task set mismatch: {path} was built with {task_set(built)}, {side.where} "
                f"{side.combo} {side.kv} needs {task_set(needed)} in {side.tasks_dir}")

    def task_sha(self, side: Side, data: _SideData, scenario: str) -> str | None:
        """sha256 of the side's task file of `scenario`: from its job_meta.json, else from the
        manifest of its task folder (AnalysisError if that cannot be read)."""
        tasks = (data.meta or {}).get("tasks") or {}
        name = f"{scenario}.jsonl"
        sha = (tasks.get("files") or {}).get(name)
        if sha is None and tasks.get("model_id"):
            manifest = self.manifest(self.base_dir / side.tasks_dir / tasks["model_id"] / MANIFEST)
            sha = (manifest or {}).get(name)
        return sha


def _cond(side: Side) -> dict:
    return {"run_id": side.run_id, "job": side.job, "combo": side.combo, "kv": side.kv,
            "scenario": side.scenarios}


def _matched_distractor(df: pd.DataFrame) -> pd.Series:
    """Per trial: answered a distractor value (scoring.matched_distractor; S4 and S7 only)."""
    return df["scenario"].isin(DISTRACTOR_SCENARIOS) & df["matched_distractor"].astype(bool)


def _side_info(side: Side, data: _SideData) -> dict:
    """n_matched_distractor: valid trials of the side's condition that answered a distractor
    value (0 without trials, and for scenarios other than S4 and S7)."""
    n_matched = (int(_matched_distractor(data.df).sum())
                 if data.df is not None and len(data.df) else 0)
    return {"run_id": side.run_id, "job": side.job, "combo": side.combo, "kv": side.kv,
            "scenarios": list(side.scenarios), "tasks_dir": side.tasks_dir,
            "rotation_needed": side.rotation, "rotation": data.rotation, "status": data.status,
            "detail": data.detail, "n_trials": data.n_trials, "n_valid": data.n_valid,
            "n_matched_distractor": n_matched,
            **{k: (data.meta or {}).get(k) for k in IDENTITY_KEYS}, "source": MEASURED}


def _short(value, limit: int = 80) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return text if len(text) <= limit else text[:limit - 3] + "..."


def _identity_differs(cmp: PosthocComparison, da: _SideData, db: _SideData) -> str | None:
    """Which of IDENTITY_KEYS (llama-server, build, model) differ between the sides'
    job_meta.json, or None. Checked only when they come from different job folders."""
    a, b = cmp.a, cmp.b
    if (a.run_id, a.job) == (b.run_id, b.job):
        return None
    meta_a, meta_b = da.meta or {}, db.meta or {}
    differ = [k for k in IDENTITY_KEYS if meta_a.get(k) != meta_b.get(k)]
    if not differ:
        return None
    return (f"{a.where} and {b.where} ran with a different {', '.join(differ)} ("
            + "; ".join(f"{k}: {_short(meta_a.get(k))} vs {_short(meta_b.get(k))}"
                        for k in differ)
            + "; job_meta.json)")


def _task_files_differ(reader: _Reader, cmp: PosthocComparison, da: _SideData,
                       db: _SideData) -> str | None:
    """Why the sides' tasks differ, or None. Checked only when they come from different runs
    or task folders (one run's job folders were all checked against one manifest)."""
    a, b = cmp.a, cmp.b
    if (a.run_id, a.tasks_dir) == (b.run_id, b.tasks_dir):
        return None
    differ = []
    for sc in a.scenarios:
        sha_a, sha_b = reader.task_sha(a, da, sc), reader.task_sha(b, db, sc)
        if sha_a is None or sha_a != sha_b:
            differ.append(f"{sc}.jsonl {a.where} ({a.tasks_dir}) {str(sha_a)[:12]} vs "
                          f"{b.where} ({b.tasks_dir}) {str(sha_b)[:12]}")
    if not differ:
        return None
    return ("task files differ: " + "; ".join(differ) + " (pairs need the same task of each "
            "scenario, length, depth and rep)")


def _compare(reader: _Reader, cmp: PosthocComparison) -> dict:
    da, db = reader.side(cmp.a), reader.side(cmp.b)
    row = {"id": cmp.id, "family": cmp.family, "description": cmp.description,
           "cond_a": cmp.a.label, "cond_b": cmp.b.label,
           "side_a": _side_info(cmp.a, da), "side_b": _side_info(cmp.b, db),
           "status": OK, "detail": None, **dict.fromkeys(TEST_FIELDS)}
    if cmp.family == PRIMARY:
        row.update(holm_p=None, holm_below_alpha=None)
    row.update(source=MEASURED, exploratory=True)
    for status in (ERROR, NOT_RUN):
        found: dict[str, list[str]] = {}     # detail -> the sides it is about
        for name, d in (("A", da), ("B", db)):
            if d.status == status:
                found.setdefault(d.detail, []).append(name)
        if found:
            return {**row, "status": status,
                    "detail": "; ".join(f"{t} [{', '.join(n)}]" for t, n in found.items())}
    try:
        problem = _identity_differs(cmp, da, db) or _task_files_differ(reader, cmp, da, db)
    except AnalysisError as e:       # a task manifest that cannot be read
        problem = str(e)
    if problem:
        return {**row, "status": ERROR, "detail": problem}
    # one frame of both sides' trials (built from records: the two runs' frames may type a
    # column differently); the conditions name run_id and job, so each side selects its own
    cols = list(PAIR_COLS)
    both = pd.DataFrame([*da.df[cols].to_dict("records"), *db.df[cols].to_dict("records")],
                        columns=cols)
    test = Comparison(cmp.id, _cond(cmp.a), _cond(cmp.b), 0, cmp.description)
    try:
        r = run_comparison(both, test, set(da.oom | db.oom))
    except AnalysisError as e:
        return {**row, "status": ERROR, "detail": str(e)}
    if not r["n_pairs"]:
        return {**row, "status": ERROR,
                "detail": f"no pairs: no (scenario, length, depth, rep) has a valid trial on "
                          f"both sides at the same server ctx (dropped at another ctx: "
                          f"{r['dropped_ctx_mismatch']})"}
    return {**row, **{k: r[k] for k in TEST_FIELDS}}


# ---------------------------------------------------------------- f16 and rotation
def _outputs(path: Path) -> dict[str, str | None]:
    """trial -> output of the valid last record of each trial of an answers file."""
    if not path.is_file():
        return {}
    last = {r["trial"]: r for r in _read_jsonl(path) if "trial" in r}
    return {t: r.get("output") for t, r in last.items() if r.get("valid")}


def f16_rotation_check(results_dir: Path) -> dict:
    """The C1 f16-f16 outputs of run_rot/dry_run (rotation off) against run1/dry_run (on),
    matched by trial key: n_same of n_compared identical. "not run" without both folders, while
    a folder has no job_meta.json (only its lock file: not started) or without a trial in
    both; "error" when a folder ran with the other rotation or cannot be read, or when the two
    ran with a different llama-server or GPU model (F16_CHECK_KEYS of job_meta.json)."""
    folders = {ROTATION_RUN_ID: Path(results_dir) / ROTATION_RUN_ID / DRY_RUN_FOLDER,
               REGISTERED_RUN_ID: Path(results_dir) / REGISTERED_RUN_ID / DRY_RUN_FOLDER}
    needed = {ROTATION_RUN_ID: ROTATION_OFF, REGISTERED_RUN_ID: ROTATION_ON}
    out = {"combo": F16_CHECK_COMBO, "kv": F16_CHECK_KV,
           "folders": {k: str(v) for k, v in folders.items()}, "status": OK, "detail": None,
           "rotation": None, **dict.fromkeys(F16_CHECK_KEYS), "n_compared": 0, "n_same": 0,
           "differing_trials": [], "n_only_rotation_off": 0, "n_only_rotation_on": 0,
           "source": MEASURED, "exploratory": True}
    missing = [str(d) for d in folders.values() if not d.is_dir()]
    if missing:
        return {**out, "status": NOT_RUN, "detail": f"{', '.join(missing)} not found"}
    unstarted = [str(d) for d in folders.values() if not (d / JOB_META).is_file()]
    if unstarted:
        return {**out, "status": NOT_RUN,
                "detail": f"{', '.join(unstarted)} has not started (no {JOB_META})"}
    answers = f"answers_{F16_CHECK_COMBO}_{F16_CHECK_KV}.jsonl"
    try:
        metas = {k: _job_meta(d) for k, d in folders.items()}
        outputs = {k: _outputs(d / answers) for k, d in folders.items()}
    except AnalysisError as e:
        return {**out, "status": ERROR, "detail": str(e)}
    rotation = {k: rotation_of(m) for k, m in metas.items()}
    out.update(rotation=rotation, **{key: {k: m.get(key) for k, m in metas.items()}
                                      for key in F16_CHECK_KEYS})
    wrong = [f"{k}/{DRY_RUN_FOLDER} ran with rotation {rotation[k]}, needs {needed[k]}"
             for k in folders if rotation[k] != needed[k]]
    if wrong:
        return {**out, "status": ERROR, "detail": "rotation mismatch: " + "; ".join(wrong)}
    off_meta, on_meta = metas[ROTATION_RUN_ID], metas[REGISTERED_RUN_ID]
    differ = [k for k in F16_CHECK_KEYS if off_meta.get(k) != on_meta.get(k)]
    if differ:
        return {**out, "status": ERROR, "detail": (
            f"the two dry runs ran with a different {', '.join(differ)} ("
            + "; ".join(f"{k}: {ROTATION_RUN_ID} {_short(off_meta.get(k))} vs "
                        f"{REGISTERED_RUN_ID} {_short(on_meta.get(k))}" for k in differ)
            + "): their outputs are not comparable")}
    off, on = outputs[ROTATION_RUN_ID], outputs[REGISTERED_RUN_ID]
    common = sorted(set(off) & set(on))
    differing = [t for t in common if off[t] != on[t]]
    out.update(n_compared=len(common), n_same=len(common) - len(differing),
               differing_trials=differing, n_only_rotation_off=len(set(off) - set(on)),
               n_only_rotation_on=len(set(on) - set(off)))
    if not common:
        return {**out, "status": NOT_RUN, "detail": f"no valid {F16_CHECK_COMBO} "
                                                   f"{F16_CHECK_KV} trial in both folders"}
    return out


# ---------------------------------------------------------------- the command
def _repo() -> dict:
    from memcliff.cli import _repo_state     # this repository's commit, as job_meta records it
    return _repo_state()


def _length_table(reader: _Reader, comparisons: Sequence[PosthocComparison]) -> pd.DataFrame:
    """Success rate per length of each side read without problem (analysis.success_table),
    with n_matched_distractor: the trials of that length that answered a distractor value
    (S4 and S7; 0 for the other scenarios)."""
    keys = ["combo", "kv", "scenario", "length"]
    frames = []
    for side in dict.fromkeys(s for cmp in comparisons for s in (cmp.a, cmp.b)):
        data = reader.side(side)
        if data.status == OK and len(data.df):
            t = success_table(data.df)
            matched = (data.df.assign(n_matched_distractor=_matched_distractor(data.df))
                       .groupby(keys, sort=True)["n_matched_distractor"].sum()
                       .astype(int).reset_index())
            t = t.merge(matched, on=keys, how="left", validate="one_to_one")
            frames.append(t.assign(run_id=side.run_id, job=side.job)[list(LENGTH_COLS)])
    if not frames:
        return pd.DataFrame(columns=list(LENGTH_COLS))
    table = pd.concat(frames, ignore_index=True)
    table = table.drop_duplicates(["run_id", "job", "combo", "kv", "scenario", "length"])
    return table.sort_values(["run_id", "job", "combo", "kv", "scenario", "length"],
                             kind="stable").reset_index(drop=True)


def _csv_rows(rows: Sequence[dict]) -> pd.DataFrame:
    flat = []
    for r in rows:
        d = {k: r.get(k) for k in COMPARISON_COLS}
        for x in ("a", "b"):
            side = r[f"side_{x}"]
            d.update({f"rotation_{x}": side["rotation"], f"n_trials_{x}": side["n_trials"],
                      f"n_valid_{x}": side["n_valid"]})
        if r.get("paired_by"):
            d["paired_by"] = "+".join(r["paired_by"])
        if r.get("ctx_mismatch_lengths") is not None:
            d["ctx_mismatch_lengths"] = " ".join(map(str, r["ctx_mismatch_lengths"]))
        flat.append(d)
    # object columns: counts stay integers next to the empty cells of comparisons not run
    return pd.DataFrame(flat, columns=list(COMPARISON_COLS), dtype=object)


def _interim_reasons(primary: Sequence[dict]) -> list[str]:
    """Why the results are interim: each primary comparison not "ok" (its status), or "ok"
    with fewer pairs than the design (n_pairs/n_expected). Empty when final."""
    reasons = []
    for r in primary:
        if r["status"] != OK:
            reasons.append(f"{r['id']} {r['status']}")
        elif r["n_expected"] is not None and r["n_pairs"] < r["n_expected"]:
            reasons.append(f"{r['id']} pairs {r['n_pairs']}/{r['n_expected']}")
    return reasons


def analyze_posthoc(results_dir: Path, out_dir: Path,
                    comparisons: Sequence[PosthocComparison] = POSTHOC_COMPARISONS,
                    base_dir: Path = Path(".")) -> dict:
    """Run `comparisons` on the runs under results_dir (task folders relative to base_dir)
    and write summary.json, comparisons.csv and success_by_length.csv into out_dir. Returns
    the summary as written."""
    results_dir, out_dir, base_dir = Path(results_dir), Path(out_dir), Path(base_dir)
    reader = _Reader(results_dir, base_dir)
    rows = [_compare(reader, cmp) for cmp in comparisons]
    # Holm over every primary comparison: one not "ok" counts as p = 1 (the family never
    # shrinks) and gets no holm_p
    primary = [r for r in rows if r["family"] == PRIMARY]
    for r, p in zip(primary, holm([r["p"] if r["status"] == OK else 1.0 for r in primary])):
        if r["status"] == OK:
            r["holm_p"], r["holm_below_alpha"] = p, bool(p < ALPHA)
    interim = _interim_reasons(primary)
    lengths = _length_table(reader, comparisons)
    summary = _jsonable({
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "repo": _repo(),
        "plan": PLAN,
        "exploratory": True,
        "results_dir": str(results_dir),
        "method": {
            "difference": "rate_a - rate_b over the pairs (A - B)",
            "pairs": "by (scenario, length, depth_idx, rep); pairs at different server ctx "
                     "are dropped and counted (as analysis.run_comparison)",
            "p": "exact two-sided sign-flip test over the slot sums (slot = (depth_idx, rep), "
                 "25 slots), as the registered confirmatory tests",
            "diff_ci": "slot bootstrap 95 % percentile interval (bootstrap_reps resamples, "
                       "seed bootstrap_seed)",
            "p_pairs_mcnemar": "reference only (pairs treated as independent)",
            "holm": "over every primary comparison (holm.ids, n_tests of them); one whose "
                    "status is not ok counts as p = 1 (holm.ids_p_one) and has no holm_p, so "
                    "the family never shrinks; secondary comparisons are not corrected and "
                    "have no holm_p",
            "interim": "true while a primary comparison is not ok or has fewer pairs than the "
                       "design (n_pairs < n_expected): interim_reasons",
            "rotation": f"job_meta.json env_vars: {ROTATION_OFF_VAR} set and atoi(value) != 0 "
                        "-> off, else on (llama.cpp b12342)",
            "kv_mismatch": "a side whose condition has a kv_mismatch status line in its job "
                           "folder is an error (analysis.load_all leaves it out)",
            "task_set": f"a side reading {REPLICATION_TASKS_DIR} needs its manifest to have "
                        f"seed {REPLICATION_SEED} and doc_shift {REPLICATION_DOC_SHIFT}, any "
                        "other side a manifest without those keys",
            "identity": "sides from different job folders must have run with the same "
                        f"{', '.join(IDENTITY_KEYS)} (job_meta.json; side_a, side_b)",
            "task_files": "sides from different runs or task folders must have used the same "
                          "task file of each scenario (sha256 in job_meta.json, else the "
                          "manifest)",
            "n_matched_distractor": "valid trials of a side's condition (side_a, side_b; per "
                                    "length in success_by_length.csv) whose wrong answer is a "
                                    "distractor value (S4, S7; 0 for other scenarios); "
                                    "descriptive, not tested"},
        "parameters": {"alpha": ALPHA, "bootstrap_reps": BOOTSTRAP_REPS, "bootstrap_seed": SEED},
        "holm": {"family": PRIMARY, "alpha": ALPHA, "n_tests": len(primary),
                 "ids": [r["id"] for r in primary],
                 "ids_p_one": [r["id"] for r in primary if r["status"] != OK]},
        "interim": bool(interim),
        "interim_reasons": interim,
        "status_counts": {s: sum(r["status"] == s for r in rows) for s in (OK, NOT_RUN, ERROR)},
        "comparisons": rows,
        "f16_rotation_check": f16_rotation_check(results_dir),
        "tables": {"comparisons": "comparisons.csv", "success_by_length": "success_by_length.csv"},
    })
    out_dir.mkdir(parents=True, exist_ok=True)
    _csv_rows(summary["comparisons"]).to_csv(out_dir / "comparisons.csv", index=False)
    lengths.to_csv(out_dir / "success_by_length.csv", index=False)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def has_errors(summary: Mapping) -> bool:
    """A comparison or the f16 rotation check has status "error" ("not run" is none)."""
    return (any(r["status"] == ERROR for r in summary["comparisons"])
            or summary["f16_rotation_check"]["status"] == ERROR)


def _num(value, spec: str) -> str:
    return "-" if value is None else format(value, spec)


def report_lines(summary: Mapping, out_dir: Path) -> list[str]:
    """What analyze-posthoc prints: one line per comparison (ID, status, difference with its
    interval, p, Holm p), an "interim:" line while the results are interim, then the f16
    rotation check and the files written."""
    n_primary = summary["holm"]["n_tests"]
    lines = [f"post-hoc comparisons ({PLAN}; exploratory): diff = A - B with the slot bootstrap "
             f"95 % interval, p = exact sign-flip test over the 25 slots, Holm over the "
             f"{n_primary} primary comparisons (one not ok counts as p = 1; alpha {ALPHA})"]
    for r in summary["comparisons"]:
        holm_p = (_num(r["holm_p"], ".3g") if r["family"] == PRIMARY
                  else "- (secondary, not corrected)")
        line = (f"  {r['id']}: {r['status']}, diff {_num(r['diff'], '+.3f')} "
                f"[{_num(r['diff_ci_low'], '+.3f')}, {_num(r['diff_ci_high'], '+.3f')}], "
                f"p {_num(r['p'], '.3g')}, Holm p {holm_p}")
        if r["status"] == OK:
            line += (f"; pairs {r['n_pairs']}/{r['n_expected']}, b {r['b']} c {r['c']}, rate A "
                     f"{_num(r['rate_a'], '.3f')} B {_num(r['rate_b'], '.3f')}")
        else:
            line += (f"; {r['detail']} (trials A {r['side_a']['n_trials']}, B "
                     f"{r['side_b']['n_trials']})")
        lines.append(line)
    if summary["interim"]:
        reasons = summary["interim_reasons"]
        lines.append(f"interim: {len(reasons)} of {n_primary} primary comparisons not ok or "
                     f"short of pairs ({'; '.join(reasons)}); every Holm p may change once they "
                     "are complete")
    f16 = summary["f16_rotation_check"]
    head = (f"f16 rotation check ({f16['combo']} {f16['kv']}, {ROTATION_RUN_ID}/{DRY_RUN_FOLDER} "
            f"rotation off vs {REGISTERED_RUN_ID}/{DRY_RUN_FOLDER})")
    if f16["status"] == OK:
        lines.append(f"{head}: {f16['n_same']} of {f16['n_compared']} outputs identical")
    else:
        lines.append(f"{head}: {f16['status']}: {f16['detail']}")
    lines.append(f"wrote {Path(out_dir) / 'summary.json'}, comparisons.csv, "
                 "success_by_length.csv")
    return lines
