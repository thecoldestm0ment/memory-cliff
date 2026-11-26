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
- analysis.run_comparison pairs the two sides by (scenario, length, depth_idx, rep) over the
  lengths both sides name (Side.lengths: config.LENGTHS, but QWEN_LENGTHS for batch 4's C6,
  whose phases run those only; n_expected counts them), drops pairs whose trials ran at
  different server ctx, and gives b (only A correct), c (only B
  correct), the rates of A and B over the pairs, p of the exact sign-flip test over the 25
  slot sums (sign_flip_p) and the slot bootstrap 95 % interval of the difference
  (slot_bootstrap_ci: BOOTSTRAP_REPS resamples, seed config.SEED);
- Holm (alpha 0.05) over every primary comparison (the 9 of the plan), one whose status is
  not "ok" counted as p = 1, so the family never shrinks; the secondary ones are described
  without correction (no holm_p). The summary is "interim" while a primary comparison is
  not "ok" or has fewer pairs than the design (n_pairs < n_expected).
- n_matched_distractor (described, not tested): the valid trials that answered a distractor
  value (scoring.matched_distractor, S4, S7 and S7h; 0 elsewhere), per side in summary.json and
  per length in success_by_length.csv.

Status of a comparison: "not run" while a side has no result folder or no trial of its
condition (the trial counts are reported); "error" when a side cannot be read, ran with
attention rotation other than the comparison needs (job_meta.json env_vars: rotation off
when LLAMA_ATTN_ROT_DISABLE is set and atoi(value) != 0, as llama.cpp b12342 reads it; unset
or 0: on), has its condition excluded by a kv_mismatch status line, reads a task folder
holding another task set than the folder names (a folder of config.REPLICATION_SETS needs
its manifest "seed" and "doc_shift": tasks_rep2 REPLICATION_SEED and REPLICATION_DOC_SHIFT,
tasks_rep3 and tasks_rep4 their own; any other folder: neither key), when sides from different job
folders ran with a different llama-server, build or model (job_meta.json
llama_server_version, build_options, model), when sides from different runs or task folders
used different task files (the sha256 of each scenario's file, from each side's
job_meta.json, else its manifest), or when no trial pairs; else "ok". Comparisons name job
folders only: their phase numbers are not looked up in config.PHASES (but batch 4 takes each
side's lengths from its phase there).

f16_rotation_check: llama.cpp b12342 rotates quantized KV only, so f16-f16 should answer the
same with rotation off. It matches the C1 f16-f16 answers of run_rot/dry_run (rotation off)
and run1/dry_run by trial key and counts identical outputs; the two dry runs must have used
the same llama-server (llama_server_version) and GPU model (gpu_names).

Batch 3 (docs/posthoc_plan.md, "3차 사후 탐색 (2026-11-21)"): POSTHOC_BATCH3_COMPARISONS, a
Holm family of its own (its 5 primary comparisons, under the rules above: one not "ok" counts
as p = 1, "interim" while one is not "ok" or short of pairs). Its pooled comparison
(PooledComparison, gemma_q4_vs_f16_S1_rep_pooled) has one (A, B) pair of sides per
replication task set, both sides of a pair conditions of one job folder (run_rep2/phase12,
run_rep3/phase19, run_rep4/phase20); each pair is read and paired as a comparison of its own
(its "parts", each with run_comparison's own 25-slot test, descriptive). Checked per part: each
side's rotation, kv_mismatch and task set (as above); its task files are those load_all
checked against the manifest of the home task folder (one run and task folder per part, so no
sha256 is compared between its sides, nor llama-server, build or model: one job folder).
Checked across parts: every part's llama-server, build and model (IDENTITY_KEYS of
job_meta.json) must equal the first part's. The pooled test runs over the slots (task set,
depth_idx, rep), 75: a slot's value is the sum of the paired differences of that set's slot
(analysis._slot_sums of each part, in task-set order), p is sign_flip_p and the interval
slot_bootstrap_ci over those 75 slot sums. A pooled comparison is "error" when a part is, else
"not run" when a part is, else "error" when the parts ran with a different llama-server, build
or model. Batch 3 is written apart, so the batch 1-2 outputs stay as they were (summary.json
keys, comparisons.csv, success_by_length.csv): summary.json "batch3", comparisons_batch3.csv
and success_by_length_batch3.csv.

Batch 4 (docs/posthoc_plan.md, "4차 사후 탐색 (2026-11-23)"): POSTHOC_BATCH4_COMPARISONS, a
Holm family of its own (its 6 primary comparisons, under the rules above), each a comparison as
in batches 1-2: S7h of Gemma 3 12B (C3, run_post4/phase21) and Llama 3.2 3B (C5,
run_post4/phase22) over every length, and the positive control Qwen2.5-7B (C6), S2 and S7
pooled over QWEN_LENGTHS (200 pairs, as S7h): run_post4/phase23 (rotation on) and
run_rot4/phase24 (rotation off). n_matched_distractor counts S7h's distractor hashes. The
answer checks (memcliff/verify.py) are not applied to batch 4 (its 읽기 규칙 4). Written apart,
the outputs of batches 1-3 unchanged: summary.json "batch4" (after every key of batches 1-3),
comparisons_batch4.csv (with the lengths each comparison pairs over) and
success_by_length_batch4.csv. Its runs get no memory curve (the plan has none).

Batch 5 (docs/posthoc_plan.md, "5차 사후 탐색 (2026-11-23)"): POSTHOC_BATCH5_COMPARISONS, a
Holm family of its own (its 3 primary comparisons, under the rules above), each a comparison as
in batches 1-2 over every length, all of run_post5 (rotation on): S6 (the real OpenSSH log) of
Gemma 3 12B (C3, phase25) and S8 (the SHA256 of a real process record in a real Sysmon log) of
Gemma 3 12B (phase26) and Llama 3.1 8B (C1, phase27). n_matched_distractor counts S8's
distractors (the document's other SHA256 values). Written apart, the outputs of batches 1-4
unchanged: summary.json "batch5" (after every key of batches 1-4), comparisons_batch5.csv
(with the lengths), success_by_length_batch5.csv, and two descriptive tables (its 읽기 규칙 1
and 3, no test): errors_by_length_batch5.csv, the valid trials of each S8 side per length by
sysmon.s8_error_kind (from the prompt, answer and distractors of its task in the task folder's
<model>/S8.jsonl and the trial's output; an S8 side not read, or whose task file or tasks are
missing, gives no rows and is listed in "errors_problems"), and reference_by_length_batch5.csv,
the success per length of BATCH5_REFERENCE_SIDES (the synthetic hash tasks S3 and S7h and
Llama 8B's S6 of run1, set beside batch 5; a side not read is left out, its status in
"reference"). The answer checks are not applied to batch 5 (its 읽기 규칙 4); no memory curve.

Batch 6 (docs/posthoc_plan.md, "6차 사후 탐색 (2026-11-26)"): POSTHOC_BATCH6_COMPARISONS, a
Holm family of its own (its 4 primary comparisons, under the rules above), each a comparison as
in batches 1-2 over every length: A is K 8-bit, V 4-bit (K8V4, q8_0-q4_0) of Gemma 3 12B (C3)
in run_post6 (rotation on; phase28 S8, phase29 S6), B is batch 5's f16-f16 or q4_0-q4_0 of the
same model and scenario (run_post5 phase26 S8, phase25 S6; not run again). A and B come from
different runs, so the checks above apply across them: the same task file of the scenario
(run_post6 reuses batch 5's files) and the same llama-server, build and model. Written apart,
the outputs of batches 1-5 unchanged: summary.json "batch6" (after every key of batches 1-5),
comparisons_batch6.csv (with the lengths), success_by_length_batch6.csv (every side, batch 5's
included) and errors_by_length_batch6.csv, the S8 answers by kind (as
errors_by_length_batch5.csv) of batch 6's own S8 side, its A side run_post6/phase28 (its 읽기
규칙 4: set beside batch 5's f16-f16 and q4_0-q4_0, which errors_by_length_batch5.csv holds; a
side not read, or whose task file or tasks are missing, gives no rows and is listed in
"errors_problems"). The answer checks are not applied to batch 6 (its 읽기 규칙 5); no memory
curve.

memory_curves: the memory curves of the post-hoc runs (results/<run-id>/memory/<combo>.jsonl,
e.g. run_post3 C4 and C5), their points chosen by analysis.load_memory_points' rule
(kv_mismatch conditions left out), fitted by the registered analysis's functions (fit_line,
fit_length_detail, fit_doc_length: the rows of analysis._memory_sections) for
config.GPU_SIZES_GIB at config.RESERVE_GIB, with the extrapolated flag; descriptive.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import pandas as pd

from memcliff.analysis import (
    ALPHA, BOOTSTRAP_REPS, COMPUTED, JOB_META, MANIFEST, MEASURED, MEMORY_DIR, SLOT_COLS,
    TRIAL_COLS, AnalysisError, Comparison, Loaded, _experiment_jobs, _jsonable, _mismatched, _ok,
    _paired_result, _pairs, _read_jsonl, _read_memory, _select_memory, _shared_any, _slot_sums,
    _status_lines, fit_doc_length, fit_length_detail, fit_line, holm, load_all, run_comparison,
    sign_flip_p, slot_bootstrap_ci, success_table,
)
from memcliff.config import (
    COMBOS, DEFAULT_TASKS_DIR, DEPTHS, GPU_SIZES_GIB, LENGTHS, N_PREDICT, PHASES, QWEN_LENGTHS,
    REGISTERED_RUN_ID, REPLICATION_DOC_SHIFT, REPLICATION_SEED, REPLICATION_SETS,
    REPLICATION_TASKS_DIR, REPS, RESERVE_GIB, ROTATION_OFF_VAR, S8_N_PREDICT, SEED,
)
from memcliff.sysmon import S8_ERROR_KINDS, s8_error_kind
from memcliff.tasks import Task, read_tasks

PLAN = "docs/posthoc_plan.md"
BATCH3_PLAN = f"{PLAN}, 3차 사후 탐색 (2026-11-21)"
BATCH4_PLAN = f"{PLAN}, 4차 사후 탐색 (2026-11-23)"
BATCH5_PLAN = f"{PLAN}, 5차 사후 탐색 (2026-11-23)"
BATCH6_PLAN = f"{PLAN}, 6차 사후 탐색 (2026-11-26)"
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
# scenarios with distractor values (scoring.matched_distractor); counted as 0 elsewhere. S8
# (batch 5) has sides in batch 5 only, so no count of batches 1-4 changes with it
DISTRACTOR_SCENARIOS = ("S4", "S7", "S7h", "S8")
# the distractor scenarios as batch 4's method text names them (before S8)
BATCH4_DISTRACTOR_SCENARIOS = ("S4", "S7", "S7h")
# columns of the two sides' trials that run_comparison reads
PAIR_COLS = ("run_id", "job", *TRIAL_COLS, "correct", "ctx", "reduced_ctx")
# comparisons_batch3.csv: the batch 1-2 columns, then the task sets a comparison reads
BATCH3_COMPARISON_COLS = (*COMPARISON_COLS, "task_sets")
# task folder -> (seed, doc_shift) its manifest must record (config.REPLICATION_SETS, phase ->
# (folder, seed, doc_shift)); any other folder holds the default task set (neither key)
REPLICATION_TASK_SETS: dict[str, tuple[int, int]] = {
    folder: (seed, shift) for folder, seed, shift in REPLICATION_SETS.values()}
TABLES = {"comparisons": "comparisons.csv", "success_by_length": "success_by_length.csv"}
BATCH3_TABLES = {"comparisons": "comparisons_batch3.csv",
                 "success_by_length": "success_by_length_batch3.csv"}
# comparisons_batch4.csv: the batch 1-2 columns, then the lengths a comparison pairs over
BATCH4_COMPARISON_COLS = (*COMPARISON_COLS, "lengths")
BATCH4_TABLES = {"comparisons": "comparisons_batch4.csv",
                 "success_by_length": "success_by_length_batch4.csv"}
# batch 5: comparisons_batch5.csv has the columns of comparisons_batch4.csv; its two
# descriptive tables: S8 answers by kind per length, the reference sides' success per length
# (LENGTH_COLS)
BATCH5_TABLES = {"comparisons": "comparisons_batch5.csv",
                 "success_by_length": "success_by_length_batch5.csv",
                 "errors_by_length": "errors_by_length_batch5.csv",
                 "reference_by_length": "reference_by_length_batch5.csv"}
ERROR_COLS = ("run_id", "job", "combo", "kv", "scenario", "length", "n_valid", *S8_ERROR_KINDS)
S8_SCENARIO = "S8"
# batch 6: comparisons_batch6.csv has the columns of comparisons_batch4.csv,
# success_by_length_batch6.csv LENGTH_COLS, errors_by_length_batch6.csv ERROR_COLS (batch 6's
# own S8 side)
BATCH6_TABLES = {"comparisons": "comparisons_batch6.csv",
                 "success_by_length": "success_by_length_batch6.csv",
                 "errors_by_length": "errors_by_length_batch6.csv"}


@dataclass(frozen=True)
class Side:
    """One side of a comparison: the trials of one condition in one job folder of a run."""
    run_id: str
    job: str                      # job folder, e.g. "phase9"
    combo: str
    kv: str                       # e.g. "q4_0-q4_0"
    scenarios: tuple[str, ...]
    tasks_dir: str                # "tasks" or a replication task set of
                                  # config.REPLICATION_SETS ("tasks_rep2", ...), relative to
                                  # the working folder
    rotation: str                 # "on" or "off": attention rotation the side must have run with
    lengths: tuple[int, ...] = LENGTHS   # the document lengths of its phase (config.Phase
                                         # .lengths: batch 4's C6 QWEN_LENGTHS), paired over

    def __post_init__(self):
        if self.rotation not in (ROTATION_ON, ROTATION_OFF):
            raise ValueError(f"rotation must be {ROTATION_ON!r} or {ROTATION_OFF!r}")
        if not self.scenarios:
            raise ValueError("a side needs at least one scenario")
        if (not self.lengths or any(n not in LENGTHS for n in self.lengths)
                or list(self.lengths) != sorted(set(self.lengths))):
            raise ValueError("a side's lengths are lengths of config.LENGTHS, ascending, each "
                             "once")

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
        if self.a.lengths != self.b.lengths:
            raise ValueError(f"{self.id}: both sides need the same lengths (pairs by "
                             "scenario, length, depth_idx, rep)")


@dataclass(frozen=True)
class PooledComparison:
    """One comparison over several task sets: `parts` holds one (A, B) pair of sides per task
    set (the task folder of both its sides), each read, checked and paired as the (a, b) of a
    PosthocComparison of its own (`comparisons`); the test's slots are (task set, depth_idx,
    rep). Every part compares the same combo, KV conditions, scenarios, rotation and lengths:
    only where it ran and its task folder differ."""
    id: str
    family: str                   # "primary" (Holm) or "secondary" (described only)
    parts: tuple[tuple[Side, Side], ...]
    description: str

    def __post_init__(self):
        if self.family not in (PRIMARY, SECONDARY):
            raise ValueError(f"family must be {PRIMARY!r} or {SECONDARY!r}")
        if len(self.parts) < 2:
            raise ValueError(f"{self.id}: a pooled comparison needs two or more task sets")
        what = lambda s: (s.combo, s.kv, s.scenarios, s.rotation, s.lengths)
        first = tuple(map(what, self.parts[0]))
        for a, b in self.parts:
            if a.scenarios != b.scenarios or a.lengths != b.lengths:
                raise ValueError(f"{self.id}: both sides need the same scenarios and lengths "
                                 "(pairs by scenario, length, depth_idx, rep)")
            if a.tasks_dir != b.tasks_dir:
                raise ValueError(f"{self.id}: both sides of a part read one task set")
            if (what(a), what(b)) != first:
                raise ValueError(f"{self.id}: every part compares the same combo, KV "
                                 "conditions, scenarios, rotation and lengths")
        if len(set(self.task_sets)) != len(self.task_sets):
            raise ValueError(f"{self.id}: one part per task set")

    @property
    def task_sets(self) -> tuple[str, ...]:
        return tuple(a.tasks_dir for a, _ in self.parts)

    @property
    def comparisons(self) -> tuple[PosthocComparison, ...]:
        """Each part as a comparison of its own, "<id>[<task set>]"."""
        return tuple(PosthocComparison(f"{self.id}[{a.tasks_dir}]", self.family, a, b,
                                       self.description) for a, b in self.parts)


S1 = ("S1",)
S1_S3 = ("S1", "S2", "S3")
S7 = ("S7",)


def _side(run_id: str, phase: int, combo: str, kv: str, scenarios: tuple[str, ...],
          tasks_dir: str = DEFAULT_TASKS_DIR, rotation: str = ROTATION_ON,
          lengths: tuple[int, ...] = LENGTHS) -> Side:
    return Side(run_id, f"phase{phase}", combo, kv, scenarios, tasks_dir, rotation, lengths)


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

POST3_RUN_ID = "run_post3"          # batch 3: the new models C4 and C5 (phases 17, 18)
# batch 3: the replication runs, (run-id, phase) per task set; its folder, seed and doc_shift
# from config.REPLICATION_SETS
REPLICATION_RUNS: tuple[tuple[str, int], ...] = (("run_rep2", 12), ("run_rep3", 19),
                                                 ("run_rep4", 20))


def _gemma_rep(run_id: str, phase: int, kv: str) -> Side:
    return _side(run_id, phase, "C3", kv, S1, REPLICATION_SETS[phase][0])


def _rep_set(phase: int) -> str:
    folder, seed, shift = REPLICATION_SETS[phase]
    return f"{folder}: seed {seed}, doc_shift {shift}"


def _model_pair(phase: int, combo: str, scenarios: tuple[str, ...]) -> tuple[Side, Side]:
    return (_side(POST3_RUN_ID, phase, combo, "q4_0-q4_0", scenarios),
            _side(POST3_RUN_ID, phase, combo, "f16-f16", scenarios))


# docs/posthoc_plan.md, "3차 사후 탐색 (2026-11-21)", "비교 목록": the 7 comparisons, in its
# order; a Holm family of their own (the 5 primary ones)
POSTHOC_BATCH3_COMPARISONS: tuple[PosthocComparison | PooledComparison, ...] = (
    PooledComparison("gemma_q4_vs_f16_S1_rep_pooled", PRIMARY,
                     tuple((_gemma_rep(run_id, phase, "q4_0-q4_0"),
                            _gemma_rep(run_id, phase, "f16-f16"))
                           for run_id, phase in REPLICATION_RUNS),
                     "Gemma (C3) S1 on the three replication task sets pooled ("
                     + "; ".join(_rep_set(phase) for _, phase in REPLICATION_RUNS)
                     + "; slots: task set x depth x rep): q4_0-q4_0 vs f16-f16"),
    PosthocComparison("gemma4b_q4_vs_f16_S1", PRIMARY, *_model_pair(17, "C4", S1),
                      "Gemma 3 4B (C4) S1: q4_0-q4_0 vs f16-f16"),
    PosthocComparison("gemma4b_q4_vs_f16_S7", PRIMARY, *_model_pair(17, "C4", S7),
                      "Gemma 3 4B (C4) S7 (multi-key): q4_0-q4_0 vs f16-f16"),
    PosthocComparison("llama3b_q4_vs_f16_S1", PRIMARY, *_model_pair(18, "C5", S1),
                      "Llama 3.2 3B (C5) S1: q4_0-q4_0 vs f16-f16"),
    PosthocComparison("llama3b_q4_vs_f16_S7", PRIMARY, *_model_pair(18, "C5", S7),
                      "Llama 3.2 3B (C5) S7 (multi-key): q4_0-q4_0 vs f16-f16"),
    *(PosthocComparison(f"gemma_q4_vs_f16_S1_rep{run_id[len('run_rep'):]}", SECONDARY,
                        _gemma_rep(run_id, phase, "q4_0-q4_0"),
                        _gemma_rep(run_id, phase, "f16-f16"),
                        f"Gemma (C3) S1 replication on new tasks ({_rep_set(phase)}): "
                        "q4_0-q4_0 vs f16-f16")
      for run_id, phase in REPLICATION_RUNS[1:]),
)

# batch 4: run_post4 rotation on (phases 21-23), run_rot4 rotation off (phase 24)
POST4_RUN_ID, ROT4_RUN_ID = "run_post4", "run_rot4"
S7H = ("S7h",)
S2_S7 = ("S2", "S7")
# a batch-4 side pairs over the document lengths of its phase (config.Phase.lengths: 21-22
# every length, 23-24 QWEN_LENGTHS)
_PHASE_LENGTHS = {ph.number: ph.lengths for ph in PHASES}


def _s7h_pair(phase: int, combo: str) -> tuple[Side, Side]:
    """q4_0-q4_0 and f16-f16 of an S7h phase of run_post4 (over its lengths: every length)."""
    lengths = _PHASE_LENGTHS[phase]
    return (_side(POST4_RUN_ID, phase, combo, "q4_0-q4_0", S7H, lengths=lengths),
            _side(POST4_RUN_ID, phase, combo, "f16-f16", S7H, lengths=lengths))


def _qwen(kv: str, rotation: str = ROTATION_ON) -> Side:
    """Qwen2.5-7B (C6), S2 and S7 pooled over the lengths of its phase (config.PHASES:
    QWEN_LENGTHS): run_post4/phase23 with rotation on, run_rot4/phase24 with rotation off."""
    run_id, phase = (POST4_RUN_ID, 23) if rotation == ROTATION_ON else (ROT4_RUN_ID, 24)
    return _side(run_id, phase, "C6", kv, S2_S7, rotation=rotation,
                 lengths=_PHASE_LENGTHS[phase])


_QWEN_F16, _QWEN_Q4 = _qwen("f16-f16"), _qwen("q4_0-q4_0")
_QWEN_KONLY, _QWEN_VONLY = _qwen("q4_0-f16"), _qwen("f16-q4_0")
_QWEN_Q4_ROT_OFF = _qwen("q4_0-q4_0", ROTATION_OFF)
_QWEN = (f"Qwen2.5-7B (C6, positive control) S2+S7 at {_QWEN_F16.lengths[0]}-"
         f"{_QWEN_F16.lengths[-1]} tokens")

# docs/posthoc_plan.md, "4차 사후 탐색 (2026-11-23)", "비교 목록": the 8 comparisons, in its
# order; a Holm family of their own (the 6 primary ones)
POSTHOC_BATCH4_COMPARISONS: tuple[PosthocComparison, ...] = (
    PosthocComparison("gemma_q4_vs_f16_S7h", PRIMARY, *_s7h_pair(21, "C3"),
                      "Gemma 3 12B (C3) S7h (multi-key, 32-hex values): q4_0-q4_0 vs f16-f16"),
    PosthocComparison("llama3b_q4_vs_f16_S7h", PRIMARY, *_s7h_pair(22, "C5"),
                      "Llama 3.2 3B (C5) S7h (multi-key, 32-hex values): q4_0-q4_0 vs f16-f16"),
    PosthocComparison("qwen_q4_vs_f16", PRIMARY, _QWEN_Q4, _QWEN_F16,
                      f"{_QWEN}: q4_0-q4_0 vs f16-f16"),
    PosthocComparison("qwen_q4_rotoff_vs_f16", PRIMARY, _QWEN_Q4_ROT_OFF, _QWEN_F16,
                      f"{_QWEN}: q4_0-q4_0 with rotation off ({ROT4_RUN_ID}) vs f16-f16 "
                      f"({POST4_RUN_ID}; f16 KV is not rotated)"),
    PosthocComparison("qwen_konly_vs_f16", PRIMARY, _QWEN_KONLY, _QWEN_F16,
                      f"{_QWEN}: K only 4-bit q4_0-f16 vs f16-f16"),
    PosthocComparison("qwen_vonly_vs_f16", PRIMARY, _QWEN_VONLY, _QWEN_F16,
                      f"{_QWEN}: V only 4-bit f16-q4_0 vs f16-f16"),
    PosthocComparison("qwen_rotoff_vs_roton", SECONDARY, _QWEN_Q4_ROT_OFF, _QWEN_Q4,
                      f"{_QWEN}: q4_0-q4_0 with rotation off ({ROT4_RUN_ID}) vs on "
                      f"({POST4_RUN_ID})"),
    PosthocComparison("qwen_konly_vs_vonly", SECONDARY, _QWEN_KONLY, _QWEN_VONLY,
                      f"{_QWEN}: K only q4_0-f16 vs V only f16-q4_0"),
)

# batch 5: run_post5, rotation on (phases 25-27, every length)
POST5_RUN_ID = "run_post5"
S6 = ("S6",)
S8 = (S8_SCENARIO,)


def _post5_pair(phase: int, combo: str, scenarios: tuple[str, ...]) -> tuple[Side, Side]:
    """q4_0-q4_0 and f16-f16 of a phase of run_post5 (over its lengths: every length)."""
    lengths = _PHASE_LENGTHS[phase]
    return (_side(POST5_RUN_ID, phase, combo, "q4_0-q4_0", scenarios, lengths=lengths),
            _side(POST5_RUN_ID, phase, combo, "f16-f16", scenarios, lengths=lengths))


_S8 = "S8 (real Sysmon log, the SHA256 of a real process record)"

# docs/posthoc_plan.md, "5차 사후 탐색 (2026-11-23)", "비교 목록": the 3 comparisons, in its
# order; a Holm family of their own (all primary)
POSTHOC_BATCH5_COMPARISONS: tuple[PosthocComparison, ...] = (
    PosthocComparison("gemma_q4_vs_f16_S6", PRIMARY, *_post5_pair(25, "C3", S6),
                      "Gemma 3 12B (C3) S6 (real OpenSSH log): q4_0-q4_0 vs f16-f16"),
    PosthocComparison("gemma_q4_vs_f16_S8", PRIMARY, *_post5_pair(26, "C3", S8),
                      f"Gemma 3 12B (C3) {_S8}: q4_0-q4_0 vs f16-f16"),
    PosthocComparison("llama8b_q4_vs_f16_S8", PRIMARY, *_post5_pair(27, "C1", S8),
                      f"Llama 3.1 8B (C1) {_S8}: q4_0-q4_0 vs f16-f16"),
)

# 5차 읽기 규칙 1 and 3: set beside batch 5 by length, described only (no test; documents and
# values differ): the synthetic hash tasks of the same models, S3 (one 32-hex value in an
# essay: Llama 8B run1 phase 1, Gemma 12B run1 phase 4) and Gemma's S7h (run_post4 phase 21),
# both f16-f16; and Llama 8B's S6 (run1 phase 5), both KV conditions
BATCH5_REFERENCE_SIDES: tuple[Side, ...] = (
    _side(REGISTERED_RUN_ID, 1, "C1", "f16-f16", ("S3",)),
    _side(REGISTERED_RUN_ID, 4, "C3", "f16-f16", ("S3",)),
    _side(POST4_RUN_ID, 21, "C3", "f16-f16", S7H),
    _side(REGISTERED_RUN_ID, 5, "C1", "f16-f16", S6),
    _side(REGISTERED_RUN_ID, 5, "C1", "q4_0-q4_0", S6),
)

# batch 6: run_post6 K8V4, rotation on (phases 28, 29, every length), against batch 5's
# f16-f16 and q4_0-q4_0 of Gemma 12B (run_post5 phases 26 and 25), which it does not run again
POST6_RUN_ID = "run_post6"
K8V4 = "q8_0-q4_0"


def _k8v4(phase: int, scenarios: tuple[str, ...]) -> Side:
    """Gemma 3 12B (C3) q8_0-q4_0 of a phase of run_post6 (over its lengths: every length)."""
    return _side(POST6_RUN_ID, phase, "C3", K8V4, scenarios, lengths=_PHASE_LENGTHS[phase])


_GEMMA_K8V4_S8, _GEMMA_K8V4_S6 = _k8v4(28, S8), _k8v4(29, S6)
(_GEMMA_Q4_S8, _GEMMA_F16_S8), (_GEMMA_Q4_S6, _GEMMA_F16_S6) = (_post5_pair(26, "C3", S8),
                                                                _post5_pair(25, "C3", S6))
_K8V4_VS = f"K8V4 q8_0-q4_0 ({POST6_RUN_ID}) vs"

# docs/posthoc_plan.md, "6차 사후 탐색 (2026-11-26)", "비교 목록": the 4 comparisons, in its
# order; a Holm family of their own (all primary)
POSTHOC_BATCH6_COMPARISONS: tuple[PosthocComparison, ...] = (
    PosthocComparison("gemma_k8v4_vs_f16_S8", PRIMARY, _GEMMA_K8V4_S8, _GEMMA_F16_S8,
                      f"Gemma 3 12B (C3) {_S8}: {_K8V4_VS} f16-f16 ({POST5_RUN_ID})"),
    PosthocComparison("gemma_k8v4_vs_q4_S8", PRIMARY, _GEMMA_K8V4_S8, _GEMMA_Q4_S8,
                      f"Gemma 3 12B (C3) {_S8}: {_K8V4_VS} q4_0-q4_0 ({POST5_RUN_ID})"),
    PosthocComparison("gemma_k8v4_vs_f16_S6", PRIMARY, _GEMMA_K8V4_S6, _GEMMA_F16_S6,
                      f"Gemma 3 12B (C3) S6 (real OpenSSH log): {_K8V4_VS} f16-f16 "
                      f"({POST5_RUN_ID})"),
    PosthocComparison("gemma_k8v4_vs_q4_S6", PRIMARY, _GEMMA_K8V4_S6, _GEMMA_Q4_S6,
                      f"Gemma 3 12B (C3) S6 (real OpenSSH log): {_K8V4_VS} q4_0-q4_0 "
                      f"({POST5_RUN_ID})"),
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
        self._task_files: dict[Path, dict[str, Task] | str] = {}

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

    def tasks(self, path: Path) -> dict[str, Task]:
        """task key -> Task of the task file at `path` (tasks.read_tasks), read once;
        AnalysisError if it is not there or cannot be read."""
        if path not in self._task_files:
            if not path.is_file():
                self._task_files[path] = f"{path} not found"
            else:
                try:
                    self._task_files[path] = {t.key: t for t in read_tasks(path)}
                except (OSError, ValueError, KeyError, TypeError) as e:
                    self._task_files[path] = f"{path} cannot be read: {e}"
        got = self._task_files[path]
        if isinstance(got, str):
            raise AnalysisError(got)
        return got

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
        """Why the side's task folder holds another task set than it names, or None: a
        folder of config.REPLICATION_SETS (REPLICATION_TASK_SETS; tasks_rep2: REPLICATION_SEED,
        REPLICATION_DOC_SHIFT) needs a manifest with exactly its "seed" and "doc_shift"
        (gen-tasks --seed --doc-shift), any other folder one without these keys (the default
        task set). No manifest: not judged (scoring the side's trials needs it, load_all
        names it). AnalysisError if it cannot be read."""
        from memcliff.cli import MANIFEST_DOC_SHIFT, MANIFEST_SEED   # its manifest keys
        path = self.base_dir / side.tasks_dir / COMBOS[side.combo].model.id / MANIFEST
        manifest = self.manifest(path)
        if manifest is None:
            return None
        built = {k: manifest[k] for k in (MANIFEST_SEED, MANIFEST_DOC_SHIFT) if k in manifest}
        replication = REPLICATION_TASK_SETS.get(side.tasks_dir)
        needed = ({MANIFEST_SEED: replication[0], MANIFEST_DOC_SHIFT: replication[1]}
                  if replication else {})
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
    """Per trial: answered a distractor value (scoring.matched_distractor; DISTRACTOR_SCENARIOS
    only)."""
    return df["scenario"].isin(DISTRACTOR_SCENARIOS) & df["matched_distractor"].astype(bool)


def _side_info(side: Side, data: _SideData) -> dict:
    """n_matched_distractor: valid trials of the side's condition that answered a distractor
    value (0 without trials, and for scenarios other than DISTRACTOR_SCENARIOS)."""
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
    return _compare_tested(reader, cmp)[0]


def _compare_tested(reader: _Reader,
                    cmp: PosthocComparison) -> tuple[dict, tuple[pd.DataFrame, Comparison] | None]:
    """(the row of `cmp`, and when its status is "ok" the trials of both sides and the
    analysis.Comparison that run_comparison tested on them; else None)."""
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
                    "detail": "; ".join(f"{t} [{', '.join(n)}]" for t, n in found.items())}, None
    try:
        problem = _identity_differs(cmp, da, db) or _task_files_differ(reader, cmp, da, db)
    except AnalysisError as e:       # a task manifest that cannot be read
        problem = str(e)
    if problem:
        return {**row, "status": ERROR, "detail": problem}, None
    # one frame of both sides' trials (built from records: the two runs' frames may type a
    # column differently); the conditions name run_id and job, so each side selects its own
    cols = list(PAIR_COLS)
    both = pd.DataFrame([*da.df[cols].to_dict("records"), *db.df[cols].to_dict("records")],
                        columns=cols)
    test = Comparison(cmp.id, _cond(cmp.a), _cond(cmp.b), 0, cmp.description)
    try:        # over the sides' lengths (the same for both): n_expected counts these only
        r = run_comparison(both, test, set(da.oom | db.oom), cmp.a.lengths)
    except AnalysisError as e:
        return {**row, "status": ERROR, "detail": str(e)}, None
    if not r["n_pairs"]:
        return {**row, "status": ERROR,
                "detail": f"no pairs: no (scenario, length, depth, rep) has a valid trial on "
                          f"both sides at the same server ctx (dropped at another ctx: "
                          f"{r['dropped_ctx_mismatch']})"}, None
    return {**row, **{k: r[k] for k in TEST_FIELDS}}, (both, test)


# fields of a part's row left out of the pooled row's "parts" (they belong to the pooled one)
_PART_OMIT = ("id", "family", "description", "holm_p", "holm_below_alpha", "source",
              "exploratory")
# accounting fields of a pooled comparison: the sum over its parts (None if a part has none)
_PART_SUMS = ("n_expected", "n_dropped", "dropped_oom", "dropped_ctx_mismatch",
              "dropped_invalid_or_missing", "n_reduced_ctx_pairs")


def _pooled_side(infos: Sequence[dict]) -> dict:
    """The sides of a pooled comparison's parts as one (each part's own is in "parts"):
    where they ran, per part; what they compare, shared by every part; the counts summed;
    the rotation they ran with, one value when the parts agree, else per part."""
    first = infos[0]
    rotations = [i["rotation"] for i in infos]
    return {"run_id": [i["run_id"] for i in infos], "job": [i["job"] for i in infos],
            "combo": first["combo"], "kv": first["kv"], "scenarios": first["scenarios"],
            "tasks_dir": [i["tasks_dir"] for i in infos],
            "rotation_needed": first["rotation_needed"],
            "rotation": rotations[0] if len(set(rotations)) == 1 else rotations,
            **{k: sum(i[k] for i in infos) for k in ("n_trials", "n_valid",
                                                     "n_matched_distractor")},
            "source": MEASURED}


def _parts_identity_differ(parts: Sequence[dict]) -> str | None:
    """Which of IDENTITY_KEYS (llama-server, build, model) of a pooled comparison's parts
    differ from its first part's, or None. Each part's side A as recorded (_side_info, from
    its job_meta.json): an "ok" part's side B ran with the same (one job folder, else
    _identity_differs checked the two)."""
    first = parts[0]
    differ = [(k, p) for p in parts[1:] for k in IDENTITY_KEYS
              if p["side_a"][k] != first["side_a"][k]]
    if not differ:
        return None
    where = lambda p: f"{p['task_set']} ({p['side_a']['run_id']}/{p['side_a']['job']})"
    return ("the task sets ran with a different "
            f"{', '.join(dict.fromkeys(k for k, _ in differ))} ("
            + "; ".join(f"{k}: {where(first)} {_short(first['side_a'][k])} vs {where(p)} "
                        f"{_short(p['side_a'][k])}" for k, p in differ)
            + "; job_meta.json; a pooled comparison needs one llama-server, build and model)")


def _compare_pooled(reader: _Reader, cmp: PooledComparison) -> dict:
    """A comparison pooled over task sets. Each part (task set) is read, checked and paired
    as a comparison of its own (_compare_tested; "parts"). The pooled status is "error" if a
    part has one, else "not run" if a part is not run, else "error" if a part ran with
    another llama-server, build or model than the first part (_parts_identity_differ; the
    parts stay recorded). The test: the pairs of every part; the slots (task set,
    depth_idx, rep), each slot's value the sum of that set's slot
    (analysis._slot_sums of the part, the sets in the order of cmp.parts); p = sign_flip_p
    and the interval slot_bootstrap_ci over those slot sums (75 for 3 sets); b, c, the rates,
    diff and p_pairs_mcnemar over all pairs (analysis._paired_result); the accounting summed
    over the parts."""
    parts, tested = [], []
    for task_set, part in zip(cmp.task_sets, cmp.comparisons):
        r, got = _compare_tested(reader, part)
        parts.append({"task_set": task_set, **{k: v for k, v in r.items() if k not in _PART_OMIT}})
        tested.append(got)
    row = {"id": cmp.id, "family": cmp.family, "description": cmp.description,
           "cond_a": "; ".join(f"{a.label} ({a.tasks_dir})" for a, _ in cmp.parts),
           "cond_b": "; ".join(f"{b.label} ({b.tasks_dir})" for _, b in cmp.parts),
           "side_a": _pooled_side([p["side_a"] for p in parts]),
           "side_b": _pooled_side([p["side_b"] for p in parts]),
           "status": OK, "detail": None, **dict.fromkeys(TEST_FIELDS)}
    if cmp.family == PRIMARY:
        row.update(holm_p=None, holm_below_alpha=None)
    row.update(source=MEASURED, exploratory=True, task_sets=list(cmp.task_sets),
               slot_key=["task_set", *SLOT_COLS], parts=parts)
    for status in (ERROR, NOT_RUN):
        found = [p for p in parts if p["status"] == status]
        if found:
            return {**row, "status": status,
                    "detail": "; ".join(f"{p['task_set']}: {p['detail']}" for p in found)}
    problem = _parts_identity_differ(parts)
    if problem:
        return {**row, "status": ERROR, "detail": problem}
    d, n, frames = [], [], []
    for (a, _), (both, test) in zip(cmp.parts, tested):   # the pairs run_comparison tested
        m = _pairs(both, test.a, test.b, a.lengths)[1]    # (over the part's lengths)
        slot_d, slot_n = _slot_sums(m, m["correct_a"].astype(int) - m["correct_b"].astype(int))
        d, n = d + slot_d, n + slot_n
        frames.append(m[["correct_a", "correct_b"]])
    res = _paired_result(pd.concat(frames, ignore_index=True))
    lo, hi = slot_bootstrap_ci(d, n)
    total = lambda k: None if any(p[k] is None for p in parts) else sum(p[k] for p in parts)
    return {**row, "paired_by": ["task_set", *parts[0]["paired_by"]],
            **{k: total(k) for k in _PART_SUMS},
            "ctx_mismatch_lengths": sorted({x for p in parts for x in p["ctx_mismatch_lengths"]}),
            "n_pairs": res.n, "n_slots": len(d), "b": res.b, "c": res.c,
            "rate_a": res.rate_a, "rate_b": res.rate_b, "diff": res.diff,
            "diff_ci_low": lo, "diff_ci_high": hi, "p": sign_flip_p(d),
            "p_pairs_mcnemar": res.p}


def _compare_batch3(reader: _Reader, cmp: PosthocComparison | PooledComparison) -> dict:
    """A batch-3 row: a pooled comparison's, or a comparison's (_compare) with its task sets."""
    if isinstance(cmp, PooledComparison):
        return _compare_pooled(reader, cmp)
    return {**_compare(reader, cmp),
            "task_sets": list(dict.fromkeys((cmp.a.tasks_dir, cmp.b.tasks_dir)))}


def _compare_batch4(reader: _Reader, cmp: PosthocComparison) -> dict:
    """A batch-4 (and batch-5, batch-6) row: a comparison's (_compare), with the lengths its
    sides pair over."""
    return {**_compare(reader, cmp), "lengths": list(cmp.a.lengths)}


def _sides(cmp: PosthocComparison | PooledComparison) -> list[Side]:
    return [s for pair in (cmp.parts if isinstance(cmp, PooledComparison) else [(cmp.a, cmp.b)])
            for s in pair]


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


# ---------------------------------------------------------------- memory curves
def _fit_rows(run_id: str, points: Sequence) -> tuple[list[dict], list[dict]]:
    """(fit rows, conditions without a fit) of one run's memory points: the fit block of
    analysis._memory_sections (fit_line, fit_length_detail, fit_doc_length, the same row
    fields), for GPU_SIZES_GIB at RESERVE_GIB only, each row led by its run_id."""
    by_cond: dict[tuple, list] = {}
    for p in points:
        by_cond.setdefault((p.combo_id, p.kv), []).append(p)
    fits, unavailable = [], []
    for (combo, kv), pts in sorted(by_cond.items()):
        try:
            slope, intercept = fit_line(pts)
            if slope <= 0:
                raise ValueError(f"memory does not grow with ctx (slope {float(slope):.6f})")
        except ValueError as e:
            unavailable.append({"run_id": run_id, "combo": combo, "kv": kv, "reason": str(e)})
            continue
        shared = _shared_any(p.shared_gpu for p in _ok(pts))
        for g in GPU_SIZES_GIB:
            ctx, extrapolated = fit_length_detail(pts, g, RESERVE_GIB)
            fits.append({"run_id": run_id, "combo": combo, "kv": kv, "gpu_gib": g,
                         "reserve_gib": RESERVE_GIB, "ctx": ctx, "doc_length": fit_doc_length(ctx),
                         "extrapolated": extrapolated, "n_points": len(_ok(pts)),
                         "slope_mib_per_token": slope, "intercept_mib": intercept,
                         "shared_gpu": shared, "source": COMPUTED, "exploratory": True})
    return fits, unavailable


def memory_curves(results_dir: Path, run_ids: Sequence[str]) -> dict:
    """Fit lengths of the memory curves of the post-hoc runs `run_ids`
    (<results_dir>/<run-id>/memory/<combo>.jsonl for the combos of config.COMBOS; a run
    without one is not listed): the points of each run under analysis.load_memory_points'
    rule (a condition with a kv_mismatch memory point or experiment status line in that run
    is left out, "kv_mismatch"), fitted as the registered analysis fits run1's (_fit_rows).
    A run whose files cannot be read is listed with status "error"."""
    runs, fits, unavailable, mismatch = [], [], [], []
    for run_id in run_ids:
        run_dir = Path(results_dir) / run_id
        if not any((run_dir / MEMORY_DIR / f"{combo}.jsonl").is_file() for combo in COMBOS):
            continue
        try:       # analysis.load_memory_points, with its report
            in_status = {u[:2] for u in _mismatched(_status_lines(run_dir,
                                                                  _experiment_jobs(run_dir)))}
            points, report = _select_memory([(run_id, _read_memory(run_dir), in_status)])
        except AnalysisError as e:
            runs.append({"run_id": run_id, "status": ERROR, "detail": str(e),
                         "conditions": [], "source": MEASURED})
            continue
        run_fits, run_unavailable = _fit_rows(run_id, points)
        fits += run_fits
        unavailable += run_unavailable
        mismatch += report["kv_mismatch"]
        runs.append({"run_id": run_id, "status": OK, "detail": None,
                     "conditions": [f"{c} {kv}" for c, kv in sorted({(p.combo_id, p.kv)
                                                                      for p in points})],
                     "source": MEASURED})
    return {"method": "fit lengths as analyze computes run1's (fit_line through the points "
                      "with status and long_status ok, used = peak_mib - idle_mib; "
                      "fit_length_detail: the ctx where the line reaches gpu_gib - reserve_gib, "
                      "rounded down to 1024, clipped to the server maximum, extrapolated when "
                      "outside the measured ctx range; doc_length = ctx - ctx headroom); "
                      "descriptive",
            "run_ids": list(run_ids), "gpu_sizes_gib": GPU_SIZES_GIB, "reserve_gib": RESERVE_GIB,
            "runs": runs, "fit_lengths": fits, "fit_unavailable": unavailable,
            "kv_mismatch": mismatch, "source": COMPUTED, "exploratory": True}


# ---------------------------------------------------------------- the command
def _repo() -> dict:
    from memcliff.cli import _repo_state     # this repository's commit, as job_meta records it
    return _repo_state()


def _length_table(reader: _Reader, sides: Sequence[Side]) -> pd.DataFrame:
    """Success rate per length of each side read without problem (analysis.success_table),
    with n_matched_distractor: the trials of that length that answered a distractor value
    (DISTRACTOR_SCENARIOS; 0 for the other scenarios)."""
    keys = ["combo", "kv", "scenario", "length"]
    frames = []
    for side in dict.fromkeys(sides):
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


def _error_table(reader: _Reader, sides: Sequence[Side]) -> tuple[pd.DataFrame, list[dict]]:
    """(errors_by_length_batch5.csv or errors_by_length_batch6.csv, the errors_problems of that
    batch): per S8 side of `sides` read without problem and
    per length, its valid S8 trials (n_valid) counted by sysmon.s8_error_kind (each kind of
    S8_ERROR_KINDS a column; they sum to n_valid), from the prompt, answer and distractors of
    the trial's task in <base_dir>/<tasks_dir>/<model>/S8.jsonl and its output. An S8 side
    not "ok", or without a valid trial, or whose task file is missing or unreadable, or lacks a
    task of its valid trials, gives no rows; errors_problems lists it with its status and why
    (the side's detail when not "ok")."""
    rows, problems = [], []
    for side in dict.fromkeys(s for s in sides if S8_SCENARIO in s.scenarios):
        data = reader.side(side)
        where = {"run_id": side.run_id, "job": side.job, "combo": side.combo, "kv": side.kv,
                 "scenario": S8_SCENARIO}
        problem = data.detail
        if data.status == OK:
            df = data.df[data.df["scenario"] == S8_SCENARIO]
            path = (reader.base_dir / side.tasks_dir / COMBOS[side.combo].model.id
                    / f"{S8_SCENARIO}.jsonl")
            if df.empty:
                problem = "no valid trial"
            else:
                try:
                    tasks = reader.tasks(path)
                except AnalysisError as e:
                    problem = str(e)
                else:
                    missing = [k for k in dict.fromkeys(df["task_key"]) if k not in tasks]
                    if missing:
                        problem = (f"{len(missing)} task keys of its valid trials are not in "
                                   f"{path} (first: {missing[0]})")
        if data.status != OK or problem:
            problems.append({**where, "status": data.status, "problem": problem})
            continue
        kinds = [s8_error_kind(tasks[k].prompt, tasks[k].answer, tasks[k].distractors,
                               out if isinstance(out, str) else "")
                 for k, out in zip(df["task_key"], df["output"])]
        for n, group in pd.Series(kinds, index=df.index).groupby(df["length"], sort=True):
            count = Counter(group)
            rows.append({**where, "length": int(n), "n_valid": len(group),
                         **{k: count.get(k, 0) for k in S8_ERROR_KINDS}})
    table = pd.DataFrame(rows, columns=list(ERROR_COLS))
    table = table.sort_values(["run_id", "job", "combo", "kv", "scenario", "length"],
                              kind="stable").reset_index(drop=True)
    return table, problems


def _reference_info(reader: _Reader, sides: Sequence[Side]) -> list[dict]:
    """Each reference side as summary.json "reference" lists it: where, what, its status
    (and detail when not "ok")."""
    return [{"run_id": s.run_id, "phase": int(s.job[len("phase"):]), "combo": s.combo,
             "kv": s.kv, "scenario": "+".join(s.scenarios), "status": reader.side(s).status,
             "detail": reader.side(s).detail} for s in sides]


def _csv_rows(rows: Sequence[dict], cols: Sequence[str] = COMPARISON_COLS) -> pd.DataFrame:
    """One line per comparison. A pooled comparison's side (_pooled_side) gives its summed
    counts and its rotation, per task set joined by "/" ("-": not read) where the parts
    differ; task_sets (batch 3) joined by "+"; lengths (batch 4) by a space."""
    flat = []
    for r in rows:
        d = {k: r.get(k) for k in cols}
        for x in ("a", "b"):
            side = r[f"side_{x}"]
            rotation = side["rotation"]
            if isinstance(rotation, list):
                rotation = "/".join(v or "-" for v in rotation)
            d.update({f"rotation_{x}": rotation, f"n_trials_{x}": side["n_trials"],
                      f"n_valid_{x}": side["n_valid"]})
        if r.get("paired_by"):
            d["paired_by"] = "+".join(r["paired_by"])
        if r.get("ctx_mismatch_lengths") is not None:
            d["ctx_mismatch_lengths"] = " ".join(map(str, r["ctx_mismatch_lengths"]))
        if "task_sets" in cols:
            d["task_sets"] = "+".join(r["task_sets"])
        if "lengths" in cols:
            d["lengths"] = " ".join(map(str, r["lengths"]))
        flat.append(d)
    # object columns: counts stay integers next to the empty cells of comparisons not run
    return pd.DataFrame(flat, columns=list(cols), dtype=object)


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


def _holm_family(rows: Sequence[dict]) -> tuple[list[dict], list[str]]:
    """Holm over every primary comparison of `rows` (one family): one not "ok" counts as
    p = 1 (the family never shrinks) and gets no holm_p. Returns (the primary rows, the
    interim reasons)."""
    primary = [r for r in rows if r["family"] == PRIMARY]
    for r, p in zip(primary, holm([r["p"] if r["status"] == OK else 1.0 for r in primary])):
        if r["status"] == OK:
            r["holm_p"], r["holm_below_alpha"] = p, bool(p < ALPHA)
    return primary, _interim_reasons(primary)


def _holm_block(primary: Sequence[dict]) -> dict:
    return {"family": PRIMARY, "alpha": ALPHA, "n_tests": len(primary),
            "ids": [r["id"] for r in primary],
            "ids_p_one": [r["id"] for r in primary if r["status"] != OK]}


def _status_counts(rows: Sequence[dict]) -> dict:
    return {s: sum(r["status"] == s for r in rows) for s in (OK, NOT_RUN, ERROR)}


def _batch3_method() -> dict:
    sets = "; ".join(f"{folder}: seed {seed}, doc_shift {shift}"
                     for folder, (seed, shift) in REPLICATION_TASK_SETS.items())
    return {
        "family": "a Holm family of its own (holm), apart from batch 1-2",
        "comparisons": "as batch 1-2 (method): the same pairs, data rules, checks, sign-flip "
                       "test and slot bootstrap; a comparison of one task set has the 25 slots "
                       "(depth_idx, rep)",
        "pooled": "a pooled comparison (task_sets, parts) has one (A, B) pair of sides per task "
                  "set, both sides of a part conditions of one job folder; each part is read "
                  "and paired as a comparison of its own (parts: with its own 25-slot test, "
                  "descriptive); pairs never cross task sets. Checked per part: each side's "
                  "rotation, kv_mismatch and task set; its task files are checked by load_all "
                  "against the manifest of the home task folder (the sha256 in job_meta.json "
                  "and of each task file read). Checked across parts: every part's "
                  f"{', '.join(IDENTITY_KEYS)} (job_meta.json) must equal the first part's, "
                  "else error. Its slots are (task set, depth_idx, rep) (slot_key; 3 sets: "
                  "75), a slot's value the sum of the paired differences of that set's slot; p "
                  "= exact two-sided sign-flip test over these slot sums, diff_ci = slot "
                  "bootstrap 95 % percentile interval over them in (task set, depth_idx, rep) "
                  "order (bootstrap_reps resamples, seed bootstrap_seed); b, c, rates, diff and "
                  "p_pairs_mcnemar over all pairs; n_expected and the dropped counts summed over "
                  "the parts. Status error if a part has an error, else not run if a part is "
                  "not run, else error if the parts differ in llama-server, build or model",
        "holm": "over every primary comparison of batch 3 (holm.ids, n_tests of them); one "
                "whose status is not ok counts as p = 1 (holm.ids_p_one) and has no holm_p, so "
                "the family never shrinks; secondary comparisons are not corrected",
        "interim": "true while a primary comparison of batch 3 is not ok or has fewer pairs "
                   "than the design (n_pairs < n_expected): interim_reasons",
        "task_set": f"a side reading a replication task folder ({sets}) needs its manifest to "
                    "have that seed and doc_shift, any other side a manifest without those keys",
    }


def _batch4_method() -> dict:
    return {
        "family": "a Holm family of its own (holm), apart from batches 1-2 and 3",
        "comparisons": "as batch 1-2 (method): the same pairs, data rules, checks (rotation, "
                       "kv_mismatch, task set, llama-server, build and model, task files), "
                       "sign-flip test over the 25 slots (depth_idx, rep) and slot bootstrap",
        "lengths": "a comparison pairs over the lengths of its sides' phase (lengths): S7h "
                   f"({POST4_RUN_ID} phases 21, 22) all {len(LENGTHS)} of config.LENGTHS; "
                   f"Qwen2.5-7B (C6: {POST4_RUN_ID} phase 23, {ROT4_RUN_ID} phase 24) "
                   f"config.QWEN_LENGTHS ({', '.join(map(str, QWEN_LENGTHS))}), S2 and S7 "
                   "pooled; n_expected (so interim) counts those lengths only: 200 pairs per "
                   "comparison",
        "rotation": f"{POST4_RUN_ID} (phases 21-23) needs rotation on, {ROT4_RUN_ID} (phase 24) "
                    "off, read from job_meta.json as in batch 1-2 (method)",
        "holm": "over every primary comparison of batch 4 (holm.ids, n_tests of them); one "
                "whose status is not ok counts as p = 1 (holm.ids_p_one) and has no holm_p, so "
                "the family never shrinks; secondary comparisons are not corrected",
        "interim": "true while a primary comparison of batch 4 is not ok or has fewer pairs "
                   "than the design (n_pairs < n_expected): interim_reasons",
        "n_matched_distractor": "valid trials of a side's condition (side_a, side_b; per length "
                                "in success_by_length_batch4.csv) whose wrong answer is a "
                                "distractor value of its task ("
                                + ", ".join(BATCH4_DISTRACTOR_SCENARIOS) + "; S7h: one of its 7 "
                                "distractor hashes, S7: one of its 7 distractor numbers; 0 for "
                                "other scenarios); descriptive, not tested",
        "verifier": "the answer checks of docs/verifier_plan.md (memcliff/verify.py: "
                    "analyze-verify, ask) are not applied to batch 4 (its 읽기 규칙 4: their "
                    "test data stay batches 1-2; S7h is not one of verify.LITERAL_SCENARIOS)",
    }


def _batch5_method() -> dict:
    phases = sorted({int(s.job[len("phase"):]) for c in POSTHOC_BATCH5_COMPARISONS
                     for s in (c.a, c.b)})
    return {
        "family": "a Holm family of its own (holm), apart from batches 1-2, 3 and 4",
        "comparisons": "as batch 1-2 (method): the same pairs, data rules, checks (rotation, "
                       "kv_mismatch, task set, llama-server, build and model, task files), "
                       "sign-flip test over the 25 slots (depth_idx, rep) and slot bootstrap",
        "lengths": f"every comparison pairs over the lengths of its phase ({POST5_RUN_ID} phases "
                   f"{', '.join(map(str, phases))}: all {len(LENGTHS)} of config.LENGTHS); "
                   "n_expected (so interim) counts those: 200 pairs per comparison",
        "rotation": f"{POST5_RUN_ID} needs rotation on, read from job_meta.json as in batch 1-2 "
                    "(method)",
        "holm": "over every primary comparison of batch 5 (holm.ids, n_tests of them); one "
                "whose status is not ok counts as p = 1 (holm.ids_p_one) and has no holm_p, so "
                "the family never shrinks",
        "interim": "true while a primary comparison of batch 5 is not ok or has fewer pairs "
                   "than the design (n_pairs < n_expected): interim_reasons",
        "n_predict": f"S8 requests were capped at {S8_N_PREDICT} generated tokens "
                     f"(config.S8_N_PREDICT), S6 at {N_PREDICT} as every other scenario (each "
                     "answer record's n_predict)",
        "n_matched_distractor": "valid trials of a side's condition (side_a, side_b; per length "
                                "in success_by_length_batch5.csv) whose wrong answer is a "
                                "distractor value of its task (S8: the SHA256 of another line "
                                "of its document; 0 for S6); descriptive, not tested",
        "errors_by_length": f"{BATCH5_TABLES['errors_by_length']}: per S8 side read without "
                            "problem (status ok) and length, its valid trials (n_valid) by "
                            "sysmon.s8_error_kind, the first that fits of "
                            f"{', '.join(S8_ERROR_KINDS)} (they sum to n_valid), from the "
                            "prompt, answer and distractors of the trial's task in "
                            "<task folder>/<model>/S8.jsonl and its output; descriptive, not "
                            "tested (읽기 규칙 1)",
        "errors_problems": "the S8 sides that give no rows of "
                           f"{BATCH5_TABLES['errors_by_length']}: status not ok (problem: the "
                           "side's detail), or no valid trial, or its task file missing or "
                           "unreadable, or a task of its valid trials not in it",
        "reference": f"{BATCH5_TABLES['reference_by_length']}: the success per length (as "
                     f"{BATCH5_TABLES['success_by_length']}) of "
                     + "; ".join(s.label for s in BATCH5_REFERENCE_SIDES)
                     + " (읽기 규칙 1 and 3: the synthetic hash tasks of the same models and "
                       "Llama 3.1 8B's S6, set beside batch 5 by length); described, not "
                       "tested (other documents and values); a side whose status is not ok is "
                       "left out, each side's status (and detail) in reference",
        "verifier": "the answer checks of docs/verifier_plan.md (memcliff/verify.py: "
                    "analyze-verify, ask) are not applied to batch 5 (its 읽기 규칙 4)",
    }


def _batch6_error_sides(batch6: Sequence[PosthocComparison]) -> list[Side]:
    """The sides errors_by_length_batch6.csv describes: batch 6's own (each comparison's side A,
    its K8V4 condition in run_post6), of which _error_table takes the S8 ones; its sides B are
    batch 5's, in errors_by_length_batch5.csv."""
    return [cmp.a for cmp in batch6]


def _phase_numbers(sides: Sequence[Side]) -> str:
    return ", ".join(map(str, sorted({int(s.job[len("phase"):]) for s in sides})))


def _batch6_method() -> dict:
    sides_a = [c.a for c in POSTHOC_BATCH6_COMPARISONS]
    sides_b = [c.b for c in POSTHOC_BATCH6_COMPARISONS]
    s8_own = [s for s in dict.fromkeys(_batch6_error_sides(POSTHOC_BATCH6_COMPARISONS))
              if S8_SCENARIO in s.scenarios]
    return {
        "family": "a Holm family of its own (holm), apart from batches 1-2, 3, 4 and 5",
        "comparisons": "as batch 1-2 (method): the same pairs, data rules, checks (rotation, "
                       "kv_mismatch, task set, llama-server, build and model, task files), "
                       "sign-flip test over the 25 slots (depth_idx, rep) and slot bootstrap",
        "sides": f"A: Gemma 3 12B (C3) K 8-bit, V 4-bit ({K8V4}) of {POST6_RUN_ID} (phases "
                 f"{_phase_numbers(sides_a)}); B: f16-f16 or q4_0-q4_0 of the same model and "
                 f"scenario of {POST5_RUN_ID} (batch 5, phases {_phase_numbers(sides_b)}; not "
                 "run again)",
        "task_files": f"A ({POST6_RUN_ID}) and B ({POST5_RUN_ID}) come from different runs: "
                      "both sides must have used the same task file of their scenario (sha256 "
                      "in each side's job_meta.json, else the manifest; batch 6 reuses batch "
                      "5's Gemma S8.jsonl and S6.jsonl) and the same llama-server, build and "
                      "model (job_meta.json), else the comparison is an error",
        "lengths": f"every comparison pairs over the lengths of its phases (all {len(LENGTHS)} "
                   "of config.LENGTHS); n_expected (so interim) counts those: 200 pairs per "
                   "comparison",
        "rotation": f"{POST6_RUN_ID} and {POST5_RUN_ID} need rotation on, read from "
                    "job_meta.json as in batch 1-2 (method)",
        "holm": "over every primary comparison of batch 6 (holm.ids, n_tests of them); one "
                "whose status is not ok counts as p = 1 (holm.ids_p_one) and has no holm_p, so "
                "the family never shrinks",
        "interim": "true while a primary comparison of batch 6 is not ok or has fewer pairs "
                   "than the design (n_pairs < n_expected): interim_reasons",
        "n_predict": f"S8 requests were capped at {S8_N_PREDICT} generated tokens "
                     f"(config.S8_N_PREDICT), S6 at {N_PREDICT}, as in batch 5 (each answer "
                     "record's n_predict)",
        "n_matched_distractor": "valid trials of a side's condition (side_a, side_b; per length "
                                "in success_by_length_batch6.csv) whose wrong answer is a "
                                "distractor value of its task (S8: the SHA256 of another line "
                                "of its document; 0 for S6); descriptive, not tested",
        "success_by_length": f"{BATCH6_TABLES['success_by_length']}: the success per length of "
                             "every side of batch 6 read without problem, batch 5's sides B "
                             "included",
        "errors_by_length": f"{BATCH6_TABLES['errors_by_length']}: as "
                            f"{BATCH5_TABLES['errors_by_length']} (per S8 side read without "
                            "problem and length, its valid trials by sysmon.s8_error_kind, the "
                            f"first that fits of {', '.join(S8_ERROR_KINDS)}), for batch 6's "
                            "own S8 side ("
                            + "; ".join(s.label for s in s8_own)
                            + f"); its sides B, batch 5's, are in "
                              f"{BATCH5_TABLES['errors_by_length']}; descriptive, not tested "
                              "(읽기 규칙 4)",
        "errors_problems": "batch 6's own S8 side when it gives no rows of "
                           f"{BATCH6_TABLES['errors_by_length']}: status not ok (problem: the "
                           "side's detail), or no valid trial, or its task file missing or "
                           "unreadable, or a task of its valid trials not in it",
        "verifier": "the answer checks of docs/verifier_plan.md (memcliff/verify.py: "
                    "analyze-verify, ask) are not applied to batch 6 (its 읽기 규칙 5)",
    }


def analyze_posthoc(results_dir: Path, out_dir: Path,
                    comparisons: Sequence[PosthocComparison] = POSTHOC_COMPARISONS,
                    base_dir: Path = Path("."),
                    batch3: Sequence[PosthocComparison | PooledComparison]
                    = POSTHOC_BATCH3_COMPARISONS,
                    batch4: Sequence[PosthocComparison] = POSTHOC_BATCH4_COMPARISONS,
                    batch5: Sequence[PosthocComparison] = POSTHOC_BATCH5_COMPARISONS,
                    batch6: Sequence[PosthocComparison] = POSTHOC_BATCH6_COMPARISONS) -> dict:
    """Run `comparisons` (batches 1-2), `batch3`, `batch4`, `batch5` and `batch6` (a Holm
    family each) on the runs under results_dir (task folders relative to base_dir), and fit the
    memory curves of the post-hoc runs of batches 1-3 (memory_curves; every run but run1;
    batches 4-6 plan none); write summary.json, comparisons.csv and success_by_length.csv
    (batches 1-2), comparisons_batch3.csv and success_by_length_batch3.csv,
    comparisons_batch4.csv and success_by_length_batch4.csv, the four tables of BATCH5_TABLES
    (batch 5's S8 answers by kind, of the S8 sides of `batch5`; the reference sides
    BATCH5_REFERENCE_SIDES) and the three of BATCH6_TABLES (batch 6's S8 answers by kind, of
    the S8 sides A of `batch6`: _batch6_error_sides) into out_dir. Returns the summary as
    written."""
    results_dir, out_dir, base_dir = Path(results_dir), Path(out_dir), Path(base_dir)
    reader = _Reader(results_dir, base_dir)
    rows = [_compare(reader, cmp) for cmp in comparisons]
    primary, interim = _holm_family(rows)
    lengths = _length_table(reader, [s for cmp in comparisons for s in (cmp.a, cmp.b)])
    rows3 = [_compare_batch3(reader, cmp) for cmp in batch3]
    primary3, interim3 = _holm_family(rows3)
    lengths3 = _length_table(reader, [s for cmp in batch3 for s in _sides(cmp)])
    rows4 = [_compare_batch4(reader, cmp) for cmp in batch4]
    primary4, interim4 = _holm_family(rows4)
    lengths4 = _length_table(reader, [s for cmp in batch4 for s in (cmp.a, cmp.b)])
    rows5 = [_compare_batch4(reader, cmp) for cmp in batch5]
    primary5, interim5 = _holm_family(rows5)
    sides5 = [s for cmp in batch5 for s in (cmp.a, cmp.b)]
    lengths5 = _length_table(reader, sides5)
    errors5, errors_problems = _error_table(reader, sides5)
    reference = _length_table(reader, BATCH5_REFERENCE_SIDES)
    rows6 = [_compare_batch4(reader, cmp) for cmp in batch6]
    primary6, interim6 = _holm_family(rows6)
    lengths6 = _length_table(reader, [s for cmp in batch6 for s in (cmp.a, cmp.b)])
    errors6, errors_problems6 = _error_table(reader, _batch6_error_sides(batch6))
    run_ids = [r for r in dict.fromkeys(s.run_id for cmp in (*comparisons, *batch3)
                                        for s in _sides(cmp))
               if r != REGISTERED_RUN_ID]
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
        "holm": _holm_block(primary),
        "interim": bool(interim),
        "interim_reasons": interim,
        "status_counts": _status_counts(rows),
        "comparisons": rows,
        "f16_rotation_check": f16_rotation_check(results_dir),
        "tables": dict(TABLES),
        # added for batch 3 (the keys above are those of batches 1-2, unchanged)
        "batch3": {
            "plan": BATCH3_PLAN,
            "exploratory": True,
            "method": _batch3_method(),
            "holm": _holm_block(primary3),
            "interim": bool(interim3),
            "interim_reasons": interim3,
            "status_counts": _status_counts(rows3),
            "comparisons": rows3,
            "tables": dict(BATCH3_TABLES),
        },
        "memory_curves": memory_curves(results_dir, run_ids),
        # added for batch 4, after every key of batches 1-3 (unchanged)
        "batch4": {
            "plan": BATCH4_PLAN,
            "exploratory": True,
            "method": _batch4_method(),
            "holm": _holm_block(primary4),
            "interim": bool(interim4),
            "interim_reasons": interim4,
            "status_counts": _status_counts(rows4),
            "comparisons": rows4,
            "tables": dict(BATCH4_TABLES),
        },
        # added for batch 5, after every key of batches 1-4 (unchanged)
        "batch5": {
            "plan": BATCH5_PLAN,
            "exploratory": True,
            "method": _batch5_method(),
            "holm": _holm_block(primary5),
            "interim": bool(interim5),
            "interim_reasons": interim5,
            "status_counts": _status_counts(rows5),
            "comparisons": rows5,
            "tables": dict(BATCH5_TABLES),
            "reference": _reference_info(reader, BATCH5_REFERENCE_SIDES),
            "errors_problems": errors_problems,
        },
        # added for batch 6, after every key of batches 1-5 (unchanged)
        "batch6": {
            "plan": BATCH6_PLAN,
            "exploratory": True,
            "method": _batch6_method(),
            "holm": _holm_block(primary6),
            "interim": bool(interim6),
            "interim_reasons": interim6,
            "status_counts": _status_counts(rows6),
            "comparisons": rows6,
            "tables": dict(BATCH6_TABLES),
            "errors_problems": errors_problems6,
        },
    })
    out_dir.mkdir(parents=True, exist_ok=True)
    _csv_rows(summary["comparisons"]).to_csv(out_dir / TABLES["comparisons"], index=False)
    lengths.to_csv(out_dir / TABLES["success_by_length"], index=False)
    _csv_rows(summary["batch3"]["comparisons"], BATCH3_COMPARISON_COLS).to_csv(
        out_dir / BATCH3_TABLES["comparisons"], index=False)
    lengths3.to_csv(out_dir / BATCH3_TABLES["success_by_length"], index=False)
    _csv_rows(summary["batch4"]["comparisons"], BATCH4_COMPARISON_COLS).to_csv(
        out_dir / BATCH4_TABLES["comparisons"], index=False)
    lengths4.to_csv(out_dir / BATCH4_TABLES["success_by_length"], index=False)
    _csv_rows(summary["batch5"]["comparisons"], BATCH4_COMPARISON_COLS).to_csv(
        out_dir / BATCH5_TABLES["comparisons"], index=False)
    lengths5.to_csv(out_dir / BATCH5_TABLES["success_by_length"], index=False)
    errors5.to_csv(out_dir / BATCH5_TABLES["errors_by_length"], index=False)
    reference.to_csv(out_dir / BATCH5_TABLES["reference_by_length"], index=False)
    _csv_rows(summary["batch6"]["comparisons"], BATCH4_COMPARISON_COLS).to_csv(
        out_dir / BATCH6_TABLES["comparisons"], index=False)
    lengths6.to_csv(out_dir / BATCH6_TABLES["success_by_length"], index=False)
    errors6.to_csv(out_dir / BATCH6_TABLES["errors_by_length"], index=False)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def has_errors(summary: Mapping) -> bool:
    """A comparison (batches 1-2, 3, 4, 5 or 6), the f16 rotation check or the reading of a
    post-hoc memory curve has status "error" ("not run" is none). The descriptive parts of
    batches 5 and 6 (batch 5's reference sides, the S8 sides without error-kind rows) are
    reported, not counted."""
    batch3 = (summary.get("batch3") or {}).get("comparisons") or []
    batch4 = (summary.get("batch4") or {}).get("comparisons") or []
    batch5 = (summary.get("batch5") or {}).get("comparisons") or []
    batch6 = (summary.get("batch6") or {}).get("comparisons") or []
    memory = (summary.get("memory_curves") or {}).get("runs") or []
    return (any(r["status"] == ERROR
                for r in [*summary["comparisons"], *batch3, *batch4, *batch5, *batch6, *memory])
            or summary["f16_rotation_check"]["status"] == ERROR)


def _num(value, spec: str) -> str:
    return "-" if value is None else format(value, spec)


def _comparison_line(r: Mapping) -> str:
    """ID, status, difference with its interval, p, Holm p; pairs and counts when "ok" (a
    pooled comparison: also its task sets and slots), else the detail and trial counts."""
    holm_p = (_num(r["holm_p"], ".3g") if r["family"] == PRIMARY
              else "- (secondary, not corrected)")
    line = (f"  {r['id']}: {r['status']}, diff {_num(r['diff'], '+.3f')} "
            f"[{_num(r['diff_ci_low'], '+.3f')}, {_num(r['diff_ci_high'], '+.3f')}], "
            f"p {_num(r['p'], '.3g')}, Holm p {holm_p}")
    if r["status"] == OK:
        line += (f"; pairs {r['n_pairs']}/{r['n_expected']}, b {r['b']} c {r['c']}, rate A "
                 f"{_num(r['rate_a'], '.3f')} B {_num(r['rate_b'], '.3f')}")
        if r.get("parts"):
            line += f"; pooled over {'+'.join(r['task_sets'])}, {r['n_slots']} slots"
    else:
        line += (f"; {r['detail']} (trials A {r['side_a']['n_trials']}, B "
                 f"{r['side_b']['n_trials']})")
    return line


def _memory_lines(memory: Mapping) -> list[str]:
    if not memory["runs"]:
        return [f"post-hoc memory curves: none ({MEMORY_DIR}/<combo>.jsonl under "
                f"{', '.join(memory['run_ids'])})"]
    lines = [f"fit lengths of the post-hoc memory curves (computed as analyze does for run1, "
             f"descriptive: document tokens that fit with {memory['reserve_gib']} GiB reserve; "
             "outside the measured ctx range: 외삽 / extrapolated):"]
    fits: dict[tuple, list[dict]] = {}
    for f in memory["fit_lengths"]:
        fits.setdefault((f["run_id"], f["combo"], f["kv"]), []).append(f)
    for run in memory["runs"]:
        if run["status"] != OK:
            lines.append(f"  {run['run_id']}: {run['status']}: {run['detail']}")
            continue
        for (run_id, combo, kv), rows in fits.items():
            if run_id == run["run_id"]:
                lines.append(f"  {run_id} {combo} {kv}: " + ", ".join(
                    f"{f['gpu_gib']} GiB {f['doc_length']}"
                    + (" (외삽 / extrapolated)" if f["extrapolated"] else "") for f in rows))
        lines += [f"  {u['run_id']} {u['combo']} {u['kv']}: no fit ({u['reason']})"
                  for u in memory["fit_unavailable"] if u["run_id"] == run["run_id"]]
        lines += [f"  {m['run_id']} {m['combo']} {m['kv']}: left out (kv_mismatch)"
                  for m in memory["kv_mismatch"] if m["run_id"] == run["run_id"]]
    return lines


def report_lines(summary: Mapping, out_dir: Path) -> list[str]:
    """What analyze-posthoc prints: one line per comparison (ID, status, difference with its
    interval, p, Holm p), an "interim:" line while the results are interim, then the f16
    rotation check; batch 3 the same way under its own heading (its interim line "batch 3
    interim:"); the fit lengths of the post-hoc memory curves; batch 4 as batch 3 (after the
    lines of batches 1-3, which it leaves as they were); batch 5 as batch 4, with a line on its
    S8 answers by kind and one on its reference sides (_batch5_lines); batch 6 as batch 5,
    without reference sides (_batch6_lines; after every line of batches 1-5); the files
    written."""
    n_primary = summary["holm"]["n_tests"]
    lines = [f"post-hoc comparisons ({PLAN}; exploratory): diff = A - B with the slot bootstrap "
             f"95 % interval, p = exact sign-flip test over the 25 slots, Holm over the "
             f"{n_primary} primary comparisons (one not ok counts as p = 1; alpha {ALPHA})"]
    lines += [_comparison_line(r) for r in summary["comparisons"]]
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
    written = [TABLES["comparisons"], TABLES["success_by_length"]]
    batch3 = summary.get("batch3")
    if batch3 is not None:
        n3 = batch3["holm"]["n_tests"]
        slots = len(DEPTHS) * REPS
        n_sets = max((len(r["task_sets"]) for r in batch3["comparisons"] if r.get("parts")),
                     default=0)
        pooled = (f" (pooled over {n_sets} task sets: task set x depth x rep, {n_sets * slots} "
                  "slots)" if n_sets else "")
        lines.append(f"post-hoc batch 3 ({BATCH3_PLAN}; exploratory, its own Holm family): "
                     f"diff = A - B with the slot bootstrap 95 % interval, p = exact sign-flip "
                     f"test over the {slots} slots{pooled}, Holm over the {n3} primary "
                     f"comparisons of batch 3 (one not ok counts as p = 1; alpha {ALPHA})")
        lines += [_comparison_line(r) for r in batch3["comparisons"]]
        if batch3["interim"]:
            reasons = batch3["interim_reasons"]
            lines.append(f"batch 3 interim: {len(reasons)} of {n3} primary comparisons not ok "
                         f"or short of pairs ({'; '.join(reasons)}); every batch-3 Holm p may "
                         "change once they are complete")
        written += [BATCH3_TABLES["comparisons"], BATCH3_TABLES["success_by_length"]]
    if summary.get("memory_curves") is not None:
        lines += _memory_lines(summary["memory_curves"])
    batch4 = summary.get("batch4")
    if batch4 is not None:
        n4 = batch4["holm"]["n_tests"]
        lines.append(f"post-hoc batch 4 ({BATCH4_PLAN}; exploratory, its own Holm family): "
                     f"diff = A - B with the slot bootstrap 95 % interval, p = exact sign-flip "
                     f"test over the {len(DEPTHS) * REPS} slots, pairs over each comparison's "
                     f"lengths (S7h: all {len(LENGTHS)}; Qwen2.5-7B (C6) over "
                     f"{QWEN_LENGTHS[0]}-{QWEN_LENGTHS[-1]}, S2+S7 pooled), Holm over the {n4} "
                     f"primary comparisons of batch 4 (one not ok counts as p = 1; alpha "
                     f"{ALPHA}); the answer checks (analyze-verify) are not applied to batch 4")
        lines += [_comparison_line(r) for r in batch4["comparisons"]]
        if batch4["interim"]:
            reasons = batch4["interim_reasons"]
            lines.append(f"batch 4 interim: {len(reasons)} of {n4} primary comparisons not ok "
                         f"or short of pairs ({'; '.join(reasons)}); every batch-4 Holm p may "
                         "change once they are complete")
        written += [BATCH4_TABLES["comparisons"], BATCH4_TABLES["success_by_length"]]
    batch5 = summary.get("batch5")
    if batch5 is not None:
        lines += _batch5_lines(batch5)
        written += list(BATCH5_TABLES.values())
    batch6 = summary.get("batch6")
    if batch6 is not None:
        lines += _batch6_lines(batch6)
        written += list(BATCH6_TABLES.values())
    lines.append(f"wrote {Path(out_dir) / 'summary.json'}, {', '.join(written)}")
    return lines


def _batch5_lines(batch5: Mapping) -> list[str]:
    """Batch 5 as batch 4 (heading, comparisons, interim), then which S8 sides have rows of
    errors_by_length_batch5.csv (the others with their status, or their problem when "ok"),
    and the status of each reference side."""
    n5 = batch5["holm"]["n_tests"]
    lines = [f"post-hoc batch 5 ({BATCH5_PLAN}; exploratory, its own Holm family): diff = A - B "
             f"with the slot bootstrap 95 % interval, p = exact sign-flip test over the "
             f"{len(DEPTHS) * REPS} slots, pairs over all {len(LENGTHS)} lengths, Holm over the "
             f"{n5} primary comparisons of batch 5 (one not ok counts as p = 1; alpha {ALPHA}); "
             "the answer checks (analyze-verify) are not applied to batch 5"]
    lines += [_comparison_line(r) for r in batch5["comparisons"]]
    if batch5["interim"]:
        reasons = batch5["interim_reasons"]
        lines.append(f"batch 5 interim: {len(reasons)} of {n5} primary comparisons not ok or "
                     f"short of pairs ({'; '.join(reasons)}); every batch-5 Holm p may change "
                     "once they are complete")
    n_s8 = len({(side["run_id"], side["job"], side["combo"], side["kv"])
                for r in batch5["comparisons"] for side in (r["side_a"], r["side_b"])
                if S8_SCENARIO in side["scenarios"]})
    problems = batch5["errors_problems"]
    line = (f"batch 5 S8 answers by kind (descriptive): {BATCH5_TABLES['errors_by_length']}, "
            f"{n_s8 - len(problems)} of {n_s8} S8 sides")
    if problems:
        line += "; no rows for " + "; ".join(
            f"{p['run_id']}/{p['job']} {p['combo']} {p['kv']}: "
            + (p["problem"] if p["status"] == OK else p["status"]) for p in problems)
    lines.append(line)
    lines.append(f"batch 5 reference (described beside batch 5, not tested): "
                 f"{BATCH5_TABLES['reference_by_length']}: " + ", ".join(
                     f"{r['run_id']}/phase{r['phase']} {r['combo']} {r['kv']} {r['scenario']} "
                     f"{r['status']}" for r in batch5["reference"]))
    return lines


def _batch6_lines(batch6: Mapping) -> list[str]:
    """Batch 6 as batch 5 (heading, comparisons, interim), then whether its own S8 side (side A
    of its S8 comparisons) has rows of errors_by_length_batch6.csv (else its status, or its
    problem when "ok"); no reference sides."""
    n6 = batch6["holm"]["n_tests"]
    lines = [f"post-hoc batch 6 ({BATCH6_PLAN}; exploratory, its own Holm family): diff = A - B "
             f"with the slot bootstrap 95 % interval, p = exact sign-flip test over the "
             f"{len(DEPTHS) * REPS} slots, pairs over all {len(LENGTHS)} lengths, A = "
             f"{POST6_RUN_ID} K8V4 {K8V4}, B = batch 5's {POST5_RUN_ID} f16-f16 or q4_0-q4_0, "
             f"Holm over the {n6} primary comparisons of batch 6 (one not ok counts as p = 1; "
             f"alpha {ALPHA}); the answer checks (analyze-verify) are not applied to batch 6"]
    lines += [_comparison_line(r) for r in batch6["comparisons"]]
    if batch6["interim"]:
        reasons = batch6["interim_reasons"]
        lines.append(f"batch 6 interim: {len(reasons)} of {n6} primary comparisons not ok or "
                     f"short of pairs ({'; '.join(reasons)}); every batch-6 Holm p may change "
                     "once they are complete")
    n_s8 = len({(side["run_id"], side["job"], side["combo"], side["kv"])
                for r in batch6["comparisons"] for side in (r["side_a"],)
                if S8_SCENARIO in side["scenarios"]})
    problems = batch6["errors_problems"]
    line = (f"batch 6 S8 answers by kind (descriptive, its own S8 side; batch 5's in "
            f"{BATCH5_TABLES['errors_by_length']}): {BATCH6_TABLES['errors_by_length']}, "
            f"{n_s8 - len(problems)} of {n_s8} S8 sides")
    if problems:
        line += "; no rows for " + "; ".join(
            f"{p['run_id']}/{p['job']} {p['combo']} {p['kv']}: "
            + (p["problem"] if p["status"] == OK else p["status"]) for p in problems)
    lines.append(line)
    return lines
