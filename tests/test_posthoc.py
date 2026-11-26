"""Tests for memcliff.posthoc: small synthetic result folders and task files in tmp_path."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import shlex
import shutil
import subprocess
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd
import pytest
import requests

from memcliff import cli, posthoc
from memcliff.analysis import (
    AnalysisError, _memory_sections, holm, mcnemar_exact, sign_flip_p, slot_bootstrap_ci,
)
from memcliff.cli import main
from memcliff.config import (
    COMBOS, DEFAULT_TASKS_DIR, DEPTHS, LENGTHS, PHASES, POSTHOC_BATCH12_PHASES, POSTHOC_PHASES,
    QWEN_LENGTHS, REPLICATION_DOC_SHIFT, REPLICATION_SEED, REPLICATION_SETS,
    REPLICATION_TASKS_DIR, REPS, ROTATION_OFF_PHASES, SEED, Scenario, trial_key,
)
from memcliff.memory import MemPoint
from memcliff.runner import run_condition
from memcliff.sysmon import (
    S8_ERROR_KINDS, SYSMON_BYTES, SYSMON_PATH, SYSMON_SHA256, s8_error_kind)
from memcliff.posthoc import (
    ERROR, NOT_RUN, OK, POSTHOC_BATCH3_COMPARISONS, POSTHOC_BATCH4_COMPARISONS,
    POSTHOC_COMPARISONS, PooledComparison, PosthocComparison, Side, analyze_posthoc,
    f16_rotation_check, rotation_of,
)
from memcliff.tasks import Task, task_key, write_tasks

ROOT = Path(__file__).resolve().parent.parent
MODEL = {combo: COMBOS[combo].model.id for combo in ("C1", "C3", "C4", "C5", "C6")}
ANSWERS = {"S1": "smoked paprika", "S2": "4817305", "S3": "0123456789abcdef0123456789abcdef"}
WRONG = {"S1": "I don't know.", "S2": "1234567", "S3": "fedcba9876543210fedcba9876543210"}
CELLS = [(n, d, r) for n in LENGTHS for d in range(len(DEPTHS)) for r in range(REPS)]
F16, Q8, Q4, KONLY, VONLY = "f16-f16", "q8_0-q8_0", "q4_0-q4_0", "q4_0-f16", "f16-q4_0"
ROT_OFF = {"LLAMA_ATTN_ROT_DISABLE": "1"}
BY_ID = lambda summary: {r["id"]: r for r in summary["comparisons"]}


# ---------------------------------------------------------------- fake tasks and results
REP2_SET = {"seed": REPLICATION_SEED, "doc_shift": REPLICATION_DOC_SHIFT}   # manifest keys


def write_task_set(tasks_dir: Path, prompt: str = "prompt",
                   manifest_keys: dict | None = None) -> dict[str, dict[str, str]]:
    """C1 S1-S3 and C3 S1 task files with a manifest each (plus manifest_keys, e.g. REP2_SET
    for a replication task set); model -> {file: sha256}."""
    files = {}
    for combo, scenarios in (("C1", ("S1", "S2", "S3")), ("C3", ("S1",))):
        model = MODEL[combo]
        manifest = {}
        for sc in scenarios:
            tasks = [Task(task_key(model, Scenario(sc), n, d, r), model, Scenario(sc), n, d, r,
                          prompt, n, ANSWERS[sc]) for n, d, r in CELLS]
            manifest[f"{sc}.jsonl"] = write_tasks(tasks, tasks_dir / model / f"{sc}.jsonl")
        (tasks_dir / model / "manifest.json").write_text(
            json.dumps({**manifest, **(manifest_keys or {})}, sort_keys=True))
        files[model] = manifest
    return files


def grid(combo: str, kv: str, scenarios, wrong=lambda sc, n, d, r: False) -> list[dict]:
    model = MODEL[combo]
    return [{"trial": trial_key(combo, kv, Scenario(sc), n, d, r),
             "task_key": task_key(model, Scenario(sc), n, d, r), "combo": combo, "kv": kv,
             "model_id": model, "scenario": sc, "length": n, "depth_idx": d, "rep": r,
             "output": WRONG[sc] if wrong(sc, n, d, r) else ANSWERS[sc], "valid": True,
             "failure": None, "ctx": 131072}
            for sc in scenarios for n, d, r in CELLS]


def write_job(job_dir: Path, records: list[dict], files: dict[str, dict], env=None,
              **more_meta) -> None:
    """A job folder: job_meta.json (task sha256s of the records' model, env_vars, more_meta)
    and the answers files."""
    job_dir.mkdir(parents=True, exist_ok=True)
    model = records[0]["model_id"]
    used = {f"{r['scenario']}.jsonl" for r in records}
    meta = {"repo": {"commit": "c0ffee", "dirty": False}, "env_vars": dict(env or {}),
            "tasks": {"model_id": model,
                      "files": {k: v for k, v in files[model].items() if k in used}},
            **more_meta}
    (job_dir / "job_meta.json").write_text(json.dumps(meta))
    for r in records:
        with open(job_dir / f"answers_{r['combo']}_{r['kv']}.jsonl", "a") as f:
            f.write(json.dumps(r) + "\n")


@pytest.fixture
def world(tmp_path):
    """(results folder, tasks folder files); the working folder (base_dir) is tmp_path."""
    return tmp_path / "results", write_task_set(tmp_path / "tasks")


def run(tmp_path: Path, comparisons=POSTHOC_COMPARISONS) -> dict:
    return analyze_posthoc(tmp_path / "results", tmp_path / "out", comparisons, base_dir=tmp_path)


# ---------------------------------------------------------------- the comparison list
def _plan_side(text: str) -> Side:
    m = re.fullmatch(r"(\w+) 단계(\d+) (C\d) (\S+) (\S+)(?: \((.+)\))?", text.strip())
    assert m, text
    run_id, phase, combo, kv, scenarios, note = m.groups()
    assert note in (None, "회전 끔") or re.fullmatch(r"tasks_rep\d", note), note
    return Side(run_id, f"phase{phase}", combo, kv, tuple(scenarios.split("+")),
                note if note and note.startswith("tasks_rep") else "tasks",
                "off" if note == "회전 끔" else "on")


def test_comparisons_are_the_plan_table():
    plan = (ROOT / "docs" / "posthoc_plan.md").read_text(encoding="utf-8")
    table = plan.split("\n## 비교 목록", 1)[1].split("\n## ", 1)[0]
    rows = [[c.strip() for c in line.strip("|").split("|")]
            for line in table.splitlines() if line.startswith("| `")]
    family = {"주": "primary", "보조": "secondary"}
    expected = [(cid.strip("`"), family[fam], _plan_side(a), _plan_side(b))
                for cid, fam, a, b in rows]
    assert len(expected) == 11
    assert [(c.id, c.family, c.a, c.b) for c in POSTHOC_COMPARISONS] == expected
    assert [c.family for c in POSTHOC_COMPARISONS].count("primary") == 9
    assert len({c.id for c in POSTHOC_COMPARISONS}) == 11
    # job folder names only (not looked up in config.PHASES); the S7 sides name phases 15
    # and 16 as config.PHASES defines them (Task 27): combo, KV condition and scenario
    assert {c.a.job for c in POSTHOC_COMPARISONS} >= {"phase15", "phase16"}
    phases = {f"phase{p.number}": p for p in PHASES}
    s7_sides = [side for c in POSTHOC_COMPARISONS for side in (c.a, c.b)
                if side.job in ("phase15", "phase16")]
    assert len(s7_sides) == 4
    for side in s7_sides:
        ph = phases[side.job]
        assert (side.run_id, side.combo, side.scenarios) == (
            "run_post", ph.combo_id, tuple(sc.value for sc in ph.scenarios))
        assert side.kv in {kv.label for kv in ph.kvs}


def _batch_3_part(heading: str) -> str:
    plan = (ROOT / "docs" / "posthoc_plan.md").read_text(encoding="utf-8")
    section = plan.split("\n## 3차 사후 탐색 (2026-11-21)", 1)[1].split("\n## ", 1)[0]
    return section.split(f"\n### {heading}", 1)[1].split("\n### ", 1)[0]


def test_batch_3_plan_matches_config():
    # the experiment table of 3차 사후 탐색: phase, combo, task folder (seed, doc_shift) as
    # config.PHASES and config.REPLICATION_SETS give them
    rows = [[c.strip() for c in line.strip("|").split("|")]
            for line in _batch_3_part("실험").splitlines() if re.match(r"\| \d+ \|", line)]
    # batch 3 is phases 17-20 (batch 4, from phase 21, has a section of its own)
    assert [int(r[0]) for r in rows] == [17, 18, 19, 20]
    assert {17, 18, 19, 20} <= set(POSTHOC_PHASES) - set(POSTHOC_BATCH12_PHASES)
    phases = {p.number: p for p in PHASES}
    for number, model, condition, folder, run_id in rows:
        ph = phases[int(number)]
        assert model.endswith(f"({ph.combo_id})")
        assert condition.startswith(", ".join(kv.label for kv in ph.kvs) + " × "
                                    + ", ".join(sc.value for sc in ph.scenarios))
        if ph.number in REPLICATION_SETS:
            name, seed, shift = REPLICATION_SETS[ph.number]
            assert folder == f"`{name}` (seed {seed}, doc_shift {shift})"
            assert run_id == f"`run_rep{name[len('tasks_rep'):]}`"
        else:
            assert (folder, run_id) == (f"`{DEFAULT_TASKS_DIR}`", "`run_post3`")
    # the comparison IDs Task 33 uses: 5 primary (their own Holm family), 2 secondary
    ids = re.findall(r"^\| `(\w+)` \| (주|보조) \|", _batch_3_part("비교 목록"), re.M)
    assert ids == [("gemma_q4_vs_f16_S1_rep_pooled", "주"), ("gemma4b_q4_vs_f16_S1", "주"),
                   ("gemma4b_q4_vs_f16_S7", "주"), ("llama3b_q4_vs_f16_S1", "주"),
                   ("llama3b_q4_vs_f16_S7", "주"), ("gemma_q4_vs_f16_S1_rep3", "보조"),
                   ("gemma_q4_vs_f16_S1_rep4", "보조")]
    assert not {i for i, _ in ids} & {c.id for c in POSTHOC_COMPARISONS}


def test_batch_3_comparisons_are_the_plan_table():
    rows = [[c.strip() for c in line.strip("|").split("|")]
            for line in _batch_3_part("비교 목록").splitlines() if line.startswith("| `")]
    family = {"주": "primary", "보조": "secondary"}
    expected = []
    for cid, fam, a, b in rows:
        sides_a, sides_b = ([_plan_side(x) for x in cell.split("; ")] for cell in (a, b))
        expected.append((cid.strip("`"), family[fam],
                         tuple(zip(sides_a, sides_b)) if len(sides_a) > 1 else
                         (sides_a[0], sides_b[0])))
    got = [(c.id, c.family, c.parts if isinstance(c, PooledComparison) else (c.a, c.b))
           for c in POSTHOC_BATCH3_COMPARISONS]
    assert got == expected and len(got) == 7
    assert [c.family for c in POSTHOC_BATCH3_COMPARISONS].count("primary") == 5
    pooled = POSTHOC_BATCH3_COMPARISONS[0]
    assert isinstance(pooled, PooledComparison)
    assert pooled.task_sets == ("tasks_rep2", "tasks_rep3", "tasks_rep4")
    # every side names its phase as config.PHASES defines it, on the task folder that phase
    # runs on (config.REPLICATION_SETS, else the default), rotation on
    phases = {f"phase{p.number}": p for p in PHASES}
    for c in POSTHOC_BATCH3_COMPARISONS:
        for side in posthoc._sides(c):
            ph = phases[side.job]
            assert ph.number in (12, 17, 18, 19, 20)       # tasks_rep2 (batch 1) and batch 3
            assert side.combo == ph.combo_id and side.kv in {kv.label for kv in ph.kvs}
            assert set(side.scenarios) <= {sc.value for sc in ph.scenarios}
            assert side.tasks_dir == REPLICATION_SETS.get(ph.number, (DEFAULT_TASKS_DIR,))[0]
            assert side.rotation == "on"


def test_replication_task_sets_follow_config():
    assert posthoc.REPLICATION_TASK_SETS == {
        "tasks_rep2": (20261209, 1), "tasks_rep3": (20261210, 2), "tasks_rep4": (20261211, 3)}
    assert posthoc.REPLICATION_TASK_SETS[REPLICATION_TASKS_DIR] == (REPLICATION_SEED,
                                                                    REPLICATION_DOC_SHIFT)


def test_pooled_comparison_rejects_bad_parts():
    def side(tasks_dir, kv=Q4, run_id="run_rep2", combo="C3"):
        return Side(run_id, "phase12", combo, kv, ("S1",), tasks_dir, "on")
    ok = ((side("tasks_rep2"), side("tasks_rep2", F16)),
          (side("tasks_rep3"), side("tasks_rep3", F16)))
    assert PooledComparison("x", "primary", ok, "").task_sets == ("tasks_rep2", "tasks_rep3")
    assert [c.id for c in PooledComparison("x", "primary", ok, "").comparisons] == [
        "x[tasks_rep2]", "x[tasks_rep3]"]
    for parts in (ok[:1],                                              # one task set
                  (ok[0], (side("tasks_rep3"), side("tasks_rep4", F16))),   # A and B differ
                  (ok[0], (side("tasks_rep3"), side("tasks_rep3", Q8))),    # another condition
                  (ok[0], (side("tasks_rep3", combo="C1"), side("tasks_rep3", F16, combo="C1"))),
                  (ok[0], ok[0])):                                     # one set twice
        with pytest.raises(ValueError):
            PooledComparison("x", "primary", parts, "")
    with pytest.raises(ValueError):
        PooledComparison("x", "tertiary", ok, "")


def test_side_and_comparison_reject_bad_values():
    with pytest.raises(ValueError):
        Side("run1", "phase1", "C1", F16, ("S1",), "tasks", "maybe")
    a = Side("run1", "phase1", "C1", F16, ("S1",), "tasks", "on")
    with pytest.raises(ValueError):
        PosthocComparison("x", "tertiary", a, a, "")
    with pytest.raises(ValueError):       # pairs by scenario: both sides need the same ones
        PosthocComparison("x", "primary", a, Side("run1", "phase1", "C1", Q4, ("S2",), "tasks",
                                                  "on"), "")


def test_side_lengths():
    # a side's lengths: the experiment's (config.LENGTHS) unless it names fewer (batch 4's
    # Qwen2.5-7B: QWEN_LENGTHS); both sides of a comparison pair over the same lengths
    a = Side("run1", "phase1", "C1", F16, ("S1",), "tasks", "on")
    assert a.lengths == LENGTHS
    short = replace(a, lengths=QWEN_LENGTHS)
    assert short.lengths == (2048, 4096, 8192, 16384) and short != a
    for bad in ((), (2048, 3000), (4096, 2048), (2048, 2048)):
        with pytest.raises(ValueError):
            replace(a, lengths=bad)
    with pytest.raises(ValueError):
        PosthocComparison("x", "primary", short, replace(a, kv=Q4), "")
    assert PosthocComparison("x", "primary", short, replace(short, kv=Q4), "").a is short
    parts = tuple((replace(short, tasks_dir=t), replace(short, kv=Q4, tasks_dir=t))
                  for t in ("tasks_rep2", "tasks_rep3"))
    assert PooledComparison("x", "primary", parts, "").task_sets == ("tasks_rep2", "tasks_rep3")
    with pytest.raises(ValueError):       # a part pairs over other lengths than the others
        PooledComparison("x", "primary", (parts[0], (replace(a, tasks_dir="tasks_rep3"),
                                                     replace(a, kv=Q4, tasks_dir="tasks_rep3"))),
                         "")
    with pytest.raises(ValueError):       # the two sides of a part differ
        PooledComparison("x", "primary", (parts[0], (parts[1][0], replace(
            parts[1][1], lengths=LENGTHS))), "")


# ---------------------------------------------------------------- pairs and counts
def test_pairs_and_discordant_counts(world, tmp_path):
    results, files = world
    # A (run_post q8) misses the long lengths at depths 0-1 (30 trials); B (run1 f16) misses
    # 2048 at depth 0 (5 trials)
    write_job(results / "run1" / "phase9",
              grid("C3", F16, ["S1"], wrong=lambda sc, n, d, r: n == 2048 and d == 0), files)
    write_job(results / "run_post" / "phase10",
              grid("C3", Q8, ["S1"], wrong=lambda sc, n, d, r: n >= 65536 and d < 2), files)
    s = run(tmp_path)
    r = BY_ID(s)["gemma_q8_vs_f16_S1"]
    assert (r["status"], r["detail"]) == (OK, None)
    assert (r["n_pairs"], r["n_expected"], r["n_slots"], r["b"], r["c"]) == (200, 200, 25, 5, 30)
    assert (r["rate_a"], r["rate_b"], r["diff"]) == pytest.approx((0.85, 0.975, -0.125))
    assert r["paired_by"] == ["length", "depth_idx", "rep"]
    # the registered tests' functions over the 25 slot sums (slot order: depth_idx, rep)
    d = [-2] * REPS + [-3] * REPS + [0] * (REPS * 3)       # +1 at 2048 and -3 long at depth 0
    assert r["p"] == pytest.approx(sign_flip_p(d))
    assert (r["diff_ci_low"], r["diff_ci_high"]) == pytest.approx(slot_bootstrap_ci(d, [8] * 25))
    # Holm over all 9 primary comparisons, the 8 not run counted as p = 1
    primary = [c.id for c in POSTHOC_COMPARISONS if c.family == "primary"]
    assert s["holm"]["ids"] == primary and s["holm"]["n_tests"] == 9
    assert s["holm"]["ids_p_one"] == primary[1:]
    assert r["holm_p"] == pytest.approx(min(1.0, 9 * r["p"]))
    assert r["holm_p"] == pytest.approx(holm([r["p"]] + [1.0] * 8)[0])
    assert s["interim"] is True and len(s["interim_reasons"]) == 8
    assert s["interim_reasons"][0] == "gemma_konly_vs_f16_S1 not run"
    assert (r["side_a"]["n_trials"], r["side_b"]["n_trials"]) == (200, 200)
    assert r["exploratory"] is True and s["exploratory"] is True
    assert s["parameters"] == {"alpha": 0.05, "bootstrap_reps": 10_000, "bootstrap_seed": 20261208}
    assert s["created"] and "commit" in s["repo"]

    out = tmp_path / "out"
    assert json.loads((out / "summary.json").read_text())["comparisons"][0]["b"] == 5
    with open(out / "comparisons.csv") as f:
        rows = {row["id"]: row for row in csv.DictReader(f)}
    assert len(rows) == 11 and rows["gemma_q8_vs_f16_S1"]["c"] == "30"
    assert rows["gemma_q4_vs_f16_S7"]["status"] == NOT_RUN
    with open(out / "success_by_length.csv") as f:
        lengths = list(csv.DictReader(f))
    assert list(lengths[0]) == ["run_id", "job", "combo", "kv", "scenario", "length", "k", "n",
                                "rate", "n_matched_distractor"]
    assert {x["n_matched_distractor"] for x in lengths} == {"0"}       # S1: no distractors
    by_key = {(x["run_id"], x["job"], x["kv"], x["length"]): x for x in lengths}
    assert len(by_key) == 16                       # two conditions x 8 lengths
    assert (by_key[("run1", "phase9", F16, "2048")]["k"], by_key[("run1", "phase9", F16, "2048")]["n"]) == ("20", "25")
    assert by_key[("run_post", "phase10", Q8, "129024")]["rate"] == "0.6"


def test_pooled_scenarios_pair_by_scenario(world, tmp_path):
    results, files = world
    write_job(results / "run1" / "phase1", grid("C1", F16, ["S1", "S2", "S3"]), files)
    write_job(results / "run_rot" / "phase13",
              grid("C1", Q4, ["S1", "S2", "S3"], wrong=lambda sc, n, d, r: sc == "S3" and r == 0),
              files, env=ROT_OFF)
    r = BY_ID(run(tmp_path))["llama_q4_rotoff_vs_f16_S1S2S3"]
    assert r["status"] == OK and r["paired_by"] == ["scenario", "length", "depth_idx", "rep"]
    assert (r["n_pairs"], r["n_expected"], r["b"], r["c"]) == (600, 600, 0, 40)
    assert r["side_a"]["rotation"] == "off" and r["side_b"]["rotation"] == "on"


# ---------------------------------------------------------------- rotation
@pytest.mark.parametrize("env, rotation", [
    ({}, "on"), ({"LLAMA_ATTN_ROT_DISABLE": "0"}, "on"), ({"LLAMA_ATTN_ROT_DISABLE": "1"}, "off"),
    ({"LLAMA_ATTN_ROT_DISABLE": "2"}, "off"), ({"LLAMA_ATTN_ROT_DISABLE": " 1"}, "off"),
    ({"LLAMA_ATTN_ROT_DISABLE": ""}, "on"), ({"LLAMA_ATTN_ROT_DISABLE": "no"}, "on"),
    ({"GGML_CUDA_FA": "1"}, "on"), (None, "on")])
def test_rotation_of_reads_env_vars_like_atoi(env, rotation):
    assert rotation_of(None if env is None else {"env_vars": env}) == rotation


def test_rotation_mismatch_is_an_error(world, tmp_path):
    results, files = world
    write_job(results / "run1" / "phase9", grid("C3", F16, ["S1"]) + grid("C3", Q4, ["S1"]), files)
    # phase 14 run with rotation on: both comparisons that need it off are refused
    write_job(results / "run_rot" / "phase14", grid("C3", Q4, ["S1"]), files)
    rows = BY_ID(run(tmp_path))
    for cid in ("gemma_q4_rotoff_vs_f16_S1", "gemma_q4_rotoff_vs_roton_S1"):
        assert rows[cid]["status"] == "error"
        assert rows[cid]["detail"].startswith("rotation mismatch: run_rot/phase14 ran with "
                                              "attention rotation on")
        assert rows[cid]["p"] is None and rows[cid]["side_a"]["n_trials"] == 200
    assert posthoc.has_errors({"comparisons": list(rows.values()),
                               "f16_rotation_check": {"status": NOT_RUN}})
    # rotation off as recorded: ok
    (results / "run_rot" / "phase14" / "job_meta.json").unlink()
    for f in (results / "run_rot" / "phase14").glob("answers_*"):
        f.unlink()
    write_job(results / "run_rot" / "phase14", grid("C3", Q4, ["S1"]), files, env=ROT_OFF)
    rows = BY_ID(run(tmp_path))
    assert rows["gemma_q4_rotoff_vs_f16_S1"]["status"] == OK
    assert rows["gemma_q4_rotoff_vs_roton_S1"]["status"] == OK


def test_rotation_off_on_a_rotation_on_side_is_an_error(world, tmp_path):
    results, files = world
    write_job(results / "run1" / "phase9", grid("C3", F16, ["S1"]), files, env=ROT_OFF)
    write_job(results / "run_post" / "phase10", grid("C3", Q8, ["S1"]), files)
    r = BY_ID(run(tmp_path))["gemma_q8_vs_f16_S1"]
    assert r["status"] == "error" and "run1/phase9 ran with attention rotation off" in r["detail"]
    assert r["detail"].endswith("[B]")


# ---------------------------------------------------------------- task files
def test_task_files_must_be_the_same_across_runs(world, tmp_path):
    results, files = world
    rep2 = write_task_set(tmp_path / "tasks_rep2", prompt="another document",
                          manifest_keys=REP2_SET)
    assert rep2[MODEL["C3"]]["S1.jsonl"] != files[MODEL["C3"]]["S1.jsonl"]
    write_job(results / "run1" / "phase9", grid("C3", F16, ["S1"]), files)
    write_job(results / "run_rep2" / "phase12", grid("C3", F16, ["S1"]) + grid("C3", Q4, ["S1"]),
              rep2)
    a = Side("run_rep2", "phase12", "C3", Q4, ("S1",), "tasks_rep2", "on")
    across = PosthocComparison("rep2_vs_run1", "primary", a,
                               Side("run1", "phase9", "C3", F16, ("S1",), "tasks", "on"), "")
    within = PosthocComparison("rep2_within", "primary", a,
                               Side("run_rep2", "phase12", "C3", F16, ("S1",), "tasks_rep2", "on"),
                               "")
    rows = BY_ID(run(tmp_path, (across, within)))
    assert rows["rep2_vs_run1"]["status"] == "error"
    assert rows["rep2_vs_run1"]["detail"].startswith("task files differ: S1.jsonl run_rep2/phase12 "
                                                     "(tasks_rep2)")
    assert rows["rep2_within"]["status"] == OK        # one run, one task folder: not compared
    # the plan's replication comparison reads tasks_rep2 for both sides
    assert BY_ID(run(tmp_path))["gemma_q4_vs_f16_S1_rep2"]["status"] == OK


def test_task_set_of_each_side_is_checked(world, tmp_path):
    results, files = world
    # tasks_rep2 without the replication keys (e.g. built with the default seed): error
    rep2 = write_task_set(tmp_path / REPLICATION_TASKS_DIR, prompt="another document")
    write_job(results / "run_rep2" / "phase12", grid("C3", F16, ["S1"]) + grid("C3", Q4, ["S1"]),
              rep2)
    manifest = tmp_path / REPLICATION_TASKS_DIR / MODEL["C3"] / "manifest.json"
    r = BY_ID(run(tmp_path))["gemma_q4_vs_f16_S1_rep2"]
    assert r["status"] == ERROR and r["p"] is None
    assert (f"task set mismatch: {manifest} was built with the default task set, "
            "run_rep2/phase12 C3 q4_0-q4_0 needs seed 20261209, doc_shift 1 in tasks_rep2 [A]"
            in r["detail"])
    assert r["side_b"]["detail"].endswith("C3 f16-f16 needs seed 20261209, doc_shift 1 in "
                                          "tasks_rep2")
    # another seed or doc_shift: error too
    for keys in ({**REP2_SET, "doc_shift": 2}, {"seed": REPLICATION_SEED}):
        manifest.write_text(json.dumps({**rep2[MODEL["C3"]], **keys}))
        r = BY_ID(run(tmp_path))["gemma_q4_vs_f16_S1_rep2"]
        assert r["status"] == ERROR and "task set mismatch" in r["detail"]
    manifest.write_text(json.dumps({**rep2[MODEL["C3"]], **REP2_SET}))
    assert BY_ID(run(tmp_path))["gemma_q4_vs_f16_S1_rep2"]["status"] == OK
    # the default folder must not hold a replication task set
    write_job(results / "run1" / "phase9", grid("C3", F16, ["S1"]), files)
    write_job(results / "run_post" / "phase10", grid("C3", Q8, ["S1"]), files)
    assert BY_ID(run(tmp_path))["gemma_q8_vs_f16_S1"]["status"] == OK
    default = tmp_path / "tasks" / MODEL["C3"] / "manifest.json"
    default.write_text(json.dumps({**files[MODEL["C3"]], **REP2_SET}))
    r = BY_ID(run(tmp_path))["gemma_q8_vs_f16_S1"]
    assert r["status"] == ERROR
    assert (f"task set mismatch: {default} was built with seed 20261209, doc_shift 1, "
            "run_post/phase10 C3 q8_0-q8_0 needs the default task set in tasks [A]"
            in r["detail"])


# ---------------------------------------------------------------- batch 3
def rep_keys(folder: str) -> dict:
    """The manifest keys of a replication task folder (config.REPLICATION_SETS)."""
    seed, shift = posthoc.REPLICATION_TASK_SETS[folder]
    return {"seed": seed, "doc_shift": shift}


REP_RUNS = {"tasks_rep2": ("run_rep2", "phase12"), "tasks_rep3": ("run_rep3", "phase19"),
            "tasks_rep4": ("run_rep4", "phase20")}


def write_rep_sets(base: Path) -> dict[str, dict]:
    """tasks_rep2, tasks_rep3, tasks_rep4 under base, each its own documents and manifest keys:
    folder -> files."""
    return {folder: write_task_set(base / folder, prompt=f"document of {folder}",
                                   manifest_keys=rep_keys(folder)) for folder in REP_RUNS}


def write_rep_job(results: Path, folder: str, files: dict, q4_wrong, f16_wrong,
                  **more_meta) -> None:
    run_id, job = REP_RUNS[folder]
    write_job(results / run_id / job, grid("C3", F16, ["S1"], wrong=f16_wrong)
              + grid("C3", Q4, ["S1"], wrong=q4_wrong), files, **more_meta)


def slot_sums(wrong_a, wrong_b) -> list[int]:
    """The 25 slot sums (slot order depth_idx, rep) of correct_a - correct_b over the lengths
    of one S1 comparison whose sides are wrong where wrong_a / wrong_b say."""
    return [sum(int(not wrong_a("S1", n, d, r)) - int(not wrong_b("S1", n, d, r))
                for n in LENGTHS) for d in range(len(DEPTHS)) for r in range(REPS)]


NEVER = lambda sc, n, d, r: False
# per task set: (q4 wrong, f16 wrong)
REP_WRONG = {
    "tasks_rep2": (lambda sc, n, d, r: n >= 65536 and d == 0, NEVER),             # b 0 c 15
    "tasks_rep3": (lambda sc, n, d, r: n == 2048 and r == 1,                        # b 1 c 5
                   lambda sc, n, d, r: n == 4096 and d == 4 and r == 0),
    "tasks_rep4": (NEVER, lambda sc, n, d, r: n == LENGTHS[-1] and d == 2),          # b 5 c 0
}


def test_task_set_check_knows_every_replication_set(world, tmp_path):
    results, files = world
    sets = write_rep_sets(tmp_path)
    for folder in ("tasks_rep3", "tasks_rep4"):
        write_rep_job(results, folder, sets[folder], NEVER, NEVER)
    rows = BY_ID(run(tmp_path)["batch3"])
    assert rows["gemma_q4_vs_f16_S1_rep3"]["status"] == OK
    assert rows["gemma_q4_vs_f16_S1_rep4"]["status"] == OK
    # tasks_rep3 built with the tasks_rep2 seed and doc_shift: its own are needed
    manifest = tmp_path / "tasks_rep3" / MODEL["C3"] / "manifest.json"
    manifest.write_text(json.dumps({**sets["tasks_rep3"][MODEL["C3"]], **rep_keys("tasks_rep2")}))
    r = BY_ID(run(tmp_path)["batch3"])["gemma_q4_vs_f16_S1_rep3"]
    assert r["status"] == ERROR
    assert (f"task set mismatch: {manifest} was built with seed 20261209, doc_shift 1, "
            "run_rep3/phase19 C3 q4_0-q4_0 needs seed 20261210, doc_shift 2 in tasks_rep3 [A]"
            in r["detail"])
    # ... or as the default task set (neither key)
    manifest.write_text(json.dumps(sets["tasks_rep3"][MODEL["C3"]]))
    r = BY_ID(run(tmp_path)["batch3"])["gemma_q4_vs_f16_S1_rep3"]
    assert r["status"] == ERROR and "was built with the default task set" in r["detail"]
    # the default folder must not hold tasks_rep4's set
    write_job(results / "run1" / "phase9", grid("C3", F16, ["S1"]), files)
    write_job(results / "run_post" / "phase10", grid("C3", Q8, ["S1"]), files)
    default = tmp_path / "tasks" / MODEL["C3"] / "manifest.json"
    default.write_text(json.dumps({**files[MODEL["C3"]], **rep_keys("tasks_rep4")}))
    r = BY_ID(run(tmp_path))["gemma_q8_vs_f16_S1"]
    assert r["status"] == ERROR and ("was built with seed 20261211, doc_shift 3, "
                                     "run_post/phase10 C3 q8_0-q8_0 needs the default task set"
                                     in r["detail"])


def test_pooled_comparison_sums_the_slots_of_each_set(world, tmp_path):
    results, _ = world
    sets = write_rep_sets(tmp_path)
    for folder, (q4_wrong, f16_wrong) in REP_WRONG.items():
        write_rep_job(results, folder, sets[folder], q4_wrong, f16_wrong)
    s = run(tmp_path)
    rows = BY_ID(s["batch3"])
    r = rows["gemma_q4_vs_f16_S1_rep_pooled"]
    assert (r["status"], r["detail"]) == (OK, None)
    # 75 slots: each set's 25 slot sums, the sets in the plan's order
    per_set = {folder: slot_sums(*REP_WRONG[folder]) for folder in REP_RUNS}
    d = [x for folder in REP_RUNS for x in per_set[folder]]
    assert len(d) == 75 and r["n_slots"] == 75
    assert r["p"] == pytest.approx(sign_flip_p(d))
    assert (r["diff_ci_low"], r["diff_ci_high"]) == pytest.approx(slot_bootstrap_ci(d, [8] * 75))
    # not the 25 slots of the three sets added up
    merged = [sum(per_set[f][i] for f in REP_RUNS) for i in range(25)]
    assert r["p"] != pytest.approx(sign_flip_p(merged))
    assert (r["n_pairs"], r["n_expected"], r["b"], r["c"]) == (600, 600, 6, 20)
    assert (r["rate_a"], r["rate_b"], r["diff"]) == pytest.approx((580 / 600, 594 / 600,
                                                                  -14 / 600))
    assert r["p_pairs_mcnemar"] == pytest.approx(mcnemar_exact(6, 20))
    assert r["paired_by"] == ["task_set", "length", "depth_idx", "rep"]
    assert r["slot_key"] == ["task_set", "depth_idx", "rep"]
    assert r["task_sets"] == ["tasks_rep2", "tasks_rep3", "tasks_rep4"]
    assert (r["n_dropped"], r["dropped_ctx_mismatch"], r["ctx_mismatch_lengths"]) == (0, 0, [])
    # each part is a comparison of its own: the same as the one-set comparisons
    parts = {p["task_set"]: p for p in r["parts"]}
    assert list(parts) == ["tasks_rep2", "tasks_rep3", "tasks_rep4"]
    for folder, one in (("tasks_rep2", BY_ID(s)["gemma_q4_vs_f16_S1_rep2"]),
                        ("tasks_rep3", rows["gemma_q4_vs_f16_S1_rep3"]),
                        ("tasks_rep4", rows["gemma_q4_vs_f16_S1_rep4"])):
        assert one["status"] == parts[folder]["status"] == OK
        assert parts[folder]["p"] == one["p"] == pytest.approx(sign_flip_p(per_set[folder]))
        assert (parts[folder]["b"], parts[folder]["c"], parts[folder]["n_pairs"]) == (
            one["b"], one["c"], 200)
        assert parts[folder]["side_a"] == one["side_a"]
    assert sum(p["b"] for p in parts.values()) == r["b"]
    assert r["side_a"]["n_trials"] == 600 and r["side_a"]["run_id"] == [
        "run_rep2", "run_rep3", "run_rep4"]
    assert r["side_a"]["rotation"] == "on" and r["side_b"]["tasks_dir"] == list(REP_RUNS)
    # batch 3 Holm: the pooled one and 4 not run (p = 1); the secondary ones not corrected
    assert s["batch3"]["holm"]["ids"] == [
        "gemma_q4_vs_f16_S1_rep_pooled", "gemma4b_q4_vs_f16_S1", "gemma4b_q4_vs_f16_S7",
        "llama3b_q4_vs_f16_S1", "llama3b_q4_vs_f16_S7"]
    assert r["holm_p"] == pytest.approx(min(1.0, 5 * r["p"]))
    assert "holm_p" not in rows["gemma_q4_vs_f16_S1_rep3"]
    # the tables of batch 3
    out = tmp_path / "out"
    with open(out / "comparisons_batch3.csv") as f:
        csv_rows = {row["id"]: row for row in csv.DictReader(f)}
    assert list(csv_rows) == [c.id for c in POSTHOC_BATCH3_COMPARISONS]
    pooled = csv_rows["gemma_q4_vs_f16_S1_rep_pooled"]
    assert (pooled["task_sets"], pooled["n_trials_a"], pooled["rotation_a"], pooled["n_slots"],
            pooled["b"], pooled["paired_by"]) == (
        "tasks_rep2+tasks_rep3+tasks_rep4", "600", "on", "75", "6",
        "task_set+length+depth_idx+rep")
    assert csv_rows["gemma4b_q4_vs_f16_S1"]["task_sets"] == "tasks"
    with open(out / "success_by_length_batch3.csv") as f:
        lengths = list(csv.DictReader(f))
    assert {(x["run_id"], x["job"]) for x in lengths} == set(REP_RUNS.values())
    assert len(lengths) == 3 * 2 * len(LENGTHS)
    # the console: batch 3 under its own heading
    lines = posthoc.report_lines(s, out)
    pooled_line = next(x for x in lines if x.startswith("  gemma_q4_vs_f16_S1_rep_pooled: "))
    assert pooled_line.startswith("  gemma_q4_vs_f16_S1_rep_pooled: ok, diff -0.023 [")
    assert pooled_line.endswith("; pooled over tasks_rep2+tasks_rep3+tasks_rep4, 75 slots")
    assert "pairs 600/600, b 6 c 20" in pooled_line


def test_pooled_comparison_not_run_while_a_set_is_missing(world, tmp_path):
    results, _ = world
    sets = write_rep_sets(tmp_path)
    for folder in ("tasks_rep2", "tasks_rep3"):
        write_rep_job(results, folder, sets[folder], *REP_WRONG[folder])
    s = run(tmp_path)
    r = BY_ID(s["batch3"])["gemma_q4_vs_f16_S1_rep_pooled"]
    assert (r["status"], r["detail"]) == (NOT_RUN, "tasks_rep4: run_rep4/phase20 not found "
                                                   "[A, B]")
    assert r["p"] is None and r["holm_p"] is None and r["n_slots"] is None
    assert [p["status"] for p in r["parts"]] == [OK, OK, NOT_RUN]
    assert (r["side_a"]["n_trials"], r["side_b"]["n_valid"]) == (400, 400)
    assert s["batch3"]["holm"]["ids_p_one"] == s["batch3"]["holm"]["ids"]
    assert s["batch3"]["interim"] is True
    assert s["batch3"]["interim_reasons"][0] == "gemma_q4_vs_f16_S1_rep_pooled not run"
    assert not posthoc.has_errors(s)
    with open(tmp_path / "out" / "comparisons_batch3.csv") as f:
        row = next(csv.DictReader(f))
    assert (row["status"], row["n_trials_a"], row["rotation_a"]) == (NOT_RUN, "400", "on/on/-")
    # an error in a part outranks a part not run
    manifest = tmp_path / "tasks_rep3" / MODEL["C3"] / "manifest.json"
    manifest.write_text(json.dumps(sets["tasks_rep3"][MODEL["C3"]]))
    s = run(tmp_path)
    r = BY_ID(s["batch3"])["gemma_q4_vs_f16_S1_rep_pooled"]
    assert r["status"] == ERROR and r["detail"].startswith("tasks_rep3: task set mismatch: ")
    assert posthoc.has_errors(s)
    # all three sets, one short of 5 pairs: ok, interim
    manifest.write_text(json.dumps({**sets["tasks_rep3"][MODEL["C3"]], **rep_keys("tasks_rep3")}))
    write_rep_job(results, "tasks_rep4", sets["tasks_rep4"], *REP_WRONG["tasks_rep4"])
    answers = results / "run_rep4" / "phase20" / f"answers_C3_{Q4}.jsonl"
    answers.write_text("\n".join(answers.read_text().splitlines()[5:]) + "\n")
    s = run(tmp_path)
    r = BY_ID(s["batch3"])["gemma_q4_vs_f16_S1_rep_pooled"]
    assert r["status"] == OK and (r["n_pairs"], r["n_expected"]) == (595, 600)
    assert r["n_slots"] == 75 and r["dropped_invalid_or_missing"] == 5
    assert "gemma_q4_vs_f16_S1_rep_pooled pairs 595/600" in s["batch3"]["interim_reasons"]


def test_pooled_comparison_needs_one_server_build_and_model_across_sets(world, tmp_path):
    # both sides of a part share one job folder, so a part checks no llama-server, build or
    # model; the pooled comparison checks them across the parts
    results, _ = world
    sets = write_rep_sets(tmp_path)
    same = {"llama_server_version": "version: 12342 (abc)",
            "build_options": {"GGML_CUDA": "ON"}, "model": {"file": "gemma.gguf", "bytes": 7}}
    for folder, (q4_wrong, f16_wrong) in REP_WRONG.items():
        write_rep_job(results, folder, sets[folder], q4_wrong, f16_wrong, **same)
    r = BY_ID(run(tmp_path)["batch3"])["gemma_q4_vs_f16_S1_rep_pooled"]
    assert (r["status"], r["detail"], r["n_slots"]) == (OK, None, 75)

    def change(folder: str, **meta) -> None:
        path = results / Path(*REP_RUNS[folder]) / "job_meta.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), **meta}))

    # tasks_rep4 built with other options: each part is ok, the pooled comparison is an error
    change("tasks_rep4", build_options={"GGML_CUDA": "OFF"})
    s = run(tmp_path)
    rows = BY_ID(s["batch3"])
    r = rows["gemma_q4_vs_f16_S1_rep_pooled"]
    assert r["status"] == ERROR
    assert r["detail"] == (
        'the task sets ran with a different build_options (build_options: tasks_rep2 '
        '(run_rep2/phase12) {"GGML_CUDA": "ON"} vs tasks_rep4 (run_rep4/phase20) '
        '{"GGML_CUDA": "OFF"}; job_meta.json; a pooled comparison needs one llama-server, '
        'build and model)')
    assert [p["status"] for p in r["parts"]] == [OK, OK, OK]
    assert rows["gemma_q4_vs_f16_S1_rep4"]["status"] == OK       # one set: nothing to compare
    # the parts' sides stay recorded, with what each ran with
    assert [p["side_a"]["build_options"] for p in r["parts"]] == [
        {"GGML_CUDA": "ON"}, {"GGML_CUDA": "ON"}, {"GGML_CUDA": "OFF"}]
    assert r["parts"][2]["p"] is not None and r["parts"][2]["side_b"]["model"] == same["model"]
    assert (r["p"], r["holm_p"], r["n_slots"]) == (None, None, None)
    assert "gemma_q4_vs_f16_S1_rep_pooled" in s["batch3"]["holm"]["ids_p_one"]
    assert posthoc.has_errors(s)
    # another model in tasks_rep3 as well: every key and set named
    change("tasks_rep3", model={"file": "other.gguf", "bytes": 8})
    r = BY_ID(run(tmp_path)["batch3"])["gemma_q4_vs_f16_S1_rep_pooled"]
    assert r["status"] == ERROR and r["detail"].startswith(
        'the task sets ran with a different model, build_options (model: tasks_rep2 '
        '(run_rep2/phase12) {"bytes": 7, "file": "gemma.gguf"} vs tasks_rep3 (run_rep3/phase19) '
        '{"bytes": 8, "file": "other.gguf"}; build_options: tasks_rep2 (run_rep2/phase12) '
        '{"GGML_CUDA": "ON"} vs tasks_rep4 (run_rep4/phase20) {"GGML_CUDA": "OFF"}; ')
    # all equal again: ok
    change("tasks_rep3", model=same["model"])
    change("tasks_rep4", build_options=same["build_options"])
    s = run(tmp_path)
    assert BY_ID(s["batch3"])["gemma_q4_vs_f16_S1_rep_pooled"]["status"] == OK
    assert not posthoc.has_errors(s)


def write_model_tasks(tasks_dir: Path, combo: str, scenarios=("S1", "S7")) -> dict:
    """Default-set task files of a batch-3 model (C4, C5): model -> files."""
    model = MODEL[combo]
    manifest = {}
    for sc in scenarios:
        answer, distractors = (S7_ANSWER, S7_DISTRACTORS) if sc == "S7" else (ANSWERS[sc], ())
        tasks = [Task(task_key(model, Scenario(sc), n, d, r), model, Scenario(sc), n, d, r,
                      "prompt", n, answer, distractors) for n, d, r in CELLS]
        manifest[f"{sc}.jsonl"] = write_tasks(tasks, tasks_dir / model / f"{sc}.jsonl")
    (tasks_dir / model / "manifest.json").write_text(json.dumps(manifest, sort_keys=True))
    return {model: manifest}


def test_batch_3_holm_is_a_family_of_its_own(world, tmp_path):
    results, files = world
    sets = write_rep_sets(tmp_path)
    for folder, (q4_wrong, f16_wrong) in REP_WRONG.items():
        write_rep_job(results, folder, sets[folder], q4_wrong, f16_wrong)
    c4 = write_model_tasks(tmp_path / "tasks", "C4", ("S1",))
    write_job(results / "run_post3" / "phase17",
              grid("C4", F16, ["S1"])
              + grid("C4", Q4, ["S1"], wrong=lambda sc, n, d, r: n >= 32768 and d < 2), c4)
    s = run(tmp_path)
    rows3 = BY_ID(s["batch3"])
    ids3 = s["batch3"]["holm"]["ids"]
    assert s["batch3"]["holm"]["n_tests"] == 5
    assert s["batch3"]["holm"]["ids_p_one"] == ids3[2:]
    expected = holm([rows3[i]["p"] for i in ids3[:2]] + [1.0] * 3)
    assert [rows3[i]["holm_p"] for i in ids3[:2]] == pytest.approx(expected[:2])
    assert all(rows3[i]["holm_below_alpha"] == (rows3[i]["holm_p"] < 0.05) for i in ids3[:2])
    c4_row = rows3["gemma4b_q4_vs_f16_S1"]
    assert (c4_row["status"], c4_row["n_pairs"], c4_row["c"], c4_row["task_sets"]) == (
        OK, 200, 40, ["tasks"])
    assert s["batch3"]["status_counts"] == {"ok": 4, "not run": 3, "error": 0}
    # batches 1-2 stay their own family of 9: the replication comparison of tasks_rep2 is
    # corrected with the 8 others (not run), not with batch 3
    rep2 = BY_ID(s)["gemma_q4_vs_f16_S1_rep2"]
    assert s["holm"]["ids"] == [c.id for c in POSTHOC_COMPARISONS if c.family == "primary"]
    assert rep2["holm_p"] == pytest.approx(holm([rep2["p"]] + [1.0] * 8)[0])
    assert s["status_counts"] == {"ok": 1, "not run": 10, "error": 0}
    lines = posthoc.report_lines(s, tmp_path / "out")
    assert any(x.startswith("post-hoc batch 3 (docs/posthoc_plan.md, 3차 사후 탐색 (2026-11-21); "
                            "exploratory, its own Holm family)") for x in lines)
    assert ("batch 3 interim: 3 of 5 primary comparisons not ok or short of pairs "
            "(gemma4b_q4_vs_f16_S7 not run; llama3b_q4_vs_f16_S1 not run; llama3b_q4_vs_f16_S7 "
            "not run); every batch-3 Holm p may change once they are complete") in lines


# the top-level keys of summary.json before batch 3 (Task 26-28), in their order
BATCH12_KEYS = ["created", "repo", "plan", "exploratory", "results_dir", "method", "parameters",
                "holm", "interim", "interim_reasons", "status_counts", "comparisons",
                "f16_rotation_check", "tables"]
BATCH12_ROW_KEYS = ["id", "family", "description", "cond_a", "cond_b", "side_a", "side_b",
                    "status", "detail", *posthoc.TEST_FIELDS]


def test_batch_1_2_outputs_do_not_change_with_batch_3(world, tmp_path):
    results, files = world
    sets = write_rep_sets(tmp_path)
    write_job(results / "run1" / "phase9",
              grid("C3", F16, ["S1"], wrong=lambda sc, n, d, r: n == 2048 and d == 0), files)
    write_job(results / "run_post" / "phase10",
              grid("C3", Q8, ["S1"], wrong=lambda sc, n, d, r: n >= 65536 and d < 2), files)
    write_rep_job(results, "tasks_rep2", sets["tasks_rep2"], *REP_WRONG["tasks_rep2"])
    before = analyze_posthoc(results, tmp_path / "before", base_dir=tmp_path)
    # batch 3 runs and memory curves appear
    for folder in ("tasks_rep3", "tasks_rep4"):
        write_rep_job(results, folder, sets[folder], *REP_WRONG[folder])
    c4 = write_model_tasks(tmp_path / "tasks", "C4", ("S1",))
    write_job(results / "run_post3" / "phase17", grid("C4", F16, ["S1"]) + grid("C4", Q4, ["S1"]),
              c4)
    write_memory(results / "run_post3", "C4", [mem_point("C4", F16, c, 5000 + c // 8)
                                               for c in (4096, 67584)])
    after = analyze_posthoc(results, tmp_path / "after", base_dir=tmp_path)
    assert BY_ID(after["batch3"])["gemma_q4_vs_f16_S1_rep_pooled"]["status"] == OK
    assert after["memory_curves"]["fit_lengths"]
    # the batch 1-2 keys, in order, then only the new ones (batches 4, 5 and 6 last)
    assert list(after) == BATCH12_KEYS + ["batch3", "memory_curves", "batch4", "batch5",
                                          "batch6"]
    for key in BATCH12_KEYS:
        if key != "created":
            assert after[key] == before[key], key
    for row in after["comparisons"]:
        extra = ["holm_p", "holm_below_alpha"] if row["family"] == "primary" else []
        assert list(row) == BATCH12_ROW_KEYS + extra + ["source", "exploratory"]
    assert after["tables"] == {"comparisons": "comparisons.csv",
                               "success_by_length": "success_by_length.csv"}
    for name in ("comparisons.csv", "success_by_length.csv"):
        assert (tmp_path / "before" / name).read_bytes() == (tmp_path / "after" / name).read_bytes()
    with open(tmp_path / "after" / "comparisons.csv") as f:
        assert next(csv.reader(f)) == list(posthoc.COMPARISON_COLS)
    # without batch 3 the batch 1-2 summary is the same too
    alone = analyze_posthoc(results, tmp_path / "alone", base_dir=tmp_path, batch3=())
    assert {k: alone[k] for k in BATCH12_KEYS[1:]} == {k: after[k] for k in BATCH12_KEYS[1:]}
    assert alone["batch3"]["comparisons"] == [] and alone["batch3"]["holm"]["n_tests"] == 0


# ---------------------------------------------------------------- post-hoc memory curves
def mem_point(combo, kv, ctx, used, kv_mib=4096.0, status="ok", long_status="ok") -> dict:
    """A memory point (as memory/<combo>.jsonl holds it) using `used` MiB at the peak of its
    long request (tests/test_analysis.py: mp)."""
    if status != "ok":
        return asdict(MemPoint(combo, kv, ctx, 500, 500, kv_mib, 0.0, status, 0.0, None))
    return asdict(MemPoint(combo, kv, ctx, 500, 500 + used // 2, kv_mib, 0.0, status, 0.0, None,
                           peak_mib=500 + used, long_status=long_status,
                           long_tokens=ctx - 2048, long_seconds=1.0))


def write_memory(run_dir: Path, combo: str, points: list[dict]) -> None:
    (run_dir / "memory").mkdir(parents=True, exist_ok=True)
    (run_dir / "memory" / f"{combo}.jsonl").write_text(
        "".join(json.dumps(p) + "\n" for p in points))


MEASURED_CTXS = (4096, 6144, 10240, 18432, 34816, 67584)


def test_fit_lengths_of_post_hoc_memory_curves(world, tmp_path):
    results, _ = world
    s = run(tmp_path)
    assert s["memory_curves"]["runs"] == [] and s["memory_curves"]["fit_lengths"] == []
    assert s["memory_curves"]["run_ids"] == ["run_post", "run_rot", "run_rep2", "run_rep3",
                                             "run_rep4", "run_post3"]          # not run1
    assert any(x.startswith("post-hoc memory curves: none (memory/<combo>.jsonl under run_post, ")
               for x in posthoc.report_lines(s, tmp_path))
    # C4: f16-f16 5000 + 0.125 MiB/token measured up to 67584 (100352 and 131072 did not
    # start), q4_0-q4_0 4000 + 1/32 MiB/token up to 131072; C5: f16-f16 at one ctx only (no
    # line), q4_0-q4_0 with a kv_mismatch point (left out, as analyze does)
    c4 = ([mem_point("C4", F16, c, 5000 + c // 8) for c in MEASURED_CTXS]
          + [mem_point("C4", F16, c, 0, status="oom") for c in (100352, 131072)]
          + [mem_point("C4", Q4, c, 4000 + c // 32, kv_mib=1152.0)
             for c in (*MEASURED_CTXS, 100352, 131072)])
    write_memory(results / "run_post3", "C4", c4)
    write_memory(results / "run_post3", "C5", [
        mem_point("C5", F16, 34816, 9000), mem_point("C5", Q4, 34816, 6000),
        mem_point("C5", Q4, 67584, 7000, status="kv_mismatch")])
    s = run(tmp_path)
    mem = s["memory_curves"]
    assert [(r["run_id"], r["status"], r["conditions"]) for r in mem["runs"]] == [
        ("run_post3", OK, ["C4 f16-f16", "C4 q4_0-q4_0", "C5 f16-f16"])]
    fits = {(f["combo"], f["kv"], f["gpu_gib"]): f for f in mem["fit_lengths"]}
    assert len(fits) == 6 and {f["reserve_gib"] for f in fits.values()} == {1.0}
    assert [(fits[("C4", F16, g)]["ctx"], fits[("C4", F16, g)]["doc_length"],
             fits[("C4", F16, g)]["extrapolated"]) for g in (8, 12, 16)] == [
        (16384, 14336, False), (49152, 47104, False), (81920, 79872, True)]
    assert [(fits[("C4", Q4, g)]["doc_length"], fits[("C4", Q4, g)]["extrapolated"])
            for g in (8, 12, 16)] == [(99328, False), (129024, False), (129024, False)]
    assert all(f["run_id"] == "run_post3" and f["source"] == "computed" for f in fits.values())
    # the rows of the registered analysis (analysis._memory_sections), at the 1 GiB reserve
    registered = [f for f in _memory_sections([MemPoint(**p) for p in c4], {}, {})["fit_lengths"]
                  if f["reserve_gib"] == 1.0]
    assert [{k: v for k, v in f.items() if k != "run_id"} for f in mem["fit_lengths"]] == (
        posthoc._jsonable(registered))
    assert [(u["combo"], u["kv"]) for u in mem["fit_unavailable"]] == [("C5", F16)]
    assert [(m["combo"], m["kv"], m["run_id"]) for m in mem["kv_mismatch"]] == [
        ("C5", Q4, "run_post3")]
    lines = posthoc.report_lines(s, tmp_path / "out")
    assert ("  run_post3 C4 f16-f16: 8 GiB 14336, 12 GiB 47104, 16 GiB 79872 (외삽 / "
            "extrapolated)") in lines
    assert "  run_post3 C4 q4_0-q4_0: 8 GiB 99328, 12 GiB 129024, 16 GiB 129024" in lines
    assert any(x.startswith("  run_post3 C5 f16-f16: no fit (a line needs points at two or "
                            "more ctx") for x in lines)
    assert "  run_post3 C5 q4_0-q4_0: left out (kv_mismatch)" in lines
    saved = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert saved["memory_curves"]["fit_lengths"][0]["doc_length"] == 14336
    assert not posthoc.has_errors(s)
    # a memory file that cannot be read: an error (exit 1), the other runs still fitted
    (results / "run_rep3" / "memory").mkdir(parents=True)
    (results / "run_rep3" / "memory" / "C3.jsonl").write_text("{not json\n{}\n")
    s = run(tmp_path)
    runs = {r["run_id"]: r for r in s["memory_curves"]["runs"]}
    assert runs["run_rep3"]["status"] == ERROR and "unreadable JSON on line 1" in (
        runs["run_rep3"]["detail"])
    assert runs["run_post3"]["status"] == OK and len(s["memory_curves"]["fit_lengths"]) == 6
    assert posthoc.has_errors(s)


def test_kv_mismatch_status_line_drops_the_memory_curve(world, tmp_path):
    # as analysis.load_memory_points: a kv_mismatch status line of an experiment job in the
    # same run drops that condition's curve
    results, _ = world
    write_memory(results / "run_post3", "C4", [mem_point("C4", Q4, c, 4000 + c // 32)
                                               for c in MEASURED_CTXS])
    (results / "run_post3" / "phase17").mkdir(parents=True)
    (results / "run_post3" / "phase17" / "status.jsonl").write_text(json.dumps(
        {"phase": 17, "combo": "C4", "kv": Q4, "status": "kv_mismatch"}) + "\n")
    mem = posthoc.memory_curves(results, ["run_post3"])
    assert mem["fit_lengths"] == [] and mem["runs"][0]["conditions"] == []
    assert mem["kv_mismatch"][0]["evidence"] == ["status line"]


def test_kv_mismatch_side_is_an_error_not_not_run(world, tmp_path):
    results, files = world
    write_job(results / "run1" / "phase9", grid("C3", F16, ["S1"]), files)
    write_job(results / "run_post" / "phase10", grid("C3", Q8, ["S1"]), files)
    assert BY_ID(run(tmp_path))["gemma_q8_vs_f16_S1"]["status"] == OK
    line = {"phase": 10, "combo": "C3", "kv": Q8, "status": "kv_mismatch",
            "detail": "requested K/V q8_0-q8_0, log shows K=f16"}
    (results / "run_post" / "phase10" / "status.jsonl").write_text(json.dumps(line) + "\n")
    s = run(tmp_path)
    r = BY_ID(s)["gemma_q8_vs_f16_S1"]
    # load_all leaves the condition out (no trial left), but it ran: an error, not "not run"
    assert (r["status"], r["side_a"]["n_trials"]) == (ERROR, 0)
    assert r["detail"] == ("kv_mismatch: C3 q8_0-q8_0 of run_post/phase10 is excluded (a "
                           "kv_mismatch status line; 200 records left out; requested K/V "
                           "q8_0-q8_0, log shows K=f16) [A]")
    assert posthoc.has_errors(s)


def test_sides_from_different_job_folders_need_the_same_server_build_and_model(world, tmp_path):
    results, files = world
    same = {"llama_server_version": "version: 12342 (abc)\nbuilt with GNU 13.3.0",
            "build_options": {"GGML_CUDA": "ON"}, "model": {"file": "gemma.gguf", "bytes": 7}}
    write_job(results / "run1" / "phase9", grid("C3", F16, ["S1"]), files, **same)
    write_job(results / "run_post" / "phase10", grid("C3", Q8, ["S1"]), files, **same)
    write_job(results / "run_post" / "phase11",
              grid("C3", KONLY, ["S1"]) + grid("C3", VONLY, ["S1"]), files,
              **{**same, "build_options": {"GGML_CUDA": "OFF"},
                 "model": {"file": "other.gguf", "bytes": 8}})
    rows = BY_ID(run(tmp_path))
    assert rows["gemma_q8_vs_f16_S1"]["status"] == OK
    r = rows["gemma_konly_vs_f16_S1"]
    assert r["status"] == ERROR
    assert r["detail"] == (
        'run_post/phase11 and run1/phase9 ran with a different build_options, model '
        '(build_options: {"GGML_CUDA": "OFF"} vs {"GGML_CUDA": "ON"}; model: {"bytes": 8, '
        '"file": "other.gguf"} vs {"bytes": 7, "file": "gemma.gguf"}; job_meta.json)')
    # one job folder: nothing to compare
    assert rows["gemma_konly_vs_vonly_S1"]["status"] == OK
    # recorded per side in summary.json
    assert r["side_a"]["model"] == {"file": "other.gguf", "bytes": 8}
    assert (r["side_b"]["llama_server_version"], r["side_b"]["build_options"]) == (
        same["llama_server_version"], same["build_options"])
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary["comparisons"][0]["side_a"]["llama_server_version"] == (
        same["llama_server_version"])
    # another llama-server version
    (results / "run_post" / "phase10" / "job_meta.json").write_text(json.dumps(
        {**json.loads((results / "run_post" / "phase10" / "job_meta.json").read_text()),
         "llama_server_version": "version: 99999 (def)"}))
    r = BY_ID(run(tmp_path))["gemma_q8_vs_f16_S1"]
    assert r["status"] == ERROR and r["detail"].startswith(
        'run_post/phase10 and run1/phase9 ran with a different llama_server_version '
        '(llama_server_version: "version: 99999 (def)" vs "version: 12342 (abc)\\nbuilt with')


def test_task_sha_from_job_meta_else_manifest(world, tmp_path):
    results, files = world
    reader = posthoc._Reader(results, tmp_path)
    side = POSTHOC_COMPARISONS[0].b
    sha = files[MODEL["C3"]]["S1.jsonl"]
    in_meta = posthoc._SideData(OK, meta={"tasks": {"model_id": MODEL["C3"],
                                                    "files": {"S1.jsonl": "f" * 64}}})
    assert reader.task_sha(side, in_meta, "S1") == "f" * 64
    no_entry = posthoc._SideData(OK, meta={"tasks": {"model_id": MODEL["C3"], "files": {}}})
    assert reader.task_sha(side, no_entry, "S1") == sha
    # an unreadable manifest: AnalysisError (not a traceback)
    (tmp_path / "tasks" / MODEL["C3"] / "manifest.json").write_text("{not json")
    with pytest.raises(AnalysisError, match="manifest.json cannot be read as JSON"):
        posthoc._Reader(results, tmp_path).task_sha(side, no_entry, "S1")


def test_unreadable_manifest_is_an_error_status(world, tmp_path, monkeypatch):
    results, files = world
    write_job(results / "run1" / "phase9", grid("C3", F16, ["S1"]), files)
    write_job(results / "run_post" / "phase10", grid("C3", Q8, ["S1"]), files)
    # the task-file check of two runs reads the manifest when job_meta.json has no sha256
    def unreadable(self, side, data, scenario):
        raise AnalysisError("tasks/x/manifest.json cannot be read as JSON: ...")
    with monkeypatch.context() as m:
        m.setattr(posthoc._Reader, "task_sha", unreadable)
        r = BY_ID(run(tmp_path))["gemma_q8_vs_f16_S1"]
    assert (r["status"], r["detail"]) == (ERROR, "tasks/x/manifest.json cannot be read as "
                                                 "JSON: ...")
    # loading a run reads the manifests first: an error status there too
    (tmp_path / "tasks" / MODEL["C3"] / "manifest.json").write_text("{not json")
    r = BY_ID(run(tmp_path))["gemma_q8_vs_f16_S1"]
    assert r["status"] == ERROR and "is not valid JSON" in r["detail"]


# ---------------------------------------------------------------- not run, Holm
def test_not_run_with_trial_counts(world, tmp_path):
    results, files = world
    s = run(tmp_path)          # no results at all
    assert {r["status"] for r in s["comparisons"]} == {NOT_RUN}
    assert s["status_counts"] == {"ok": 0, "not run": 11, "error": 0}
    assert s["holm"]["n_tests"] == 9 and s["holm"]["ids_p_one"] == s["holm"]["ids"]
    assert s["interim"] is True and not posthoc.has_errors(s)
    assert BY_ID(s)["gemma_konly_vs_vonly_S1"]["detail"] == "run_post/phase11 not found [A, B]"
    write_job(results / "run1" / "phase9", grid("C3", F16, ["S1"]), files)
    rows = BY_ID(run(tmp_path))
    r = rows["gemma_q8_vs_f16_S1"]
    assert (r["status"], r["detail"]) == (NOT_RUN, "run_post/phase10 not found [A]")
    assert (r["side_a"]["n_trials"], r["side_b"]["n_trials"], r["side_b"]["n_valid"]) == (0, 200, 200)
    assert r["holm_p"] is None
    # the folder exists, the condition has no trial in it
    r = rows["gemma_q4_rotoff_vs_roton_S1"]
    assert r["status"] == NOT_RUN
    assert "no trial of C3 q4_0-q4_0 S1 in run1/phase9 [B]" in r["detail"]
    # a folder holding only its lock file has not started
    (results / "run_post" / "phase10").mkdir(parents=True)
    (results / "run_post" / "phase10" / ".lock").touch()
    r = BY_ID(run(tmp_path))["gemma_q8_vs_f16_S1"]
    assert (r["status"], r["detail"]) == (NOT_RUN, "run_post/phase10 has not started "
                                                   "(no job_meta.json) [A]")


def test_holm_over_the_primary_comparisons_that_ran(world, tmp_path):
    results, files = world
    long = lambda depths: (lambda sc, n, d, r: n >= 32768 and d < depths)
    write_job(results / "run1" / "phase9",
              grid("C3", F16, ["S1"]) + grid("C3", Q4, ["S1"], wrong=long(1)), files)
    write_job(results / "run_post" / "phase10", grid("C3", Q8, ["S1"], wrong=long(1)), files)
    write_job(results / "run_post" / "phase11",
              grid("C3", KONLY, ["S1"], wrong=long(3)) + grid("C3", VONLY, ["S1"], wrong=long(2)),
              files)
    write_job(results / "run_rot" / "phase14", grid("C3", Q4, ["S1"], wrong=long(4)), files,
              env=ROT_OFF)
    s = run(tmp_path)
    rows = BY_ID(s)
    primary_ok = ["gemma_q8_vs_f16_S1", "gemma_konly_vs_f16_S1", "gemma_vonly_vs_f16_S1",
                  "gemma_konly_vs_vonly_S1", "gemma_q4_rotoff_vs_f16_S1"]
    primary = [c.id for c in POSTHOC_COMPARISONS if c.family == "primary"]
    not_ok = [i for i in primary if i not in primary_ok]
    assert len(primary) == 9 and len(not_ok) == 4
    assert [rows[i]["status"] for i in primary_ok] == [OK] * 5
    # the family is all 9: the 4 not run count as p = 1, so it never shrinks
    assert s["holm"]["ids"] == primary and s["holm"]["n_tests"] == 9
    assert s["holm"]["ids_p_one"] == not_ok
    expected = holm([rows[i]["p"] if i in primary_ok else 1.0 for i in primary])
    assert [rows[i]["holm_p"] for i in primary_ok] == pytest.approx(
        [p for i, p in zip(primary, expected) if i in primary_ok])
    assert ([rows[i]["holm_p"] for i in primary_ok]
            != pytest.approx(holm([rows[i]["p"] for i in primary_ok])))   # not over 5 only
    assert all(rows[i]["holm_below_alpha"] == (rows[i]["holm_p"] < 0.05) for i in primary_ok)
    assert all(rows[i]["holm_p"] is None and rows[i]["holm_below_alpha"] is None
               for i in not_ok)                                  # primary, not run: no holm_p
    secondary = rows["gemma_q4_rotoff_vs_roton_S1"]
    assert secondary["status"] == OK and "holm_p" not in secondary
    assert s["interim"] is True
    assert s["interim_reasons"] == [f"{i} not run" for i in not_ok]
    with open(tmp_path / "out" / "comparisons.csv") as f:
        assert {row["id"]: row["holm_p"] for row in csv.DictReader(f)}[secondary["id"]] == ""


def test_interim_until_every_primary_is_complete(world, tmp_path):
    results, files = world
    write_job(results / "run1" / "phase9", grid("C3", F16, ["S1"]), files)
    write_job(results / "run_post" / "phase10",
              grid("C3", Q8, ["S1"], wrong=lambda sc, n, d, r: n >= 65536 and d < 2), files)
    family = tuple(c for c in POSTHOC_COMPARISONS
                   if c.id in ("gemma_q8_vs_f16_S1", "gemma_q4_rotoff_vs_roton_S1"))
    s = run(tmp_path, family)
    assert s["holm"]["ids"] == ["gemma_q8_vs_f16_S1"] and s["holm"]["ids_p_one"] == []
    r = BY_ID(s)["gemma_q8_vs_f16_S1"]
    assert r["status"] == OK and r["holm_p"] == pytest.approx(r["p"])
    # the secondary one is not run: not interim (only the primary ones count)
    assert BY_ID(s)["gemma_q4_rotoff_vs_roton_S1"]["status"] == NOT_RUN
    assert (s["interim"], s["interim_reasons"]) == (False, [])
    assert not any(line.startswith("interim") for line in posthoc.report_lines(s, tmp_path))
    # ok but short of pairs (5 trials of A missing): interim
    answers = results / "run_post" / "phase10" / f"answers_C3_{Q8}.jsonl"
    lines = answers.read_text().splitlines()
    answers.write_text("\n".join(lines[5:]) + "\n")
    s = run(tmp_path, family)
    r = BY_ID(s)["gemma_q8_vs_f16_S1"]
    assert r["status"] == OK and (r["n_pairs"], r["n_expected"]) == (195, 200)
    assert (s["interim"], s["interim_reasons"]) == (True, ["gemma_q8_vs_f16_S1 pairs 195/200"])
    assert json.loads((tmp_path / "out" / "summary.json").read_text())["interim"] is True
    assert ("interim: 1 of 1 primary comparisons not ok or short of pairs (gemma_q8_vs_f16_S1 "
            "pairs 195/200); every Holm p may change once they are complete"
            in posthoc.report_lines(s, tmp_path))


# ---------------------------------------------------------------- f16 and rotation
def write_dry_run(folder: Path, outputs: dict[tuple, str | None], env=None,
                  **more_meta) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "job_meta.json").write_text(json.dumps({"env_vars": dict(env or {}),
                                                      **more_meta}))
    with open(folder / "answers_C1_f16-f16.jsonl", "w") as f:
        for (sc, n), out in outputs.items():
            f.write(json.dumps({"trial": trial_key("C1", F16, Scenario(sc), n, 2, 0),
                                "output": out, "valid": out is not None}) + "\n")


def test_f16_rotation_check_counts_identical_outputs(tmp_path):
    results = tmp_path / "results"
    assert f16_rotation_check(results)["status"] == NOT_RUN
    on = {("S1", 2048): "a", ("S2", 2048): "b", ("S3", 2048): "c", ("S1", 8192): "d",
          ("S2", 8192): None, ("S3", 8192): "f"}                # S2 8192: request failed
    off = {**on, ("S2", 8192): "e", ("S3", 8192): "F"}          # one output differs
    write_dry_run(results / "run1" / "dry_run", on)
    assert f16_rotation_check(results)["status"] == NOT_RUN     # run_rot/dry_run missing
    write_dry_run(results / "run_rot" / "dry_run", off, env=ROT_OFF)
    c = f16_rotation_check(results)
    assert (c["status"], c["n_compared"], c["n_same"]) == (OK, 5, 4)
    assert c["differing_trials"] == ["C1|f16-f16|S3|8192|2|0"]
    assert (c["n_only_rotation_off"], c["n_only_rotation_on"]) == (1, 0)
    assert c["rotation"] == {"run_rot": "off", "run1": "on"}
    # run_rot's dry run with rotation on checks nothing
    write_dry_run(results / "run_rot" / "dry_run", off)
    c = f16_rotation_check(results)
    assert c["status"] == "error" and c["detail"].startswith("rotation mismatch: run_rot/dry_run")


def test_f16_rotation_check_needs_started_dry_runs_of_one_server_and_gpu(tmp_path):
    results = tmp_path / "results"
    v100 = {"llama_server_version": "version: 12342 (abc)", "gpu_names": ["V100", "V100"]}
    outputs = {("S1", 2048): "a", ("S2", 2048): "b"}
    write_dry_run(results / "run1" / "dry_run", outputs, **v100)
    # run_rot/dry_run holding only its lock file (the dry run stopped before starting): not
    # run, not a rotation mismatch
    rot = results / "run_rot" / "dry_run"
    rot.mkdir(parents=True)
    (rot / ".lock").touch()
    c = f16_rotation_check(results)
    assert (c["status"], c["detail"]) == (NOT_RUN, f"{rot} has not started (no job_meta.json)")
    # another llama-server, or another GPU model: the outputs are not comparable
    write_dry_run(rot, outputs, env=ROT_OFF, **{**v100, "llama_server_version": "version: 2"})
    c = f16_rotation_check(results)
    assert c["status"] == ERROR and c["detail"] == (
        'the two dry runs ran with a different llama_server_version (llama_server_version: '
        'run_rot "version: 2" vs run1 "version: 12342 (abc)"): their outputs are not comparable')
    assert c["llama_server_version"] == {"run_rot": "version: 2", "run1": "version: 12342 (abc)"}
    write_dry_run(rot, outputs, env=ROT_OFF, **{**v100, "gpu_names": ["A100", "A100"]})
    c = f16_rotation_check(results)
    assert c["status"] == ERROR and c["detail"].startswith(
        "the two dry runs ran with a different gpu_names (gpu_names: run_rot")
    write_dry_run(rot, outputs, env=ROT_OFF, **v100)
    c = f16_rotation_check(results)
    assert (c["status"], c["n_compared"], c["n_same"]) == (OK, 2, 2)
    assert c["gpu_names"] == {"run_rot": ["V100", "V100"], "run1": ["V100", "V100"]}


# ---------------------------------------------------------------- runbook step 14
BATCH_2 = "\n### 2차 (S7, 단계 15·16)"


def _runbook_step_14() -> tuple[str, str]:
    """(batch 1, batch 2) of runbook step 14."""
    runbook = (ROOT / "docs" / "runbook.md").read_text(encoding="utf-8")
    step = runbook.split("\n## 14단계: 사후 탐색 (docs/posthoc_plan.md)", 1)[1].split("\n## ", 1)[0]
    assert step.count(BATCH_2) == 1
    first, second = step.split(BATCH_2)
    return first, second


def test_runbook_step_14():
    step = _runbook_step_14()[0]
    for needed in (
            "gen-tasks --model-id gemma3-12b-q4km --scenarios S1 --seed 20261209 --doc-shift 1 "
            "--tasks-dir tasks_rep2 --gpus 0,1",
            "run --phases 11,10 --gpus 0,1 --port 8090 --run-id run_post 2>&1 | tee -ai "
            "results/console_post_A.log",
            "dry-run --gpus 2,3 --port 8091 --run-id run_rot",
            "run --phases 13,14 --gpus 2,3 --port 8091 --run-id run_rot 2>&1 | tee -ai "
            "results/console_rot_B.log",
            "run --phases 12 --gpus 2,3 --port 8091 --run-id run_rep2 --tasks-dir tasks_rep2 "
            "2>&1 | tee -ai results/console_rep2_B.log",
            "bundle --run-id run_post", "bundle --run-id run_rot", "bundle --run-id run_rep2",
            'echo "rot=${LLAMA_ATTN_ROT_DISABLE:-unset}"'):
        assert needed in step, needed
    # the home value of tasks_rep2 (gemma3-12b-q4km S1, seed 20261209, doc_shift 1, built at
    # home with the real tokenizer), the only hash of the step
    assert "| `gemma3-12b-q4km` | `tasks_rep2` | S1 | `6584267ac372b6b9` |" in step
    assert re.findall(r"`[0-9a-f]{16}`", step) == ["`6584267ac372b6b9`"] and "<집 값>" not in step
    # home already has tasks_rep2: no home gen-tasks command (the step's only one is the
    # server's, on --gpus 0,1)
    assert [line for line in step.splitlines() if "gen-tasks --" in line] == [
        "$ python -m memcliff gen-tasks --model-id gemma3-12b-q4km --scenarios S1 --seed "
        "20261209 --doc-shift 1 --tasks-dir tasks_rep2 --gpus 0,1"]
    assert "같은 `gen-tasks` 명령으로 다시 만든다" not in step and "집에 이미 있다" in step
    # window B: rotation off for its dry run and phases 13-14 (after the server log shows it
    # off), on again before phase 12
    check = ('$ grep -h "attention rotation force disabled" '
             "results/run_rot/dry_run/server_logs/*.log | head -2")
    assert check in step.splitlines()
    assert "attention rotation force disabled (LLAMA_ATTN_ROT_DISABLE)" in step
    marks = ("export LLAMA_ATTN_ROT_DISABLE=1", "dry-run --gpus 2,3", check,
             "--run-id run_rot 2>&1", "unset LLAMA_ATTN_ROT_DISABLE",
             "--run-id run_rep2 --tasks-dir")
    assert [step.index(m) for m in marks] == sorted(step.index(m) for m in marks)
    assert "bundle --run-id run_rep2 --tasks-dir" not in step
    cli_source = (ROOT / "memcliff" / "cli.py").read_text(encoding="utf-8")
    for quoted in ("is a post-hoc phase (docs/posthoc_plan.md): run it under its own ",
                   "use another --tasks-dir", "tasks, sha256 ",
                   " runs on the replication task set (seed ",
                   " runs on the default task set, but ", ": pass --tasks-dir ",
                   ": use the default --tasks-dir "):
        assert quoted in step and quoted in cli_source, quoted


def test_runbook_step_14_batch_2():
    step = _runbook_step_14()[1]
    commands = [line[len("$ python -m memcliff "):].split(" 2>&1")[0]
                for line in step.splitlines() if line.startswith("$ python -m memcliff ")]
    assert commands == [
        "gen-tasks --model-id llama31-8b-q4km --scenarios S7 --gpus 0,1",
        "gen-tasks --model-id gemma3-12b-q4km --scenarios S7 --gpus 0,1",
        "run --phases 16 --gpus 0,1 --port 8090 --run-id run_post",
        "run --phases 15 --gpus 2,3 --port 8091 --run-id run_post",
        "bundle --run-id run_post"]
    # each command parses with the real options
    parsed = [cli._parser().parse_args(shlex.split(c)) for c in commands]
    for args, model in zip(parsed[:2], ("llama31-8b-q4km", "gemma3-12b-q4km")):
        assert (args.command, args.model_id, args.scenarios, args.gpus) == (
            "gen-tasks", model, cli._scenario_list("S7"), cli._gpu_list("0,1"))
        assert (args.tasks_dir, args.seed, args.doc_shift, args.force) == (
            "tasks", SEED, 0, False)
    for args, phase, gpus, port in ((parsed[2], 16, "0,1", 8090), (parsed[3], 15, "2,3", 8091)):
        assert (args.command, args.phases, args.gpus, args.port, args.run_id, args.tasks_dir) == (
            "run", cli._phase_list(str(phase)), cli._gpu_list(gpus), port, "run_post", "tasks")
    assert (parsed[4].command, parsed[4].run_id, parsed[4].tasks_dir) == (
        "bundle", "run_post", "tasks")
    # phase 16 is Gemma (C3), 15 Llama (C1), both S7 with f16-f16 and q4_0-q4_0
    phases = {p.number: p for p in PHASES}
    assert (phases[15].combo_id, phases[16].combo_id) == ("C1", "C3")
    assert phases[15].scenarios == phases[16].scenarios == (Scenario.S7,)
    # window A runs Gemma (phase 16), window B Llama (phase 15), times from the brief
    window_a = step.split("**창 A**", 1)[1].split("**창 B**", 1)[0]
    window_b = step.split("**창 B**", 1)[1].split("**두 창이 모두 끝나면", 1)[0]
    assert "Gemma, 약 6.6시간" in window_a and "run --phases 16 " in window_a
    assert "Llama, 약 2.8시간" in window_b and "run --phases 15 " in window_b
    # rotation on in both windows, checked with echo in each
    rot = '$ echo "rot=${LLAMA_ATTN_ROT_DISABLE:-unset}"     # rot=unset 이어야 한다'
    assert rot in window_a.splitlines() and rot in window_b.splitlines()
    assert "export LLAMA_ATTN_ROT_DISABLE" not in step
    for window in (window_a, window_b):
        assert window.index(rot) < window.index("$ python -m memcliff run")
    # order: pull, pytest, the two gen-tasks, then the windows, then bundle
    marks = ("$ git pull", "$ python -m pytest -q", "gen-tasks --model-id llama31",
             "gen-tasks --model-id gemma3", "**창 A**", "**창 B**", "bundle --run-id run_post")
    assert [step.index(m) for m in marks] == sorted(step.index(m) for m in marks)
    # the home values: S7 task sha256 from home gen-tasks with the real tokenizers
    assert "| `llama31-8b-q4km` | `tasks` | S7 | `4a4bf8a99b3d19fb` |" in step
    assert "| `gemma3-12b-q4km` | `tasks` | S7 | `f132c9e4109d863b` |" in step
    assert sorted(re.findall(r"`([0-9a-f]{16})`", step)) == [
        "4a4bf8a99b3d19fb", "f132c9e4109d863b"]
    assert "<집 값" not in step
    # the batch-2 bundle goes to its own home folder, not over the batch-1 file
    home = step.split("집 Windows PowerShell에서", 1)[1]
    lines = [ln for ln in home.splitlines() if ln.startswith("PS> ")]
    assert lines == [
        r"PS> mkdir E:\memcliff-results\batch2 -Force",
        r"PS> cd E:\memcliff-results\batch2",
        "PS> scp cpsgpu:~/memory-cliff/memcliff_run_post.tar.gz .",
        "PS> Get-FileHash memcliff_run_post.tar.gz -Algorithm SHA256"]
    # notes: one line at a time; gen-tasks never without --scenarios, never on tasks_rep2;
    # gen-tasks only while no run starts or resumes (manifest.json is rewritten in place)
    assert "**명령은 한 줄씩 붙여 넣는다**" in step
    assert "`gen-tasks`는 `--scenarios` 없이 돌리지 않는다" in step
    assert "`tasks_rep2`(`--tasks-dir tasks_rep2`)에는 2차에서 절대 돌리지 않는다" in step
    assert "어떤 `run`도 돌거나 이어지고 있지 않을 때" in step
    assert "`manifest.json`은 그 자리에서 다시 쓰이므로" in step
    assert "Task 27" not in step


# ---------------------------------------------------------------- runbook step 15 (batch 3)
def _runbook_step_15() -> str:
    runbook = (ROOT / "docs" / "runbook.md").read_text(encoding="utf-8")
    assert runbook.count("\n## 15단계") == 1
    return runbook.split("\n## 15단계: 3차 사후 탐색 (docs/posthoc_plan.md)", 1)[1].split(
        "\n## ", 1)[0]


def test_runbook_step_15_order_in_the_runbook():
    runbook = (ROOT / "docs" / "runbook.md").read_text(encoding="utf-8")
    assert (runbook.index("\n## 14단계") < runbook.index("\n## 15단계: 3차")
            < runbook.index("\n## 16단계 (집)") < runbook.index("\n## 중단된 뒤 이어서 하기"))


def test_runbook_step_15_commands_parse():
    step = _runbook_step_15()
    commands = [line[len("$ python -m memcliff "):].split(" 2>&1")[0]
                for line in step.splitlines() if line.startswith("$ python -m memcliff ")]
    assert commands == [
        "check --gpus 0,1 --run-id run_post3",
        "gen-tasks --model-id gemma3-4b-q4km --scenarios S1,S7 --gpus 0,1",
        "gen-tasks --model-id llama32-3b-q4km --scenarios S1,S7 --gpus 0,1",
        "gen-tasks --model-id gemma3-12b-q4km --scenarios S1 --seed 20261210 --doc-shift 2 "
        "--tasks-dir tasks_rep3 --gpus 0,1",
        "gen-tasks --model-id gemma3-12b-q4km --scenarios S1 --seed 20261211 --doc-shift 3 "
        "--tasks-dir tasks_rep4 --gpus 0,1",
        "run --phases 19 --gpus 0,1 --port 8090 --run-id run_rep3 --tasks-dir tasks_rep3",
        "run --phases 20 --gpus 0,1 --port 8090 --run-id run_rep4 --tasks-dir tasks_rep4",
        "dry-run --combo C4 --gpus 2,3 --port 8091 --run-id run_post3",
        "dry-run --combo C5 --gpus 2,3 --port 8091 --run-id run_post3",
        "run --phases 17,18 --gpus 2,3 --port 8091 --run-id run_post3",
        "memory-curve --combo C4 --gpu 2 --port 8092 --run-id run_post3",
        "memory-curve --combo C5 --gpu 3 --port 8093 --run-id run_post3",
        "bundle --run-id run_post3", "bundle --run-id run_rep3", "bundle --run-id run_rep4"]
    p = [cli._parser().parse_args(shlex.split(c)) for c in commands]
    assert (p[0].command, p[0].gpus, p[0].run_id) == ("check", cli._gpu_list("0,1"), "run_post3")
    # gen-tasks: the new models on the default task set and seed, the replication sets with
    # the seed and doc_shift of config.REPLICATION_SETS
    for args, model in zip(p[1:3], ("gemma3-4b-q4km", "llama32-3b-q4km")):
        assert (args.command, args.model_id, args.scenarios, args.gpus) == (
            "gen-tasks", model, cli._scenario_list("S1,S7"), cli._gpu_list("0,1"))
        assert (args.tasks_dir, args.seed, args.doc_shift, args.force) == ("tasks", SEED, 0, False)
    assert (COMBOS["C4"].model.id, COMBOS["C5"].model.id) == ("gemma3-4b-q4km", "llama32-3b-q4km")
    for args, phase in zip(p[3:5], (19, 20)):
        assert (args.command, args.model_id, args.scenarios, args.force) == (
            "gen-tasks", "gemma3-12b-q4km", cli._scenario_list("S1"), False)
        assert (args.tasks_dir, args.seed, args.doc_shift) == REPLICATION_SETS[phase]
    # the runs: window A 19 then 20 on 0,1 / 8090, window B 17,18 on 2,3 / 8091
    for args, phases, gpus, port, run_id, tasks_dir in (
            (p[5], "19", "0,1", 8090, "run_rep3", "tasks_rep3"),
            (p[6], "20", "0,1", 8090, "run_rep4", "tasks_rep4"),
            (p[9], "17,18", "2,3", 8091, "run_post3", "tasks")):
        assert (args.command, args.phases, args.gpus, args.port, args.run_id, args.tasks_dir) == (
            "run", cli._phase_list(phases), cli._gpu_list(gpus), port, run_id, tasks_dir)
    for args, combo in ((p[7], "C4"), (p[8], "C5")):
        assert (args.command, args.combo, args.gpus, args.port, args.run_id, args.kvs) == (
            "dry-run", combo, cli._gpu_list("2,3"), 8091, "run_post3", None)
    for args, combo, gpu, port in ((p[10], "C4", 2, 8092), (p[11], "C5", 3, 8093)):
        assert (args.command, args.combo, args.gpu, args.port, args.run_id) == (
            "memory-curve", combo, gpu, port, "run_post3")
    assert [(a.command, a.run_id, a.tasks_dir) for a in p[12:]] == [
        ("bundle", r, "tasks") for r in ("run_post3", "run_rep3", "run_rep4")]
    # the phases: 17 C4, 18 C5 (S1, S7), 19-20 C3 (S1), all f16-f16 and q4_0-q4_0
    phases = {ph.number: ph for ph in PHASES}
    assert [phases[n].combo_id for n in (17, 18, 19, 20)] == ["C4", "C5", "C3", "C3"]
    assert phases[17].scenarios == phases[18].scenarios == (Scenario.S1, Scenario.S7)
    assert phases[19].scenarios == phases[20].scenarios == (Scenario.S1,)


def test_runbook_step_15_text():
    step = _runbook_step_15()
    # the models first (check lists the C4/C5 files), with their URLs and exact sizes
    for needed in (
            "$ curl -fL --retry 3 -O https://huggingface.co/ggml-org/gemma-3-4b-it-GGUF/resolve/"
            "main/gemma-3-4b-it-Q4_K_M.gguf",
            "$ curl -fL --retry 3 -O https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/"
            "resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
            "`gemma-3-4b-it-Q4_K_M.gguf` 2,489,757,856", "`Llama-3.2-3B-Instruct-Q4_K_M.gguf` "
            "2,019,377,696", "Gemma Terms of Use", "Llama 3.2 Community License"):
        assert needed in step, needed
    assert COMBOS["C4"].model.gguf_file in step and COMBOS["C5"].model.gguf_file in step
    marks = ("$ git pull", "$ python -m pytest -q", "$ git log -1 --oneline", "$ curl", "check --",
             "gen-tasks --model-id gemma3-4b", "$ date", "gen-tasks --model-id llama32",
             "--tasks-dir tasks_rep3 --gpus", "--tasks-dir tasks_rep4 --gpus", "**창 A**",
             "**창 B**", "dry-run --combo C4", "dry-run --combo C5", "run --phases 17,18",
             "memory-curve --combo C4", "memory-curve --combo C5", "bundle --run-id run_post3",
             "PS> scp -r cpsgpu:", "$ tar xzf ", "analyze-posthoc")
    assert [step.index(m) for m in marks] == sorted(step.index(m) for m in marks)
    # the build date of the Llama 3.2 tasks: a `date` line just before and after its gen-tasks
    lines = step.splitlines()
    i = lines.index("$ python -m memcliff gen-tasks --model-id llama32-3b-q4km --scenarios S1,S7 "
                    "--gpus 0,1")
    assert lines[i - 1] == lines[i + 1] == "$ date" and lines.count("$ date") == 2
    assert ("`gen-tasks --model-id llama32-3b-q4km` 줄 앞뒤의 `date` 출력 두 개와 두 `sha256` 값을 "
            "적어 집으로 보내고 계속한다") in step
    # the home values: four hashes, no placeholder; the Llama 3.2 rows are not compared
    for row in ("| `gemma3-4b-q4km` | `tasks` | S1 | `729b04e7db880e3c` |",
                "| `gemma3-4b-q4km` | `tasks` | S7 | `3ad1a101788f0681` |",
                "| `gemma3-12b-q4km` | `tasks_rep3` | S1 | `43120e24f7af93ca` |",
                "| `gemma3-12b-q4km` | `tasks_rep4` | S1 | `b190cde58e159c53` |",
                "| `llama32-3b-q4km` | `tasks` | S1 | 만든 날짜에 따라 다름 (비교하지 않음) |",
                "| `llama32-3b-q4km` | `tasks` | S7 | 만든 날짜에 따라 다름 (비교하지 않음) |"):
        assert row in step, row
    assert sorted(re.findall(r"`([0-9a-f]{16})`", step)) == sorted([
        "729b04e7db880e3c", "3ad1a101788f0681", "43120e24f7af93ca", "b190cde58e159c53"])
    assert "<집 값" not in step
    assert "Today Date" in step and "적어 집으로 보내고 계속한다" in step
    # window A: phase 19 then 20, two commands; window B: dry runs, then 17-18
    window_a = step.split("**창 A**", 1)[1].split("**창 B**", 1)[0]
    window_b = step.split("**창 B**", 1)[1].split("**창 B가 끝나면 메모리 곡선**", 1)[0]
    rot = '$ echo "rot=${LLAMA_ATTN_ROT_DISABLE:-unset}"     # rot=unset 이어야 한다'
    for window, first in ((window_a, "run --phases 19 "), (window_b, "dry-run --combo C4")):
        assert rot in window.splitlines() and window.index(rot) < window.index(first)
    assert window_a.index("run --phases 19 ") < window_a.index("run --phases 20 ")
    assert "약 13시간" in window_a and "run --phases 17" not in window_a
    assert "--phases 19,20" not in step and "export LLAMA_ATTN_ROT_DISABLE" not in step
    assert "`ok`" in window_b and "`fallback no`" in window_b and "약 10분" in window_b
    assert "6~8시간" in window_b and "어림 1시간" in step
    for log in ("console_rep3_A.log", "console_rep4_A.log", "console_post3_B.log",
                "console_mem_C4.log", "console_mem_C5.log"):
        assert step.count(f"2>&1 | tee -ai results/{log}") == 1, log
    # notes: one line at a time; gen-tasks only while no run starts or resumes
    assert "**명령은 한 줄씩 붙여 넣는다**" in step
    assert "어떤 `run`도 시작하거나 이어서 돌고 있지 않을 때만" in step
    assert "--tasks-dir" not in "".join(ln for ln in step.splitlines() if "bundle" in ln)
    # the batch-3 bundles go to their own home folder, with the server's Llama 3.2 task folder
    # (its sha256 follows the build date: the one analysed at home)
    home = step.split("집 Windows PowerShell에서", 1)[1]
    assert [ln for ln in home.splitlines() if ln.startswith("PS> ")] == [
        r"PS> mkdir E:\memcliff-results\batch3 -Force",
        r"PS> cd E:\memcliff-results\batch3",
        "PS> scp cpsgpu:~/memory-cliff/memcliff_run_post3.tar.gz .",
        "PS> scp cpsgpu:~/memory-cliff/memcliff_run_rep3.tar.gz .",
        "PS> scp cpsgpu:~/memory-cliff/memcliff_run_rep4.tar.gz .",
        "PS> scp -r cpsgpu:~/memory-cliff/tasks/llama32-3b-q4km .",
        "PS> Get-FileHash memcliff_run_*.tar.gz -Algorithm SHA256"]
    assert ("분석할 때 집의 `tasks/llama32-3b-q4km`은 이 서버 사본(또는 서버에서 만든 날짜로 집에서 "
            "다시 만든 것)이어야 한다") in home
    # unpacked as in step 16: the results folders only, not the bundles' task manifests
    assert [ln for ln in home.splitlines() if ln.startswith("$ ")] == [
        f"$ tar xzf /mnt/e/memcliff-results/batch3/memcliff_{r}.tar.gz results/{r}"
        for r in ("run_post3", "run_rep3", "run_rep4")]
    assert "묶음 안의 `tasks/*/manifest.json`은 풀지 않는다(집의 과제를 그대로 쓴다)" in home


# ---------------------------------------------------------------- distractor counts
def write_s7_tasks(tasks_dir: Path, files: dict[str, dict[str, str]]) -> None:
    """S7 task files (answer S7_ANSWER, distractors S7_DISTRACTORS) added to the C1 and C3
    task folders and their manifests (and `files`)."""
    for combo in ("C1", "C3"):
        model = MODEL[combo]
        tasks = [Task(task_key(model, Scenario.S7, n, d, r), model, Scenario.S7, n, d, r,
                      "prompt", n, S7_ANSWER, S7_DISTRACTORS) for n, d, r in CELLS]
        files[model]["S7.jsonl"] = write_tasks(tasks, tasks_dir / model / "S7.jsonl")
        (tasks_dir / model / "manifest.json").write_text(json.dumps(files[model], sort_keys=True))


S7_ANSWER = "4817305"
S7_DISTRACTORS = ("9021337", "1234560", "3300112", "5550123", "6061234", "7072345", "8083456")


def s7_grid(combo: str, kv: str, output) -> list[dict]:
    """grid() for S7, the output of each cell from output(n, d, r)."""
    rows = grid(combo, kv, ["S2"])
    model = MODEL[combo]
    for row in rows:
        n, d, r = row["length"], row["depth_idx"], row["rep"]
        row.update(trial=trial_key(combo, kv, Scenario.S7, n, d, r), scenario="S7",
                   task_key=task_key(model, Scenario.S7, n, d, r), output=output(n, d, r))
    return rows


def test_distractor_counts_per_length_and_side(world, tmp_path):
    results, files = world
    write_s7_tasks(tmp_path / "tasks", files)
    first = LENGTHS[0]

    # q4: at the longest length, reps 0-1 answer a distractor (10), rep 2 another wrong value
    # (5, not counted); at the first length, depth 0 rep 0 answers a distractor (1)
    def q4(n, d, r):
        if n == LENGTHS[-1]:
            return {0: S7_DISTRACTORS[0], 1: S7_DISTRACTORS[d], 2: "1111111"}.get(r, S7_ANSWER)
        return S7_DISTRACTORS[6] if (n, d, r) == (first, 0, 0) else S7_ANSWER
    write_job(results / "run_post" / "phase16",
              s7_grid("C3", F16, lambda n, d, r: S7_ANSWER) + s7_grid("C3", Q4, q4), files)
    write_job(results / "run1" / "phase9",
              grid("C3", F16, ["S1"], wrong=lambda sc, n, d, r: n == first and d == 0), files)
    s = run(tmp_path)
    r = BY_ID(s)["gemma_q4_vs_f16_S7"]
    assert r["status"] == OK and (r["n_pairs"], r["c"], r["b"]) == (200, 16, 0)
    assert (r["side_a"]["n_matched_distractor"], r["side_b"]["n_matched_distractor"]) == (11, 0)
    # S1 (no distractors) counts 0 even with wrong answers; sides not run count 0
    assert BY_ID(s)["gemma_q4_rotoff_vs_f16_S1"]["side_b"]["n_matched_distractor"] == 0
    assert BY_ID(s)["llama_q4_vs_f16_S7"]["side_a"]["n_matched_distractor"] == 0
    assert "n_matched_distractor" in s["method"]
    saved = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert BY_ID(saved)["gemma_q4_vs_f16_S7"]["side_a"]["n_matched_distractor"] == 11

    with open(tmp_path / "out" / "success_by_length.csv") as f:
        lengths = list(csv.DictReader(f))
    assert list(lengths[0])[-1] == "n_matched_distractor"
    by_key = {(x["job"], x["kv"], x["scenario"], int(x["length"])): x for x in lengths}
    assert len(by_key) == 24                     # three conditions x 8 lengths
    q4_counts = {n: int(by_key[("phase16", Q4, "S7", n)]["n_matched_distractor"])
                 for n in LENGTHS}
    assert q4_counts == {n: 10 if n == LENGTHS[-1] else 1 if n == first else 0 for n in LENGTHS}
    assert by_key[("phase16", Q4, "S7", LENGTHS[-1])]["k"] == "10"     # 25 - 15 wrong
    assert {x["n_matched_distractor"] for x in lengths if x["kv"] == F16} == {"0"}
    assert by_key[("phase9", F16, "S1", first)]["k"] == "20"            # wrong, not counted


def test_distractor_scenarios_include_s7h_and_s8():
    # S4, S7, (batch 4) S7h and (batch 5) S8 have distractor values
    # (scoring.matched_distractor); a trial of any other scenario counts 0 even if flagged
    assert posthoc.DISTRACTOR_SCENARIOS == ("S4", "S7", "S7h", "S8")
    df = pd.DataFrame({"scenario": ["S7h", "S7h", "S7", "S3", "S1", "S8", "S8", "S6"],
                       "matched_distractor": [True, False, True, True, True, True, False, True]})
    assert posthoc._matched_distractor(df).tolist() == [True, False, True, False, False, True,
                                                        False, False]
    # batch 4's method text names the scenarios as they were (its value unchanged by batch 5)
    assert posthoc._batch4_method()["n_matched_distractor"] == (
        "valid trials of a side's condition (side_a, side_b; per length in "
        "success_by_length_batch4.csv) whose wrong answer is a distractor value of its task (S4, "
        "S7, S7h; S7h: one of its 7 distractor hashes, S7: one of its 7 distractor numbers; 0 for "
        "other scenarios); descriptive, not tested")


# ---------------------------------------------------------------- batch 4
def _batch_4_part(heading: str) -> str:
    plan = (ROOT / "docs" / "posthoc_plan.md").read_text(encoding="utf-8")
    section = plan.split("\n## 4차 사후 탐색 (2026-11-23)", 1)[1].split("\n## ", 1)[0]
    return section.split(f"\n### {heading}", 1)[1].split("\n### ", 1)[0]


BATCH4_PRIMARY = ["gemma_q4_vs_f16_S7h", "llama3b_q4_vs_f16_S7h", "qwen_q4_vs_f16",
                  "qwen_q4_rotoff_vs_f16", "qwen_konly_vs_f16", "qwen_vonly_vs_f16"]


def test_batch_4_comparisons_are_the_plan_table():
    phases = {f"phase{p.number}": p for p in PHASES}
    rows = [[c.strip() for c in line.strip("|").split("|")]
            for line in _batch_4_part("비교 목록").splitlines() if line.startswith("| `")]
    family = {"주": "primary", "보조": "secondary"}
    expected = []
    for cid, fam, a, b in rows:
        # the plan's table names no lengths: a side pairs over those of its phase (the
        # experiment table: 21, 22 the eight, 23, 24 2K~16K)
        sides = [_plan_side(x) for x in (a, b)]
        expected.append((cid.strip("`"), family[fam],
                         *(replace(s, lengths=phases[s.job].lengths) for s in sides)))
    got = [(c.id, c.family, c.a, c.b) for c in POSTHOC_BATCH4_COMPARISONS]
    assert got == expected and len(got) == 8
    assert [c.id for c in POSTHOC_BATCH4_COMPARISONS if c.family == "primary"] == BATCH4_PRIMARY
    assert not ({c.id for c in POSTHOC_BATCH4_COMPARISONS}
                & {c.id for c in (*POSTHOC_COMPARISONS, *POSTHOC_BATCH3_COMPARISONS)})
    experiment = {int(r[0]): r for r in (
        [c.strip() for c in line.strip("|").split("|")]
        for line in _batch_4_part("실험").splitlines() if re.match(r"\| \d+ \|", line))}
    assert experiment[23][4] == experiment[24][4] == "2K~16K (4)"
    assert experiment[21][4] == experiment[22][4] == "2K~129K (8)"
    # every side names its phase as config.PHASES defines it: combo, one of its KV conditions,
    # its scenarios (Qwen: S2 and S7 pooled) and lengths, the default task folder; rotation
    # off and run_rot4 for phase 24 only, else on and run_post4
    for c in POSTHOC_BATCH4_COMPARISONS:
        for side in (c.a, c.b):
            ph = phases[side.job]
            assert ph.number in (21, 22, 23, 24)
            assert side.combo == ph.combo_id and side.kv in {kv.label for kv in ph.kvs}
            assert side.scenarios == tuple(sc.value for sc in ph.scenarios)
            assert side.lengths == ph.lengths and side.tasks_dir == DEFAULT_TASKS_DIR
            assert (side.rotation, side.run_id) == (
                ("off", "run_rot4") if ph.number in ROTATION_OFF_PHASES else ("on", "run_post4"))
    by_id = {c.id: c for c in POSTHOC_BATCH4_COMPARISONS}
    for cid in ("gemma_q4_vs_f16_S7h", "llama3b_q4_vs_f16_S7h"):
        assert (by_id[cid].a.scenarios, by_id[cid].a.lengths) == (("S7h",), LENGTHS)
    for cid in BATCH4_PRIMARY[2:] + ["qwen_rotoff_vs_roton", "qwen_konly_vs_vonly"]:
        assert (by_id[cid].a.scenarios, by_id[cid].a.lengths) == (("S2", "S7"), QWEN_LENGTHS)
    for cid in ("qwen_q4_rotoff_vs_f16", "qwen_rotoff_vs_roton"):
        assert (by_id[cid].a.where, by_id[cid].a.rotation) == ("run_rot4/phase24", "off")
        assert (by_id[cid].b.where, by_id[cid].b.rotation) == ("run_post4/phase23", "on")


def test_batch_4_sides_take_their_lengths_from_config_phases(monkeypatch):
    phases = {p.number: p for p in PHASES}
    jobs = {(s.job, s.scenarios) for c in POSTHOC_BATCH4_COMPARISONS for s in (c.a, c.b)}
    assert jobs == {("phase21", ("S7h",)), ("phase22", ("S7h",)), ("phase23", ("S2", "S7")),
                    ("phase24", ("S2", "S7"))}
    for c in POSTHOC_BATCH4_COMPARISONS:
        for side in (c.a, c.b):
            assert side.lengths == phases[int(side.job[len("phase"):])].lengths, (c.id, side)
    # S7h sides: phases 21-22, all eight lengths; Qwen sides: phases 23-24, QWEN_LENGTHS
    assert phases[21].lengths == phases[22].lengths == LENGTHS and len(LENGTHS) == 8
    assert phases[23].lengths == phases[24].lengths == QWEN_LENGTHS
    # derived from config.PHASES, not written down: other phase lengths, other side lengths
    monkeypatch.setitem(posthoc._PHASE_LENGTHS, 23, (2048, 4096))
    monkeypatch.setitem(posthoc._PHASE_LENGTHS, 22, (8192,))
    assert posthoc._qwen("f16-f16").lengths == (2048, 4096)
    assert posthoc._qwen("q4_0-q4_0", "off").lengths == QWEN_LENGTHS
    assert [s.lengths for s in posthoc._s7h_pair(22, "C5")] == [(8192,), (8192,)]


S7H_ANSWER = "3fa85f6457174562b3fc2c963f66afa6"
S7H_DISTRACTORS = tuple(c * 32 for c in "0124567")
S7H_OTHER = "fedcba9876543210fedcba9876543210"           # a wrong hash, no distractor
QWEN_CELLS = [(n, d, r) for n in QWEN_LENGTHS for d in range(len(DEPTHS)) for r in range(REPS)]
QWEN_SC = ["S2", "S7"]
LONGEST = LENGTHS[-1]


def b4_values(sc: str) -> tuple[str, tuple[str, ...]]:
    """(answer, distractors) of a batch-4 task."""
    return {"S2": (ANSWERS["S2"], ()), "S7": (S7_ANSWER, S7_DISTRACTORS),
            "S7h": (S7H_ANSWER, S7H_DISTRACTORS)}[sc]


def b4_cells(combo: str) -> list[tuple[int, int, int]]:
    return QWEN_CELLS if combo == "C6" else CELLS


def write_batch_4_tasks(tasks_dir: Path, files: dict[str, dict[str, str]]) -> None:
    """The batch-4 task files of the default task folder, added to `files` and the manifests:
    S7h of C3 (next to its S1) and of C5 over the eight lengths, S2 and S7 of C6 over
    QWEN_LENGTHS (gen-tasks --lengths)."""
    for combo, scenarios in (("C3", ["S7h"]), ("C5", ["S7h"]), ("C6", QWEN_SC)):
        model = MODEL[combo]
        manifest = files.setdefault(model, {})
        for sc in scenarios:
            answer, distractors = b4_values(sc)
            tasks = [Task(task_key(model, Scenario(sc), n, d, r), model, Scenario(sc), n, d, r,
                          "prompt", n, answer, distractors) for n, d, r in b4_cells(combo)]
            manifest[f"{sc}.jsonl"] = write_tasks(tasks, tasks_dir / model / f"{sc}.jsonl")
        (tasks_dir / model / "manifest.json").write_text(json.dumps(manifest, sort_keys=True))


def b4_grid(combo: str, kv: str, scenarios, output=lambda sc, n, d, r: None) -> list[dict]:
    """The records of one batch-4 condition over its phase's cells, at the combo's server ctx
    (C6: 32768); output(sc, n, d, r) gives the answer, None the right one."""
    model = MODEL[combo]
    return [{"trial": trial_key(combo, kv, Scenario(sc), n, d, r),
             "task_key": task_key(model, Scenario(sc), n, d, r), "combo": combo, "kv": kv,
             "model_id": model, "scenario": sc, "length": n, "depth_idx": d, "rep": r,
             "output": output(sc, n, d, r) or b4_values(sc)[0], "valid": True,
             "failure": None, "ctx": COMBOS[combo].ctx}
            for sc in scenarios for n, d, r in b4_cells(combo)]


# Gemma (C3) S7h q4_0-q4_0: at the longest length reps 0-1 answer a distractor (10), rep 2
# another hash (5, not counted); f16-f16: one distractor answer at 2048
def gemma_s7h_q4(sc, n, d, r):
    if n == LONGEST:
        return {0: S7H_DISTRACTORS[0], 1: S7H_DISTRACTORS[d], 2: S7H_OTHER}.get(r)
    return None


GEMMA_S7H_F16 = lambda sc, n, d, r: S7H_DISTRACTORS[6] if (n, d, r) == (2048, 0, 0) else None
LLAMA_S7H_Q4 = lambda sc, n, d, r: S7H_OTHER if n == 2048 and r == 0 else None        # 5
# Qwen (C6): q4_0-q4_0 wrong at 16K, depths 0-1 (2 x 10); rotation off: every S7 trial of 16K
# answers a distractor (25); K only: S2 at 8K rep 0 (5); V only and f16-f16 always right
QWEN_Q4 = lambda sc, n, d, r: {"S2": "1234567", "S7": "1111111"}[sc] if n == 16384 and d < 2 \
    else None
QWEN_ROT_OFF = lambda sc, n, d, r: S7_DISTRACTORS[r] if sc == "S7" and n == 16384 else None
QWEN_KONLY = lambda sc, n, d, r: "1234567" if (sc, n, r) == ("S2", 8192, 0) else None


def write_batch_4_runs(results: Path, files: dict, rot4_env=ROT_OFF) -> None:
    """run_post4 phases 21-23 (rotation on) and run_rot4 phase 24 (env rot4_env)."""
    post4 = results / "run_post4"
    write_job(post4 / "phase21", b4_grid("C3", F16, ["S7h"], GEMMA_S7H_F16)
              + b4_grid("C3", Q4, ["S7h"], gemma_s7h_q4), files)
    write_job(post4 / "phase22", b4_grid("C5", F16, ["S7h"])
              + b4_grid("C5", Q4, ["S7h"], LLAMA_S7H_Q4), files)
    write_job(post4 / "phase23", b4_grid("C6", F16, QWEN_SC) + b4_grid("C6", Q4, QWEN_SC, QWEN_Q4)
              + b4_grid("C6", KONLY, QWEN_SC, QWEN_KONLY) + b4_grid("C6", VONLY, QWEN_SC), files)
    write_job(results / "run_rot4" / "phase24", b4_grid("C6", Q4, QWEN_SC, QWEN_ROT_OFF), files,
              env=rot4_env)


def set_env(job_dir: Path, env: dict) -> None:
    """Rewrite the env_vars of a job folder's job_meta.json."""
    path = job_dir / "job_meta.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "env_vars": env}))


def test_batch_4_pairs_over_each_comparisons_lengths(world, tmp_path):
    results, files = world
    write_batch_4_tasks(tmp_path / "tasks", files)
    write_batch_4_runs(results, files)
    s = run(tmp_path)
    b4 = s["batch4"]
    rows = BY_ID(b4)
    assert list(rows) == [c.id for c in POSTHOC_BATCH4_COMPARISONS]
    assert b4["status_counts"] == {"ok": 8, "not run": 0, "error": 0}
    assert not posthoc.has_errors(s)
    # S7h: one scenario x 8 lengths x 25 slots = 200 pairs; the distractor answers per side
    g = rows["gemma_q4_vs_f16_S7h"]
    assert (g["n_pairs"], g["n_expected"], g["n_slots"], g["b"], g["c"]) == (200, 200, 25, 1, 15)
    assert (g["side_a"]["n_matched_distractor"], g["side_b"]["n_matched_distractor"]) == (10, 1)
    assert g["lengths"] == list(LENGTHS) and g["paired_by"] == ["length", "depth_idx", "rep"]
    ll = rows["llama3b_q4_vs_f16_S7h"]
    assert (ll["n_pairs"], ll["n_expected"], ll["b"], ll["c"]) == (200, 200, 0, 5)
    assert ll["side_a"]["n_matched_distractor"] == 0
    # Qwen: S2 + S7 x the 4 lengths of phases 23-24 x 25 slots = 200 pairs, each slot the sum
    # of its 8 pairs; C6 trials at server ctx 32768 are not reduced
    q = rows["qwen_q4_vs_f16"]
    assert (q["n_pairs"], q["n_expected"], q["n_slots"], q["b"], q["c"]) == (200, 200, 25, 0, 20)
    assert q["lengths"] == list(QWEN_LENGTHS)
    assert q["paired_by"] == ["scenario", "length", "depth_idx", "rep"]
    d = [-2 if depth < 2 else 0 for depth in range(len(DEPTHS)) for _ in range(REPS)]
    assert q["p"] == pytest.approx(sign_flip_p(d))
    assert (q["diff_ci_low"], q["diff_ci_high"]) == pytest.approx(slot_bootstrap_ci(d, [8] * 25))
    assert (q["rate_a"], q["rate_b"], q["diff"]) == pytest.approx((0.9, 1.0, -0.1))
    assert (q["n_dropped"], q["dropped_ctx_mismatch"], q["n_reduced_ctx_pairs"]) == (0, 0, 0)
    off = rows["qwen_q4_rotoff_vs_f16"]
    assert (off["n_pairs"], off["n_expected"], off["b"], off["c"]) == (200, 200, 0, 25)
    assert (off["side_a"]["rotation"], off["side_b"]["rotation"]) == ("off", "on")
    assert (off["side_a"]["n_matched_distractor"], off["side_b"]["n_matched_distractor"]) == (25, 0)
    assert (rows["qwen_konly_vs_f16"]["c"], rows["qwen_vonly_vs_f16"]["c"]) == (5, 0)
    assert rows["qwen_vonly_vs_f16"]["p"] == 1.0
    # the secondary ones: off vs on (off wrong at S7 16K: 25; on wrong at 16K depths 0-1: 20,
    # 10 of them shared), K only vs V only; described, not corrected
    rr, kv = rows["qwen_rotoff_vs_roton"], rows["qwen_konly_vs_vonly"]
    assert (rr["family"], rr["n_pairs"], rr["b"], rr["c"]) == ("secondary", 200, 10, 15)
    assert (kv["family"], kv["n_pairs"], kv["b"], kv["c"]) == ("secondary", 200, 0, 5)
    assert "holm_p" not in rr and "holm_p" not in kv
    # Holm over the 6 primary comparisons of batch 4 alone; complete: not interim
    assert b4["holm"] == {"family": "primary", "alpha": 0.05, "n_tests": 6, "ids": BATCH4_PRIMARY,
                          "ids_p_one": []}
    expected = holm([rows[i]["p"] for i in BATCH4_PRIMARY])
    assert [rows[i]["holm_p"] for i in BATCH4_PRIMARY] == pytest.approx(expected)
    assert all(rows[i]["holm_below_alpha"] == (rows[i]["holm_p"] < 0.05) for i in BATCH4_PRIMARY)
    assert (b4["interim"], b4["interim_reasons"]) == (False, [])
    # batches 1-2 and 3 keep their own families (nothing of them ran)
    assert (s["holm"]["n_tests"], s["batch3"]["holm"]["n_tests"]) == (9, 5)
    assert s["status_counts"]["ok"] == s["batch3"]["status_counts"]["ok"] == 0
    # the method: S7h distractor values counted, the answer checks not applied; batch 1-2's
    # method text as it was
    assert b4["plan"] == "docs/posthoc_plan.md, 4차 사후 탐색 (2026-11-23)"
    assert "S7h" in b4["method"]["n_matched_distractor"]
    assert "(S4, S7; 0 for other scenarios)" in s["method"]["n_matched_distractor"]
    assert "not applied to batch 4" in b4["method"]["verifier"]
    assert "QWEN_LENGTHS" in b4["method"]["lengths"]
    # the tables of batch 4
    out = tmp_path / "out"
    assert b4["tables"] == {"comparisons": "comparisons_batch4.csv",
                            "success_by_length": "success_by_length_batch4.csv"}
    with open(out / "comparisons_batch4.csv") as f:
        assert next(csv.reader(f)) == [*posthoc.COMPARISON_COLS, "lengths"]
    with open(out / "comparisons_batch4.csv") as f:
        csv_rows = {row["id"]: row for row in csv.DictReader(f)}
    assert list(csv_rows) == [c.id for c in POSTHOC_BATCH4_COMPARISONS]
    assert (csv_rows["qwen_q4_vs_f16"]["lengths"], csv_rows["qwen_q4_vs_f16"]["n_expected"],
            csv_rows["qwen_q4_vs_f16"]["c"]) == ("2048 4096 8192 16384", "200", "20")
    assert csv_rows["gemma_q4_vs_f16_S7h"]["lengths"] == " ".join(map(str, LENGTHS))
    assert csv_rows["qwen_q4_rotoff_vs_f16"]["rotation_a"] == "off"
    with open(out / "success_by_length_batch4.csv") as f:
        lengths = list(csv.DictReader(f))
    assert list(lengths[0]) == list(posthoc.LENGTH_COLS)
    by_key = {(x["run_id"], x["job"], x["kv"], x["scenario"], int(x["length"])): x
              for x in lengths}
    # S7h: 2 conditions x 8 lengths in each of phases 21, 22; Qwen: 4 conditions x 2 scenarios
    # x 4 lengths (23), 1 x 2 x 4 (24)
    assert len(by_key) == len(lengths) == 2 * 2 * 8 + 4 * 2 * 4 + 2 * 4
    s7h_q4 = by_key[("run_post4", "phase21", Q4, "S7h", LONGEST)]
    assert (s7h_q4["k"], s7h_q4["n_matched_distractor"]) == ("10", "10")
    assert by_key[("run_post4", "phase21", F16, "S7h", 2048)]["n_matched_distractor"] == "1"
    assert by_key[("run_rot4", "phase24", Q4, "S7", 16384)]["n_matched_distractor"] == "25"
    assert {int(x["length"]) for x in lengths if x["combo"] == "C6"} == set(QWEN_LENGTHS)
    # the console: batch 4 under its own heading, after batches 1-3
    lines = posthoc.report_lines(s, out)
    head = next(x for x in lines if x.startswith("post-hoc batch 4 ("))
    assert head.startswith("post-hoc batch 4 (docs/posthoc_plan.md, 4차 사후 탐색 (2026-11-23); "
                           "exploratory, its own Holm family): ")
    assert "Holm over the 6 primary comparisons of batch 4" in head
    assert "Qwen2.5-7B (C6) over 2048-16384" in head and "not applied to batch 4" in head
    assert lines.index(head) > max(i for i, x in enumerate(lines)
                                   if x.startswith(("post-hoc batch 3 (", "post-hoc memory")))
    qline = next(x for x in lines if x.startswith("  qwen_q4_vs_f16: "))
    assert qline.startswith("  qwen_q4_vs_f16: ok, diff -0.100 [")
    assert "pairs 200/200, b 0 c 20" in qline
    assert not any(x.startswith("batch 4 interim") for x in lines)
    assert ("comparisons_batch3.csv, success_by_length_batch3.csv, comparisons_batch4.csv, "
            "success_by_length_batch4.csv, comparisons_batch5.csv") in lines[-1]


def test_batch_4_rotation_of_each_side(world, tmp_path):
    results, files = world
    write_batch_4_tasks(tmp_path / "tasks", files)
    write_batch_4_runs(results, files, rot4_env=None)       # phase 24 without the variable
    s = run(tmp_path)
    rows = BY_ID(s["batch4"])
    for cid in ("qwen_q4_rotoff_vs_f16", "qwen_rotoff_vs_roton"):
        assert (rows[cid]["status"], rows[cid]["detail"]) == (ERROR, (
            "rotation mismatch: run_rot4/phase24 ran with attention rotation on "
            "(LLAMA_ATTN_ROT_DISABLE unset), this comparison needs it off [A]"))
    assert s["batch4"]["holm"]["ids_p_one"] == ["qwen_q4_rotoff_vs_f16"]
    assert s["batch4"]["interim_reasons"] == ["qwen_q4_rotoff_vs_f16 error"]
    p = [1.0 if i == "qwen_q4_rotoff_vs_f16" else rows[i]["p"] for i in BATCH4_PRIMARY]
    ran = [k for k, i in enumerate(BATCH4_PRIMARY) if i != "qwen_q4_rotoff_vs_f16"]
    assert [rows[BATCH4_PRIMARY[k]]["holm_p"] for k in ran] == pytest.approx(
        [holm(p)[k] for k in ran])
    assert rows["qwen_q4_rotoff_vs_f16"]["holm_p"] is None
    assert posthoc.has_errors(s)
    lines = posthoc.report_lines(s, tmp_path / "out")
    assert ("batch 4 interim: 1 of 6 primary comparisons not ok or short of pairs "
            "(qwen_q4_rotoff_vs_f16 error); every batch-4 Holm p may change once they are "
            "complete") in lines
    # phase 24 off, but phase 23 (rotation on) run with the variable: its comparisons are errors
    set_env(results / "run_rot4" / "phase24", ROT_OFF)
    set_env(results / "run_post4" / "phase23", {"LLAMA_ATTN_ROT_DISABLE": "1"})
    rows = BY_ID(run(tmp_path)["batch4"])
    assert [cid for cid, r in rows.items() if r["status"] == ERROR] == [
        c.id for c in POSTHOC_BATCH4_COMPARISONS if c.a.combo == "C6"]
    assert ("rotation mismatch: run_post4/phase23 ran with attention rotation off "
            "(LLAMA_ATTN_ROT_DISABLE=1), this comparison needs it on [B]"
            == rows["qwen_q4_rotoff_vs_f16"]["detail"])
    assert rows["gemma_q4_vs_f16_S7h"]["status"] == OK
    # "0" is on (as llama.cpp reads it)
    set_env(results / "run_post4" / "phase23", {"LLAMA_ATTN_ROT_DISABLE": "0"})
    s = run(tmp_path)
    assert s["batch4"]["status_counts"] == {"ok": 8, "not run": 0, "error": 0}
    # three Qwen q4_0-q4_0 trials missing: ok, short of pairs, interim
    answers = results / "run_post4" / "phase23" / f"answers_C6_{Q4}.jsonl"
    answers.write_text("\n".join(answers.read_text().splitlines()[3:]) + "\n")
    s = run(tmp_path)
    r = BY_ID(s["batch4"])["qwen_q4_vs_f16"]
    assert (r["status"], r["n_pairs"], r["n_expected"], r["dropped_invalid_or_missing"]) == (
        OK, 197, 200, 3)
    # (the rotation-off comparison pairs phase 24 with phase 23's f16-f16: complete)
    assert s["batch4"]["interim_reasons"] == ["qwen_q4_vs_f16 pairs 197/200"]


def test_batch_1_3_outputs_do_not_change_with_batch_4(world, tmp_path):
    results, files = world
    sets = write_rep_sets(tmp_path)
    write_job(results / "run1" / "phase9",
              grid("C3", F16, ["S1"], wrong=lambda sc, n, d, r: n == 2048 and d == 0), files)
    write_job(results / "run_post" / "phase10",
              grid("C3", Q8, ["S1"], wrong=lambda sc, n, d, r: n >= 65536 and d < 2), files)
    for folder, (q4_wrong, f16_wrong) in REP_WRONG.items():
        write_rep_job(results, folder, sets[folder], q4_wrong, f16_wrong)
    c4 = write_model_tasks(tmp_path / "tasks", "C4", ("S1",))
    write_job(results / "run_post3" / "phase17", grid("C4", F16, ["S1"]) + grid("C4", Q4, ["S1"]),
              c4)
    write_memory(results / "run_post3", "C4", [mem_point("C4", F16, c, 5000 + c // 8)
                                               for c in (4096, 67584)])
    before = analyze_posthoc(results, tmp_path / "before", base_dir=tmp_path)
    assert before["batch4"]["status_counts"] == {"ok": 0, "not run": 8, "error": 0}
    # batch 4: its task files (S7h joins the C3 folder and manifest, C5 and C6 folders) and runs
    write_batch_4_tasks(tmp_path / "tasks", files)
    write_batch_4_runs(results, files)
    after = analyze_posthoc(results, tmp_path / "after", base_dir=tmp_path)
    assert after["batch4"]["status_counts"] == {"ok": 8, "not run": 0, "error": 0}
    assert BY_ID(after["batch3"])["gemma_q4_vs_f16_S1_rep_pooled"]["status"] == OK
    # every key of batches 1-3 (and their memory curves) in its place and unchanged; batch 4
    # last
    keys = BATCH12_KEYS + ["batch3", "memory_curves"]
    assert list(before) == list(after) == keys + ["batch4", "batch5", "batch6"]
    for key in keys[1:]:
        assert after[key] == before[key], key
    assert not {"run_post4", "run_rot4"} & set(after["memory_curves"]["run_ids"])
    tables = ("comparisons.csv", "success_by_length.csv", "comparisons_batch3.csv",
              "success_by_length_batch3.csv")
    for name in tables:
        assert (tmp_path / "before" / name).read_bytes() == (tmp_path / "after" / name).read_bytes()
    # without batch 4 the same, its block empty
    alone = analyze_posthoc(results, tmp_path / "alone", base_dir=tmp_path, batch4=())
    assert {k: alone[k] for k in keys[1:]} == {k: after[k] for k in keys[1:]}
    assert alone["batch4"]["comparisons"] == [] and alone["batch4"]["holm"]["n_tests"] == 0
    for name in tables:
        assert (tmp_path / "alone" / name).read_bytes() == (tmp_path / "after" / name).read_bytes()
    # the console of batches 1-3: the same lines before batch 4's (the files written aside)
    before_lines = posthoc.report_lines(before, tmp_path / "out")
    after_lines = posthoc.report_lines(after, tmp_path / "out")
    head = next(i for i, x in enumerate(after_lines) if x.startswith("post-hoc batch 4 ("))
    assert after_lines[:head] == before_lines[:head]


# ---------------------------------------------------------------- runbook step 17 (batch 4)
def _runbook_step_17() -> str:
    runbook = (ROOT / "docs" / "runbook.md").read_text(encoding="utf-8")
    assert runbook.count("\n## 17단계") == 1
    return runbook.split("\n## 17단계: 4차 사후 탐색 (docs/posthoc_plan.md)", 1)[1].split(
        "\n## ", 1)[0]


def _step_17_commands(prefix: str = "$ ") -> list[str]:
    """The command lines of step 17 (code block lines starting with `prefix`), in order."""
    return [line for line in _runbook_step_17().splitlines() if line.startswith(prefix)]


def test_runbook_step_17_order_in_the_runbook():
    runbook = (ROOT / "docs" / "runbook.md").read_text(encoding="utf-8")
    assert (runbook.index("\n## 15단계: 3차") < runbook.index("\n## 16단계 (집)")
            < runbook.index("\n## 17단계: 4차") < runbook.index("\n## 중단된 뒤 이어서 하기"))


def test_runbook_step_17_commands_parse():
    commands = [line[len("$ python -m memcliff "):].split(" 2>&1")[0]
                for line in _step_17_commands("$ python -m memcliff ")]
    assert commands == [
        "check --gpus 0,1 --run-id run_post4",
        "gen-tasks --model-id gemma3-12b-q4km --scenarios S7h --gpus 0,1",
        "gen-tasks --model-id llama32-3b-q4km --scenarios S7h --gpus 0,1",
        "gen-tasks --model-id qwen25-7b-q4km --scenarios S2,S7 --lengths 2048,4096,8192,16384 "
        "--gpus 0,1",
        "run --phases 21 --gpus 0,1 --port 8090 --run-id run_post4",
        "dry-run --combo C6 --gpus 2,3 --port 8091 --run-id run_post4",
        "run --phases 22,23 --gpus 2,3 --port 8091 --run-id run_post4",
        "run --phases 24 --gpus 2,3 --port 8091 --run-id run_rot4",
        "bundle --run-id run_post4", "bundle --run-id run_rot4"]
    p = [cli._parser().parse_args(shlex.split(c)) for c in commands]
    assert (p[0].command, p[0].gpus, p[0].run_id) == ("check", cli._gpu_list("0,1"), "run_post4")
    # gen-tasks on the default task set and seed: S7h of C3 and C5 over every length, S2 and
    # S7 of C6 over phases 23-24's lengths only
    phases = {ph.number: ph for ph in PHASES}
    for args, combo, phase in ((p[1], "C3", 21), (p[2], "C5", 22), (p[3], "C6", 23)):
        assert (args.command, args.model_id, args.gpus) == (
            "gen-tasks", COMBOS[combo].model.id, cli._gpu_list("0,1"))
        assert args.scenarios == phases[phase].scenarios and phases[phase].combo_id == combo
        assert (args.lengths or LENGTHS) == phases[phase].lengths
        assert (args.tasks_dir, args.seed, args.doc_shift, args.force) == ("tasks", SEED, 0, False)
    assert p[1].lengths is None and p[3].lengths == QWEN_LENGTHS == phases[24].lengths
    assert phases[24].scenarios == phases[23].scenarios == (Scenario.S2, Scenario.S7)
    # the runs: window A 21 on 0,1 / 8090; window B 22,23 then 24 (run_rot4) on 2,3 / 8091
    for args, phases_, gpus, port, run_id in (
            (p[4], "21", "0,1", 8090, "run_post4"), (p[6], "22,23", "2,3", 8091, "run_post4"),
            (p[7], "24", "2,3", 8091, "run_rot4")):
        assert (args.command, args.phases, args.gpus, args.port, args.run_id, args.tasks_dir) == (
            "run", cli._phase_list(phases_), cli._gpu_list(gpus), port, run_id, "tasks")
    assert (p[5].command, p[5].combo, p[5].gpus, p[5].port, p[5].run_id, p[5].kvs) == (
        "dry-run", "C6", cli._gpu_list("2,3"), 8091, "run_post4", None)
    assert [(a.command, a.run_id, a.tasks_dir) for a in p[8:]] == [
        ("bundle", "run_post4", "tasks"), ("bundle", "run_rot4", "tasks")]
    # only phase 24 runs with rotation off
    assert [n for n in (21, 22, 23, 24) if n in ROTATION_OFF_PHASES] == [24]


def test_runbook_step_17_text():
    step = _runbook_step_17()
    # one command per block (paste one line at a time)
    blocks = re.findall(r"^```(\w+)\n(.*?)^```$", step, re.M | re.S)
    assert len(blocks) == len(_step_17_commands()) + len(_step_17_commands("PS> "))
    for lang, body in blocks:
        assert len(body.splitlines()) == 1, body
        assert body.startswith({"bash": "$ ", "powershell": "PS> "}[lang]), body
    assert "**명령은 한 줄씩 붙여 넣는다**" in step
    # the model first (check lists the C6 file), with its URL, size, sha256 and file name
    for needed in (
            "$ curl -fL --retry 3 -O https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/"
            "resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
            "4,683,074,240", COMBOS["C6"].model.gguf_file,
            "65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423"):
        assert needed in step, needed
    cmds = _step_17_commands()
    marks = ("$ git pull", "$ git log -1 --oneline", "$ python -m pytest -q", "$ cd ~/models",
             "$ curl", "$ ls -l", "$ sha256sum", "$ cd ~/memory-cliff", "check --",
             "gen-tasks --model-id gemma3-12b", "gen-tasks --model-id llama32",
             "gen-tasks --model-id qwen25", "run --phases 21 ", "dry-run --combo C6",
             "run --phases 22,23 ", "$ export LLAMA_ATTN_ROT_DISABLE=1", "run --phases 24 ",
             "$ grep -h", "$ unset LLAMA_ATTN_ROT_DISABLE", "bundle --run-id run_post4",
             "bundle --run-id run_rot4", "$ tar xzf")
    found = [next(i for i, c in enumerate(cmds) if m in c) for m in marks]
    assert found == sorted(found), marks
    for m in ("**창 A**", "**창 B**", "PS> mkdir", "analyze-posthoc"):
        assert m in step, m
    assert (step.index("gen-tasks --model-id qwen25") < step.index("**창 A**")
            < step.index("**창 B**") < step.index("PS> mkdir") < step.index("$ tar xzf"))
    # the build date of the Llama 3.2 tasks: `date` just before and after its gen-tasks
    i = cmds.index("$ python -m memcliff gen-tasks --model-id llama32-3b-q4km --scenarios S7h "
                   "--gpus 0,1")
    assert cmds[i - 1] == cmds[i + 1] == "$ date" and cmds.count("$ date") == 2
    assert "Today Date" in step
    # no home values: after each gen-tasks the operator writes down its sha256
    assert "<집 값" not in step and not re.findall(r"`[0-9a-f]{16}`", step)
    gen = [step.index(c) for c in cmds if " gen-tasks " in c]
    ends = gen[1:] + [step.index("**두 창 동시에**")]
    for start, end in zip(gen, ends):
        assert "sha256" in step[start:end] and "적는다" in step[start:end]
    assert "`date` 출력 두 개" in step
    # gen-tasks only while no run starts or resumes, never without --scenarios
    assert "어떤 `run`도 시작하거나 이어서 돌고 있지 않을 때만" in step
    assert "`--scenarios` 없이 돌리지 않는다" in step
    # the windows: rotation unset in both, checked with echo before the first command; window
    # B turns it off for phase 24 only, checks the server log line, then turns it on again
    window_a = step.split("**창 A**", 1)[1].split("**창 B**", 1)[0]
    window_b = step.split("**창 B**", 1)[1].split("**두 창이 모두 끝나면", 1)[0]
    rot = '$ echo "rot=${LLAMA_ATTN_ROT_DISABLE:-unset}"     # rot=unset 이어야 한다'
    rot1 = '$ echo "rot=${LLAMA_ATTN_ROT_DISABLE:-unset}"     # rot=1 이어야 한다'
    assert window_a.splitlines().count(rot) == 1 and window_a.index(rot) < window_a.index(
        "run --phases 21 ")
    assert "약 6.5시간" in window_a and "export" not in window_a
    check = ('$ grep -h "attention rotation force disabled" '
             "results/run_rot4/phase24/server_logs/*.log | head -2")
    marks_b = (rot, "dry-run --combo C6", "run --phases 22,23 ",
               "$ export LLAMA_ATTN_ROT_DISABLE=1", rot1, "run --phases 24 ", check,
               "$ unset LLAMA_ATTN_ROT_DISABLE")
    at = [window_b.index(m) for m in marks_b]
    assert at == sorted(at)
    assert window_b.rindex(rot) > window_b.index("$ unset LLAMA_ATTN_ROT_DISABLE")
    assert "약 4시간" in window_b and "attention rotation force disabled (LLAMA_ATTN_ROT_DISABLE)" \
        in window_b
    assert "`ctx 32768`" in window_b and "`fallback no`" in window_b and "`ok`" in window_b
    for log in ("console_post4_A.log", "console_post4_B.log", "console_rot4_B.log"):
        assert step.count(f"2>&1 | tee -ai results/{log}") == 1, log
    assert "--tasks-dir" not in "\n".join(cmds)
    # the answer checks (step 16) are not applied to batch 4
    assert ("확인 도우미(16단계: `analyze-verify`, `ask`)는 4차 자료에 쓰지 않는다"
            in step)
    # the bundles and the server's batch-4 task folders go to their own home folder
    home = step.split("집 Windows PowerShell에서", 1)[1]
    assert [ln for ln in home.splitlines() if ln.startswith("PS> ")] == [
        r"PS> mkdir E:\memcliff-results\batch4 -Force",
        r"PS> cd E:\memcliff-results\batch4",
        "PS> scp cpsgpu:~/memory-cliff/memcliff_run_post4.tar.gz .",
        "PS> scp cpsgpu:~/memory-cliff/memcliff_run_rot4.tar.gz .",
        "PS> scp -r cpsgpu:~/memory-cliff/tasks/gemma3-12b-q4km .",
        "PS> scp -r cpsgpu:~/memory-cliff/tasks/llama32-3b-q4km .",
        "PS> scp -r cpsgpu:~/memory-cliff/tasks/qwen25-7b-q4km .",
        "PS> Get-FileHash memcliff_run_*.tar.gz -Algorithm SHA256"]
    assert ("집의 분석은 이 서버 사본 과제 폴더 셋을 쓴다. 그 과제 파일의 sha256은 결과 폴더마다 "
            "`job_meta.json`에 적힌 값과 같아야 한다") in home
    # a task sha256 mismatch: every comparison that reads that run is "error"
    assert "그 결과 폴더(`run_post4`나 `run_rot4`)를 읽는 비교가 모두 `error`가 되고" in home
    # the bundles, then the server's task folders into home tasks/ (analyze-posthoc reads
    # ./tasks only): the old Gemma 12B and Llama 3.2 folders moved aside with the sha256 of
    # their task files, which must hold for the copies (batches 1-3 at home unchanged)
    server = "/mnt/e/memcliff-results/batch4"
    assert [ln for ln in home.splitlines() if ln.startswith("$ ")] == [
        *(f"$ tar xzf {server}/memcliff_{r}.tar.gz results/{r}" for r in ("run_post4", "run_rot4")),
        "$ mkdir tasks_before_batch4",
        "$ mv tasks/gemma3-12b-q4km tasks/llama32-3b-q4km tasks_before_batch4/",
        "$ (cd tasks_before_batch4 && sha256sum */*.jsonl > sha256.txt)",
        "$ cp -r " + " ".join(f"{server}/{m}" for m in (
            MODEL["C3"], MODEL["C5"], MODEL["C6"])) + " tasks/",
        "$ (cd tasks && sha256sum -c ../tasks_before_batch4/sha256.txt)"]
    assert "`FAILED`가 한 줄이라도 나오면 백업에서 되돌리고" in home
    assert "`analyze-posthoc`를 돌리지 않는다" in home
    assert "묶음 안의 `tasks/*/manifest.json`은 풀지 않는다" in home
    assert home.index("$ (cd tasks && sha256sum -c") < home.index("analyze-posthoc`로 비교한다")
    # gen-tasks without --lengths: the given scenarios at all 8 lengths
    assert "`--lengths`만 없으면 S2·S7을 8길이로 모두 만들고" in step
    # phase 24 under run_rot4 only; C6 status lines show ctx_used 32768
    assert "**단계 24는 반드시 `--run-id run_rot4`로 돌린다.**" in window_b
    assert '`"status": "ok", "ctx_used": 32768, "oom_lengths": []`이면 맞다' in window_b


# ---------------------------------------------------------------- batch 5
def _batch_5_part(heading: str) -> str:
    plan = (ROOT / "docs" / "posthoc_plan.md").read_text(encoding="utf-8")
    section = plan.split("\n## 5차 사후 탐색 (2026-11-23)", 1)[1].split("\n## ", 1)[0]
    return section.split(f"\n### {heading}", 1)[1].split("\n### ", 1)[0]


BATCH5_IDS = ["gemma_q4_vs_f16_S6", "gemma_q4_vs_f16_S8", "llama8b_q4_vs_f16_S8"]
BATCH5_KEYS = ["plan", "exploratory", "method", "holm", "interim", "interim_reasons",
               "status_counts", "comparisons", "tables", "reference", "errors_problems"]
BATCH5_TABLES = {"comparisons": "comparisons_batch5.csv",
                 "success_by_length": "success_by_length_batch5.csv",
                 "errors_by_length": "errors_by_length_batch5.csv",
                 "reference_by_length": "reference_by_length_batch5.csv"}
ERROR_COLS = ["run_id", "job", "combo", "kv", "scenario", "length", "n_valid", *S8_ERROR_KINDS]


def test_batch_5_comparisons_are_the_plan_table():
    batch5 = posthoc.POSTHOC_BATCH5_COMPARISONS
    phases = {f"phase{p.number}": p for p in PHASES}
    rows = [[c.strip() for c in line.strip("|").split("|")]
            for line in _batch_5_part("비교 목록").splitlines() if line.startswith("| `")]
    family = {"주": "primary", "보조": "secondary"}
    # the plan's table names no lengths: a side pairs over those of its phase (all eight)
    expected = [(cid.strip("`"), family[fam],
                 *(replace(s, lengths=phases[s.job].lengths) for s in map(_plan_side, (a, b))))
                for cid, fam, a, b in rows]
    assert [(c.id, c.family, c.a, c.b) for c in batch5] == expected
    assert [c.id for c in batch5] == BATCH5_IDS and {c.family for c in batch5} == {"primary"}
    assert not ({c.id for c in batch5} & {c.id for c in (
        *POSTHOC_COMPARISONS, *POSTHOC_BATCH3_COMPARISONS, *POSTHOC_BATCH4_COMPARISONS)})
    assert posthoc.POST5_RUN_ID == "run_post5"
    assert "8길이 × 25 = 200쌍" in _batch_5_part("비교 목록")
    # every side names its phase (25-27) as config.PHASES defines it: combo, the KV condition
    # (A q4_0-q4_0, B f16-f16), its scenario and lengths, the default task folder, rotation on
    for c in batch5:
        assert (c.a.kv, c.b.kv) == (Q4, F16)
        for side in (c.a, c.b):
            ph = phases[side.job]
            assert ph.number in (25, 26, 27) and ph.number in POSTHOC_PHASES
            assert ph.number not in ROTATION_OFF_PHASES
            assert side.combo == ph.combo_id and side.kv in {kv.label for kv in ph.kvs}
            assert side.scenarios == tuple(sc.value for sc in ph.scenarios)
            assert side.lengths == ph.lengths == LENGTHS
            assert (side.run_id, side.tasks_dir, side.rotation) == ("run_post5", "tasks", "on")


def test_batch_5_reference_sides():
    # 5차 읽기 규칙 1 and 3: the synthetic hash tasks (S3: Llama 8B run1 phase 1, Gemma 12B
    # phase 4; Gemma's S7h: run_post4 phase 21) and Llama 8B's S6 (run1 phase 5), beside batch 5
    assert posthoc.BATCH5_REFERENCE_SIDES == (
        Side("run1", "phase1", "C1", F16, ("S3",), "tasks", "on"),
        Side("run1", "phase4", "C3", F16, ("S3",), "tasks", "on"),
        Side("run_post4", "phase21", "C3", F16, ("S7h",), "tasks", "on"),
        Side("run1", "phase5", "C1", F16, ("S6",), "tasks", "on"),
        Side("run1", "phase5", "C1", Q4, ("S6",), "tasks", "on"))
    phases = {f"phase{p.number}": p for p in PHASES}
    for side in posthoc.BATCH5_REFERENCE_SIDES:
        ph = phases[side.job]
        assert side.combo == ph.combo_id and side.kv in {kv.label for kv in ph.kvs}
        assert side.scenarios[0] in {sc.value for sc in ph.scenarios}


S6_ANSWER, S6_WRONG = "203.0.113.7", "198.51.100.9"
S8_ANSWER = hashlib.sha256(b"s8 answer").hexdigest()         # lowercase, as tasks hold it
S8_DISTRACTOR = hashlib.sha256(b"s8 distractor").hexdigest().upper()
S8_SHA1, S8_MD5 = "A1" * 20, "B2" * 16                        # of the answer line
S8_OTHER_SHA1 = "D4" * 20                                     # of another line
S8_PROMPT = "<user>" + "\n".join((
    f"EventID=1 Image=C:\\x.exe Hashes=SHA1={S8_OTHER_SHA1},SHA256={S8_DISTRACTOR}",
    f"EventID=1 Image=C:\\a.exe Hashes=SHA1={S8_SHA1},MD5={S8_MD5},SHA256={S8_ANSWER.upper()}",
)) + "\n\nWhat is the SHA256 hash of the process C:\\a.exe ...? Answer with the exact value " \
     "only.</user>"
S8_DISTRACTORS = (S8_DISTRACTOR.lower(),)
# an output of each kind of sysmon.S8_ERROR_KINDS
S8_OUTPUT = {"correct": S8_ANSWER.upper(), "refusal": "I could not find that process.",
             "matched_distractor": S8_DISTRACTOR, "other_hash_same_line": S8_SHA1,
             "in_document": S8_OTHER_SHA1,
             "partial": S8_ANSWER[:-1] + ("0" if S8_ANSWER[-1] != "0" else "1"),
             "fabricated": "deadbeef"}


def write_batch_5_tasks(tasks_dir: Path, files: dict[str, dict[str, str]]) -> None:
    """The batch-5 task files of the default task folder, added to `files` and the manifests:
    S6 and S8 of C3 (next to its other files), S8 of C1, over the eight lengths."""
    for combo, scenarios in (("C3", ("S6", "S8")), ("C1", ("S8",))):
        model = MODEL[combo]
        manifest = files.setdefault(model, {})
        for sc in scenarios:
            prompt, answer, distractors = (("prompt", S6_ANSWER, ()) if sc == "S6"
                                           else (S8_PROMPT, S8_ANSWER, S8_DISTRACTORS))
            tasks = [Task(task_key(model, Scenario(sc), n, d, r), model, Scenario(sc), n, d, r,
                          prompt, n, answer, distractors) for n, d, r in CELLS]
            manifest[f"{sc}.jsonl"] = write_tasks(tasks, tasks_dir / model / f"{sc}.jsonl")
        (tasks_dir / model / "manifest.json").write_text(json.dumps(manifest, sort_keys=True))


RIGHT = lambda n, d, r: "correct"


def b5_grid(combo: str, kv: str, sc: str, kind=RIGHT) -> list[dict]:
    """The records of one batch-5 condition; kind(n, d, r) names the answer: an
    S8_ERROR_KINDS for S8, "correct" or anything else (a wrong address) for S6."""
    model = MODEL[combo]

    def output(n, d, r):
        if sc == "S6":
            return S6_ANSWER if kind(n, d, r) == "correct" else S6_WRONG
        return S8_OUTPUT[kind(n, d, r)]
    return [{"trial": trial_key(combo, kv, Scenario(sc), n, d, r),
             "task_key": task_key(model, Scenario(sc), n, d, r), "combo": combo, "kv": kv,
             "model_id": model, "scenario": sc, "length": n, "depth_idx": d, "rep": r,
             "output": output(n, d, r), "valid": True, "failure": None, "ctx": 131072,
             "n_predict": 160 if sc == "S8" else 64}
            for n, d, r in CELLS]


# Gemma (C3) S8 f16-f16: at 2048 rep 0 refuses, rep 1 answers the distractor; at the longest
# length reps 0-3 give the other wrong kinds; q4_0-q4_0: the same, and rep 4 answers the
# distractor at every length (40 more wrong, c = 40). Llama (C1) S8 q4_0-q4_0: every trial of
# the longest length fabricated (c = 25). Gemma S6 q4_0-q4_0: depth 0 of the longest length
# wrong (c = 5).
def gemma_s8_f16(n, d, r):
    if n == 2048:
        return {0: "refusal", 1: "matched_distractor"}.get(r, "correct")
    if n == LONGEST:
        return {0: "other_hash_same_line", 1: "in_document", 2: "partial",
                3: "fabricated"}.get(r, "correct")
    return "correct"


GEMMA_S8_Q4 = lambda n, d, r: "matched_distractor" if r == 4 else gemma_s8_f16(n, d, r)
LLAMA_S8_Q4 = lambda n, d, r: "fabricated" if n == LONGEST else "correct"
GEMMA_S6_Q4 = lambda n, d, r: "wrong" if n == LONGEST and d == 0 else "correct"
# (job, combo, kv) -> the kind of each cell
B5_S8_KINDS = {("phase26", "C3", F16): gemma_s8_f16, ("phase26", "C3", Q4): GEMMA_S8_Q4,
               ("phase27", "C1", F16): RIGHT, ("phase27", "C1", Q4): LLAMA_S8_Q4}


def write_batch_5_runs(results: Path, files: dict) -> None:
    """run_post5 phases 25-27 (rotation on)."""
    post5 = results / "run_post5"
    write_job(post5 / "phase25", b5_grid("C3", F16, "S6") + b5_grid("C3", Q4, "S6", GEMMA_S6_Q4),
              files)
    for job, combo in (("phase26", "C3"), ("phase27", "C1")):
        write_job(post5 / job, [rec for kv in (F16, Q4)
                                for rec in b5_grid(combo, kv, "S8", B5_S8_KINDS[(job, combo, kv)])],
                  files)


def b5_world(world, tmp_path) -> tuple[Path, dict]:
    """Batch 5's task files and runs, run1 phase 1 (C1 f16-f16 S3 wrong at 2048 rep 0) and
    batch 4's (run_post4 phase 21: C3 f16-f16 S7h): two of the five reference sides."""
    results, files = world
    write_batch_5_tasks(tmp_path / "tasks", files)
    write_batch_5_runs(results, files)
    write_job(results / "run1" / "phase1",
              grid("C1", F16, ["S1", "S2", "S3"], wrong=lambda sc, n, d, r: (sc, n, r) == (
                  "S3", 2048, 0)), files)
    write_batch_4_tasks(tmp_path / "tasks", files)
    write_batch_4_runs(results, files)
    return results, files


def test_batch_5_outputs_of_each_kind():
    # the fixture's outputs are of the kind they name (sysmon.s8_error_kind)
    assert {k: s8_error_kind(S8_PROMPT, S8_ANSWER, S8_DISTRACTORS, o)
            for k, o in S8_OUTPUT.items()} == {k: k for k in S8_ERROR_KINDS}


def test_batch_5_pairs_holm_and_tables(world, tmp_path):
    b5_world(world, tmp_path)
    s = run(tmp_path)
    b5 = s["batch5"]
    assert list(b5) == BATCH5_KEYS
    rows = BY_ID(b5)
    assert list(rows) == BATCH5_IDS
    assert b5["status_counts"] == {"ok": 3, "not run": 0, "error": 0}
    assert not posthoc.has_errors(s)
    # 8 lengths x 25 slots = 200 pairs each, q4_0-q4_0 (A) wrong where f16-f16 (B) is right
    for cid, c in zip(BATCH5_IDS, (5, 40, 25)):
        r = rows[cid]
        assert (r["n_pairs"], r["n_expected"], r["n_slots"], r["b"], r["c"]) == (200, 200, 25, 0, c)
        assert r["lengths"] == list(LENGTHS) and r["paired_by"] == ["length", "depth_idx", "rep"]
        assert (r["side_a"]["rotation"], r["side_b"]["rotation"]) == ("on", "on")
    g8 = rows["gemma_q4_vs_f16_S8"]
    d = [-8 if rep == 4 else 0 for _ in range(len(DEPTHS)) for rep in range(REPS)]
    assert g8["p"] == pytest.approx(sign_flip_p(d))
    assert (g8["diff_ci_low"], g8["diff_ci_high"]) == pytest.approx(slot_bootstrap_ci(d, [8] * 25))
    assert (g8["rate_a"], g8["rate_b"], g8["diff"]) == pytest.approx((130 / 200, 170 / 200, -0.2))
    # distractor answers: S8 counts another line's SHA256 (2048 rep 1; q4 rep 4 everywhere);
    # S6 has none
    assert (g8["side_a"]["n_matched_distractor"], g8["side_b"]["n_matched_distractor"]) == (45, 5)
    assert rows["gemma_q4_vs_f16_S6"]["side_a"]["n_matched_distractor"] == 0
    # Holm over the 3 primary comparisons of batch 5 alone; complete: not interim
    assert b5["holm"] == {"family": "primary", "alpha": 0.05, "n_tests": 3, "ids": BATCH5_IDS,
                          "ids_p_one": []}
    assert [rows[i]["holm_p"] for i in BATCH5_IDS] == pytest.approx(
        holm([rows[i]["p"] for i in BATCH5_IDS]))
    assert all(rows[i]["holm_below_alpha"] == (rows[i]["holm_p"] < 0.05) for i in BATCH5_IDS)
    assert (b5["interim"], b5["interim_reasons"]) == (False, [])
    # the other batches keep their own families
    assert (s["holm"]["n_tests"], s["batch3"]["holm"]["n_tests"],
            s["batch4"]["holm"]["n_tests"]) == (9, 5, 6)
    assert s["batch4"]["status_counts"]["ok"] == 8
    assert b5["plan"] == "docs/posthoc_plan.md, 5차 사후 탐색 (2026-11-23)"
    assert b5["exploratory"] is True and b5["tables"] == BATCH5_TABLES
    for key in ("errors_by_length", "errors_problems", "reference", "verifier", "holm"):
        assert key in b5["method"], key
    assert "not applied to batch 5" in b5["method"]["verifier"]
    out = tmp_path / "out"
    # comparisons_batch5.csv: as batch 4's (with the lengths)
    with open(out / "comparisons_batch5.csv") as f:
        assert next(csv.reader(f)) == [*posthoc.COMPARISON_COLS, "lengths"]
    with open(out / "comparisons_batch5.csv") as f:
        csv_rows = {row["id"]: row for row in csv.DictReader(f)}
    assert list(csv_rows) == BATCH5_IDS
    assert (csv_rows["gemma_q4_vs_f16_S8"]["c"], csv_rows["gemma_q4_vs_f16_S8"]["lengths"]) == (
        "40", " ".join(map(str, LENGTHS)))
    # success_by_length_batch5.csv: 3 phases x 2 conditions x 8 lengths
    with open(out / "success_by_length_batch5.csv") as f:
        lengths = list(csv.DictReader(f))
    assert list(lengths[0]) == list(posthoc.LENGTH_COLS)
    success = {(x["job"], x["kv"], x["scenario"], int(x["length"])): x for x in lengths}
    assert len(success) == len(lengths) == 3 * 2 * 8
    assert success[("phase26", Q4, "S8", 2048)]["n_matched_distractor"] == "10"
    assert success[("phase26", F16, "S8", LONGEST)]["k"] == "5"
    assert {x["n_matched_distractor"] for x in lengths if x["scenario"] == "S6"} == {"0"}
    # errors_by_length_batch5.csv: each S8 side per length, its valid trials by kind (the sum
    # is n_valid; correct is k of success_by_length_batch5.csv)
    with open(out / "errors_by_length_batch5.csv") as f:
        assert next(csv.reader(f)) == ERROR_COLS
    with open(out / "errors_by_length_batch5.csv") as f:
        errors = list(csv.DictReader(f))
    got = {(x["job"], x["combo"], x["kv"], int(x["length"])):
           {k: int(x[k]) for k in ("n_valid", *S8_ERROR_KINDS)} for x in errors}
    assert len(got) == len(errors) == 4 * 8
    assert {(x["run_id"], x["scenario"]) for x in errors} == {("run_post5", "S8")}
    for (job, combo, kv), kind in B5_S8_KINDS.items():
        for n in LENGTHS:
            want = Counter(kind(n, dd, r) for dd in range(len(DEPTHS)) for r in range(REPS))
            counts = got[(job, combo, kv, n)]
            assert counts == {"n_valid": 25, **{k: want[k] for k in S8_ERROR_KINDS}}, (job, kv, n)
            assert sum(counts[k] for k in S8_ERROR_KINDS) == counts["n_valid"]
            assert str(counts["correct"]) == success[(job, kv, "S8", n)]["k"]
    assert got[("phase26", "C3", F16, LONGEST)] == {
        "n_valid": 25, "correct": 5, "refusal": 0, "matched_distractor": 0,
        "other_hash_same_line": 5, "in_document": 5, "partial": 5, "fabricated": 5}
    assert b5["errors_problems"] == []
    # the reference sides: the two read are in reference_by_length_batch5.csv, the three not
    # run are left out with their status kept
    assert b5["reference"] == [
        {"run_id": "run1", "phase": 1, "combo": "C1", "kv": F16, "scenario": "S3",
         "status": "ok", "detail": None},
        {"run_id": "run1", "phase": 4, "combo": "C3", "kv": F16, "scenario": "S3",
         "status": "not run", "detail": "run1/phase4 not found"},
        {"run_id": "run_post4", "phase": 21, "combo": "C3", "kv": F16, "scenario": "S7h",
         "status": "ok", "detail": None},
        {"run_id": "run1", "phase": 5, "combo": "C1", "kv": F16, "scenario": "S6",
         "status": "not run", "detail": "run1/phase5 not found"},
        {"run_id": "run1", "phase": 5, "combo": "C1", "kv": Q4, "scenario": "S6",
         "status": "not run", "detail": "run1/phase5 not found"}]
    with open(out / "reference_by_length_batch5.csv") as f:
        reference = list(csv.DictReader(f))
    assert list(reference[0]) == list(posthoc.LENGTH_COLS)
    ref = {(x["run_id"], x["job"], x["kv"], x["scenario"], int(x["length"])): x
           for x in reference}
    assert len(ref) == len(reference) == 2 * 8
    assert {k[:4] for k in ref} == {("run1", "phase1", F16, "S3"),
                                    ("run_post4", "phase21", F16, "S7h")}
    assert (ref[("run1", "phase1", F16, "S3", 2048)]["k"],
            ref[("run1", "phase1", F16, "S3", 4096)]["k"]) == ("20", "25")
    assert ref[("run_post4", "phase21", F16, "S7h", 2048)]["n_matched_distractor"] == "1"
    # the console: batch 5 under its own heading, after batch 4's lines
    lines = posthoc.report_lines(s, out)
    head = next(x for x in lines if x.startswith("post-hoc batch 5 ("))
    assert head.startswith("post-hoc batch 5 (docs/posthoc_plan.md, 5차 사후 탐색 (2026-11-23); "
                           "exploratory, its own Holm family): ")
    assert "Holm over the 3 primary comparisons of batch 5" in head
    assert "not applied to batch 5" in head
    assert lines.index(head) > max(i for i, x in enumerate(lines)
                                   if x.startswith(("post-hoc batch 4 (", "  qwen_")))
    gline = next(x for x in lines if x.startswith("  gemma_q4_vs_f16_S8: "))
    assert gline.startswith("  gemma_q4_vs_f16_S8: ok, diff -0.200 [")
    assert "pairs 200/200, b 0 c 40" in gline
    assert not any(x.startswith("batch 5 interim") for x in lines)
    kinds = next(x for x in lines if x.startswith("batch 5 S8 answers by kind"))
    assert "errors_by_length_batch5.csv" in kinds and "4 of 4 S8 sides" in kinds
    refs = next(x for x in lines if x.startswith("batch 5 reference"))
    assert ("reference_by_length_batch5.csv" in refs and "run1/phase1 C1 f16-f16 S3 ok" in refs
            and "run1/phase4 C3 f16-f16 S3 not run" in refs)
    assert ("comparisons_batch4.csv, success_by_length_batch4.csv, comparisons_batch5.csv, "
            "success_by_length_batch5.csv, errors_by_length_batch5.csv, "
            "reference_by_length_batch5.csv, comparisons_batch6.csv") in lines[-1]


def test_batch_5_interim_and_errors(world, tmp_path):
    results, _ = b5_world(world, tmp_path)
    # phase 26 run with rotation off: its comparison is an error, counted as p = 1
    set_env(results / "run_post5" / "phase26", ROT_OFF)
    s = run(tmp_path)
    b5 = s["batch5"]
    rows = BY_ID(b5)
    assert (rows["gemma_q4_vs_f16_S8"]["status"], rows["gemma_q4_vs_f16_S8"]["detail"]) == (
        ERROR, "rotation mismatch: run_post5/phase26 ran with attention rotation off "
               "(LLAMA_ATTN_ROT_DISABLE=1), this comparison needs it on [A, B]")
    assert b5["holm"]["ids_p_one"] == ["gemma_q4_vs_f16_S8"]
    assert (b5["interim"], b5["interim_reasons"]) == (True, ["gemma_q4_vs_f16_S8 error"])
    p = [1.0 if i == "gemma_q4_vs_f16_S8" else rows[i]["p"] for i in BATCH5_IDS]
    assert [rows[i]["holm_p"] for i in (BATCH5_IDS[0], BATCH5_IDS[2])] == pytest.approx(
        [holm(p)[0], holm(p)[2]])
    assert rows["gemma_q4_vs_f16_S8"]["holm_p"] is None
    assert posthoc.has_errors(s)
    # the S8 sides not read give no error-kind rows; errors_problems says why
    with open(tmp_path / "out" / "errors_by_length_batch5.csv") as f:
        errors = list(csv.DictReader(f))
    assert {x["job"] for x in errors} == {"phase27"} and len(errors) == 2 * 8
    detail = rows["gemma_q4_vs_f16_S8"]["detail"].rsplit(" [", 1)[0]
    assert b5["errors_problems"] == [
        {"run_id": "run_post5", "job": "phase26", "combo": "C3", "kv": kv, "scenario": "S8",
         "status": ERROR, "problem": detail} for kv in (Q4, F16)]
    lines = posthoc.report_lines(s, tmp_path / "out")
    assert ("batch 5 interim: 1 of 3 primary comparisons not ok or short of pairs "
            "(gemma_q4_vs_f16_S8 error); every batch-5 Holm p may change once they are "
            "complete") in lines
    kinds = next(x for x in lines if x.startswith("batch 5 S8 answers by kind"))
    assert "2 of 4 S8 sides" in kinds and "run_post5/phase26 C3 q4_0-q4_0: error" in kinds
    # rotation on again; three Llama q4_0-q4_0 trials missing: ok, short of pairs, interim
    set_env(results / "run_post5" / "phase26", {})
    answers = results / "run_post5" / "phase27" / f"answers_C1_{Q4}.jsonl"
    answers.write_text("\n".join(answers.read_text().splitlines()[3:]) + "\n")
    s = run(tmp_path)
    r = BY_ID(s["batch5"])["llama8b_q4_vs_f16_S8"]
    assert (r["status"], r["n_pairs"], r["n_expected"], r["dropped_invalid_or_missing"]) == (
        OK, 197, 200, 3)
    assert s["batch5"]["interim_reasons"] == ["llama8b_q4_vs_f16_S8 pairs 197/200"]
    assert not posthoc.has_errors(s)
    with open(tmp_path / "out" / "errors_by_length_batch5.csv") as f:
        errors = {(x["job"], x["kv"], int(x["length"])): x for x in csv.DictReader(f)}
    assert errors[("phase27", Q4, 2048)]["n_valid"] == "22"     # the first three cells
    assert errors[("phase27", Q4, 2048)]["correct"] == "22"
    # every Llama q4_0-q4_0 trial invalid: no pairs (an error), and that side, read without
    # problem, gives no rows for want of a valid trial
    answers.write_text("".join(json.dumps({**json.loads(line), "valid": False}) + "\n"
                               for line in answers.read_text().splitlines()))
    s = run(tmp_path)
    assert BY_ID(s["batch5"])["llama8b_q4_vs_f16_S8"]["status"] == ERROR
    assert s["batch5"]["errors_problems"] == [
        {"run_id": "run_post5", "job": "phase27", "combo": "C1", "kv": Q4, "scenario": "S8",
         "status": OK, "problem": "no valid trial"}]
    kinds = next(x for x in posthoc.report_lines(s, tmp_path / "out")
                 if x.startswith("batch 5 S8 answers by kind"))
    assert "3 of 4 S8 sides" in kinds and "phase27 C1 q4_0-q4_0: no valid trial" in kinds


def test_batch_5_error_kinds_need_the_task_file(world, tmp_path, monkeypatch):
    results, files = b5_world(world, tmp_path)
    s8_gemma = tmp_path / "tasks" / MODEL["C3"] / "S8.jsonl"
    # Gemma's S8 task file gone: run_post5 cannot be scored (its comparisons are errors), no S8
    # side gives rows, and errors_problems names each with the reason
    s8_gemma.unlink()
    s = run(tmp_path)
    assert s["batch5"]["status_counts"] == {"ok": 0, "not run": 0, "error": 3}
    problems = s["batch5"]["errors_problems"]
    assert [(p["job"], p["kv"], p["status"]) for p in problems] == [
        ("phase26", Q4, ERROR), ("phase26", F16, ERROR), ("phase27", Q4, ERROR),
        ("phase27", F16, ERROR)]
    assert all(f"{s8_gemma} not found" in p["problem"] for p in problems)
    with open(tmp_path / "out" / "errors_by_length_batch5.csv") as f:
        assert list(csv.reader(f)) == [ERROR_COLS]
    write_batch_5_tasks(tmp_path / "tasks", files)
    # read for the error kinds after load_all scored the trials: a task file without some of
    # the trials' tasks (Llama's at the longest length) gives that side no rows
    real = posthoc.read_tasks
    monkeypatch.setattr(posthoc, "read_tasks", lambda path: [
        t for t in real(path) if not (t.model_id == MODEL["C1"] and t.length == LONGEST)])
    s = run(tmp_path)
    assert s["batch5"]["status_counts"] == {"ok": 3, "not run": 0, "error": 0}
    s8_llama = tmp_path / "tasks" / MODEL["C1"] / "S8.jsonl"
    assert s["batch5"]["errors_problems"] == [
        {"run_id": "run_post5", "job": "phase27", "combo": "C1", "kv": kv, "scenario": "S8",
         "status": OK, "problem": f"25 task keys of its valid trials are not in {s8_llama} "
                                  f"(first: {task_key(MODEL['C1'], Scenario.S8, LONGEST, 0, 0)})"}
        for kv in (Q4, F16)]
    with open(tmp_path / "out" / "errors_by_length_batch5.csv") as f:
        assert {x["job"] for x in csv.DictReader(f)} == {"phase26"}
    assert not posthoc.has_errors(s)       # descriptive: not an error status
    lines = posthoc.report_lines(s, tmp_path / "out")
    kinds = next(x for x in lines if x.startswith("batch 5 S8 answers by kind"))
    assert "2 of 4 S8 sides" in kinds and "25 task keys of its valid trials" in kinds
    # a task file that cannot be read: the same, read once per file

    def unreadable(path):
        calls.append(path)
        raise ValueError("not JSON")
    calls = []
    monkeypatch.setattr(posthoc, "read_tasks", unreadable)
    s = run(tmp_path)
    assert [p["problem"] for p in s["batch5"]["errors_problems"]] == [
        f"{s8_gemma} cannot be read: not JSON"] * 2 + [f"{s8_llama} cannot be read: not JSON"] * 2
    assert calls == [s8_gemma, s8_llama]


def test_batch_1_4_outputs_do_not_change_with_batch_5(world, tmp_path):
    results, files = world
    sets = write_rep_sets(tmp_path)
    write_job(results / "run1" / "phase9",
              grid("C3", F16, ["S1"], wrong=lambda sc, n, d, r: n == 2048 and d == 0), files)
    write_job(results / "run_post" / "phase10",
              grid("C3", Q8, ["S1"], wrong=lambda sc, n, d, r: n >= 65536 and d < 2), files)
    for folder, (q4_wrong, f16_wrong) in REP_WRONG.items():
        write_rep_job(results, folder, sets[folder], q4_wrong, f16_wrong)
    c4 = write_model_tasks(tmp_path / "tasks", "C4", ("S1",))
    write_job(results / "run_post3" / "phase17", grid("C4", F16, ["S1"]) + grid("C4", Q4, ["S1"]),
              c4)
    write_memory(results / "run_post3", "C4", [mem_point("C4", F16, c, 5000 + c // 8)
                                               for c in (4096, 67584)])
    write_batch_4_tasks(tmp_path / "tasks", files)
    write_batch_4_runs(results, files)
    before = analyze_posthoc(results, tmp_path / "before", base_dir=tmp_path)
    assert before["batch5"]["status_counts"] == {"ok": 0, "not run": 3, "error": 0}
    assert before["batch4"]["status_counts"] == {"ok": 8, "not run": 0, "error": 0}
    # batch 5: its task files (S6 and S8 join the C3 folder, S8 the C1 folder; the manifests
    # rewritten) and runs
    write_batch_5_tasks(tmp_path / "tasks", files)
    write_batch_5_runs(results, files)
    after = analyze_posthoc(results, tmp_path / "after", base_dir=tmp_path)
    assert after["batch5"]["status_counts"] == {"ok": 3, "not run": 0, "error": 0}
    # every key of batches 1-4 (and the memory curves) in its place and unchanged; batch 5 last
    # (then batch 6)
    keys = BATCH12_KEYS + ["batch3", "memory_curves", "batch4"]
    assert list(before) == list(after) == keys + ["batch5", "batch6"]
    for key in keys[1:]:
        assert after[key] == before[key], key
    assert "run_post5" not in after["memory_curves"]["run_ids"]
    tables = ("comparisons.csv", "success_by_length.csv", "comparisons_batch3.csv",
              "success_by_length_batch3.csv", "comparisons_batch4.csv",
              "success_by_length_batch4.csv")
    for name in tables:
        assert (tmp_path / "before" / name).read_bytes() == (tmp_path / "after" / name).read_bytes()
    # without batch 5 the same, its block empty
    alone = analyze_posthoc(results, tmp_path / "alone", base_dir=tmp_path, batch5=())
    assert {k: alone[k] for k in keys[1:]} == {k: after[k] for k in keys[1:]}
    assert alone["batch5"]["comparisons"] == [] and alone["batch5"]["holm"]["n_tests"] == 0
    for name in tables:
        assert (tmp_path / "alone" / name).read_bytes() == (tmp_path / "after" / name).read_bytes()
    # the console of batches 1-4: the same lines before batch 5's (the files written aside)
    before_lines = posthoc.report_lines(before, tmp_path / "out")
    after_lines = posthoc.report_lines(after, tmp_path / "out")
    head = next(i for i, x in enumerate(after_lines) if x.startswith("post-hoc batch 5 ("))
    assert after_lines[:head] == before_lines[:head]
    assert not any(x.startswith("post-hoc batch 5 (") for x in after_lines[:head])


def test_has_errors_counts_batch_5():
    base = {"comparisons": [], "f16_rotation_check": {"status": OK}}
    row = lambda status: {"id": "x", "status": status}
    assert not posthoc.has_errors({**base, "batch5": {"comparisons": [row(OK), row(NOT_RUN)]}})
    assert posthoc.has_errors({**base, "batch5": {"comparisons": [row(OK), row(ERROR)]}})
    # the descriptive parts of batch 5 (reference sides, errors_problems) are no error status
    assert not posthoc.has_errors({**base, "batch5": {
        "comparisons": [], "reference": [{"status": ERROR}],
        "errors_problems": [{"status": ERROR}]}})
    assert not posthoc.has_errors(base)                  # a summary without batch 5


# ---------------------------------------------------------------- batch 6
def _batch_6_part(heading: str) -> str:
    plan = (ROOT / "docs" / "posthoc_plan.md").read_text(encoding="utf-8")
    section = plan.split("\n## 6차 사후 탐색 (2026-11-26)", 1)[1].split("\n## ", 1)[0]
    return section.split(f"\n### {heading}", 1)[1].split("\n### ", 1)[0]


BATCH6_IDS = ["gemma_k8v4_vs_f16_S8", "gemma_k8v4_vs_q4_S8", "gemma_k8v4_vs_f16_S6",
              "gemma_k8v4_vs_q4_S6"]
BATCH6_KEYS = ["plan", "exploratory", "method", "holm", "interim", "interim_reasons",
               "status_counts", "comparisons", "tables", "errors_problems"]
BATCH6_TABLES = {"comparisons": "comparisons_batch6.csv",
                 "success_by_length": "success_by_length_batch6.csv",
                 "errors_by_length": "errors_by_length_batch6.csv"}
K8V4 = "q8_0-q4_0"
# Gemma (C3) K8V4 (run_post6) on batch 5's task files. S8 (phase 28): as batch 5's f16-f16,
# but rep 4 answers the distractor from 65536 tokens on (15 wrong where f16-f16 is right, c =
# 15; right below 65536 where q4_0-q4_0's rep 4 is wrong, b = 25). S6 (phase 29): wrong at
# depth 0, reps 0-1 of the longest length (c = 2 against f16-f16; b = 3 against q4_0-q4_0,
# wrong there at all five reps)
GEMMA_S8_K8V4 = lambda n, d, r: ("matched_distractor" if r == 4 and n >= 65536
                                 else gemma_s8_f16(n, d, r))
GEMMA_S6_K8V4 = lambda n, d, r: "wrong" if n == LONGEST and d == 0 and r < 2 else "correct"


def write_batch_6_runs(results: Path, files: dict, **meta) -> None:
    """run_post6 phases 28 (S8) and 29 (S6): C3 q8_0-q4_0, rotation on, on batch 5's task files
    (job_meta.json records their sha256, as a run on the server's copy would)."""
    post6 = results / "run_post6"
    write_job(post6 / "phase28", b5_grid("C3", K8V4, "S8", GEMMA_S8_K8V4), files, **meta)
    write_job(post6 / "phase29", b5_grid("C3", K8V4, "S6", GEMMA_S6_K8V4), files, **meta)


def b6_world(world, tmp_path) -> tuple[Path, dict]:
    """Batch 5's world (b5_world: its task files and run_post5) and batch 6's run_post6."""
    results, files = b5_world(world, tmp_path)
    write_batch_6_runs(results, files)
    return results, files


def test_batch_6_comparisons_are_the_plan_table():
    batch6 = posthoc.POSTHOC_BATCH6_COMPARISONS
    phases = {f"phase{p.number}": p for p in PHASES}
    rows = [[c.strip() for c in line.strip("|").split("|")]
            for line in _batch_6_part("비교 목록").splitlines() if line.startswith("| `")]
    family = {"주": "primary", "보조": "secondary"}
    # the plan's table names no lengths: a side pairs over those of its phase (all eight)
    expected = [(cid.strip("`"), family[fam],
                 *(replace(s, lengths=phases[s.job].lengths) for s in map(_plan_side, (a, b))))
                for cid, fam, a, b in rows]
    assert [(c.id, c.family, c.a, c.b) for c in batch6] == expected
    assert [c.id for c in batch6] == BATCH6_IDS and {c.family for c in batch6} == {"primary"}
    assert not ({c.id for c in batch6} & {c.id for c in (
        *POSTHOC_COMPARISONS, *POSTHOC_BATCH3_COMPARISONS, *POSTHOC_BATCH4_COMPARISONS,
        *posthoc.POSTHOC_BATCH5_COMPARISONS)})
    assert posthoc.POST6_RUN_ID == "run_post6"
    assert "8길이 × 25 = 200쌍" in _batch_6_part("비교 목록")
    assert "같은 과제 파일이어야 한다" in _batch_6_part("비교 목록")
    # A: K8V4 of phases 28 (S8) and 29 (S6) of run_post6, as config.PHASES defines them
    for c in batch6:
        ph = phases[c.a.job]
        assert ph.number in (28, 29) and ph.number in POSTHOC_PHASES
        assert ph.number not in ROTATION_OFF_PHASES
        assert (c.a.combo, c.a.kv) == (ph.combo_id, K8V4) == ("C3", ph.kvs[0].label)
        assert c.a.scenarios == tuple(sc.value for sc in ph.scenarios)
        assert c.a.lengths == ph.lengths == LENGTHS
        assert (c.a.run_id, c.a.tasks_dir, c.a.rotation) == ("run_post6", "tasks", "on")
    # B: batch 5's sides of the same scenario (run_post5 phases 26 and 25), not run again
    b5 = {c.id: c for c in posthoc.POSTHOC_BATCH5_COMPARISONS}
    assert [c.b for c in batch6] == [b5["gemma_q4_vs_f16_S8"].b, b5["gemma_q4_vs_f16_S8"].a,
                                     b5["gemma_q4_vs_f16_S6"].b, b5["gemma_q4_vs_f16_S6"].a]
    assert [(c.b.run_id, c.b.job, c.b.kv) for c in batch6] == [
        ("run_post5", "phase26", F16), ("run_post5", "phase26", Q4),
        ("run_post5", "phase25", F16), ("run_post5", "phase25", Q4)]


def test_batch_6_pairs_holm_and_tables(world, tmp_path):
    b6_world(world, tmp_path)
    s = run(tmp_path)
    b6 = s["batch6"]
    assert list(b6) == BATCH6_KEYS
    rows = BY_ID(b6)
    assert list(rows) == BATCH6_IDS
    assert b6["status_counts"] == {"ok": 4, "not run": 0, "error": 0}
    assert s["batch5"]["status_counts"] == {"ok": 3, "not run": 0, "error": 0}
    assert not posthoc.has_errors(s)
    # 8 lengths x 25 slots = 200 pairs each; A run_post6 K8V4, B run_post5
    for cid, job, (b, c) in zip(BATCH6_IDS, ("phase28", "phase28", "phase29", "phase29"),
                                ((0, 15), (25, 0), (0, 2), (3, 0))):
        r = rows[cid]
        assert (r["n_pairs"], r["n_expected"], r["n_slots"], r["b"], r["c"]) == (
            200, 200, 25, b, c), cid
        assert r["lengths"] == list(LENGTHS) and r["paired_by"] == ["length", "depth_idx", "rep"]
        assert (r["side_a"]["run_id"], r["side_a"]["job"], r["side_a"]["kv"]) == (
            "run_post6", job, K8V4)
        assert r["side_b"]["run_id"] == "run_post5"
        assert (r["side_a"]["rotation"], r["side_b"]["rotation"]) == ("on", "on")
    slots = [(dd, rep) for dd in range(len(DEPTHS)) for rep in range(REPS)]
    for cid, d, rates in (
            ("gemma_k8v4_vs_f16_S8", [-3 if rep == 4 else 0 for _, rep in slots],
             (155 / 200, 170 / 200, -0.075)),
            ("gemma_k8v4_vs_q4_S8", [5 if rep == 4 else 0 for _, rep in slots],
             (155 / 200, 130 / 200, 0.125)),
            ("gemma_k8v4_vs_f16_S6", [-1 if (dd, rep) in ((0, 0), (0, 1)) else 0
                                      for dd, rep in slots], (198 / 200, 1.0, -0.01)),
            ("gemma_k8v4_vs_q4_S6", [1 if dd == 0 and rep >= 2 else 0 for dd, rep in slots],
             (198 / 200, 195 / 200, 0.015))):
        r = rows[cid]
        assert r["p"] == pytest.approx(sign_flip_p(d)), cid
        assert (r["diff_ci_low"], r["diff_ci_high"]) == pytest.approx(
            slot_bootstrap_ci(d, [8] * 25)), cid
        assert (r["rate_a"], r["rate_b"], r["diff"]) == pytest.approx(rates), cid
    # the B sides are batch 5's, read as batch 5 reads them
    b5 = BY_ID(s["batch5"])
    assert [rows[i]["side_b"] for i in BATCH6_IDS] == [
        b5["gemma_q4_vs_f16_S8"]["side_b"], b5["gemma_q4_vs_f16_S8"]["side_a"],
        b5["gemma_q4_vs_f16_S6"]["side_b"], b5["gemma_q4_vs_f16_S6"]["side_a"]]
    # distractor answers: K8V4 at 2048 rep 1 and rep 4 from 65536; f16-f16 5, q4_0-q4_0 45
    g8 = rows["gemma_k8v4_vs_f16_S8"]
    assert (g8["side_a"]["n_matched_distractor"], g8["side_b"]["n_matched_distractor"],
            rows["gemma_k8v4_vs_q4_S8"]["side_b"]["n_matched_distractor"]) == (20, 5, 45)
    assert rows["gemma_k8v4_vs_f16_S6"]["side_a"]["n_matched_distractor"] == 0
    # Holm over the 4 primary comparisons of batch 6 alone; complete: not interim
    assert b6["holm"] == {"family": "primary", "alpha": 0.05, "n_tests": 4, "ids": BATCH6_IDS,
                          "ids_p_one": []}
    assert [rows[i]["holm_p"] for i in BATCH6_IDS] == pytest.approx(
        holm([rows[i]["p"] for i in BATCH6_IDS]))
    assert all(rows[i]["holm_below_alpha"] == (rows[i]["holm_p"] < 0.05) for i in BATCH6_IDS)
    assert (b6["interim"], b6["interim_reasons"]) == (False, [])
    # the other batches keep their own families (batch 5's Holm over its 3, not 7)
    assert (s["holm"]["n_tests"], s["batch3"]["holm"]["n_tests"], s["batch4"]["holm"]["n_tests"],
            s["batch5"]["holm"]["n_tests"]) == (9, 5, 6, 3)
    assert [b5[i]["holm_p"] for i in BATCH5_IDS] == pytest.approx(
        holm([b5[i]["p"] for i in BATCH5_IDS]))
    assert b6["plan"] == "docs/posthoc_plan.md, 6차 사후 탐색 (2026-11-26)"
    assert b6["exploratory"] is True and b6["tables"] == BATCH6_TABLES
    for key in ("sides", "task_files", "holm", "interim", "errors_by_length", "errors_problems",
                "verifier"):
        assert key in b6["method"], key
    assert "not applied to batch 6" in b6["method"]["verifier"]
    assert "run_post6/phase28 C3 q8_0-q4_0 S8" in b6["method"]["errors_by_length"]
    out = tmp_path / "out"
    # comparisons_batch6.csv: as batch 4's and 5's (with the lengths)
    with open(out / "comparisons_batch6.csv") as f:
        assert next(csv.reader(f)) == [*posthoc.COMPARISON_COLS, "lengths"]
    with open(out / "comparisons_batch6.csv") as f:
        csv_rows = {row["id"]: row for row in csv.DictReader(f)}
    assert list(csv_rows) == BATCH6_IDS
    assert (csv_rows["gemma_k8v4_vs_q4_S8"]["b"], csv_rows["gemma_k8v4_vs_q4_S8"]["lengths"]) == (
        "25", " ".join(map(str, LENGTHS)))
    # success_by_length_batch6.csv: the 2 K8V4 sides and batch 5's 4 sides x 8 lengths, those
    # rows as batch 5's table has them
    with open(out / "success_by_length_batch6.csv") as f:
        lengths = list(csv.DictReader(f))
    assert list(lengths[0]) == list(posthoc.LENGTH_COLS)
    success = {(x["run_id"], x["job"], x["kv"], x["scenario"], int(x["length"])): x
               for x in lengths}
    assert len(success) == len(lengths) == 6 * 8
    assert {k[:4] for k in success} == {
        ("run_post6", "phase28", K8V4, "S8"), ("run_post6", "phase29", K8V4, "S6"),
        ("run_post5", "phase26", F16, "S8"), ("run_post5", "phase26", Q4, "S8"),
        ("run_post5", "phase25", F16, "S6"), ("run_post5", "phase25", Q4, "S6")}
    assert (success[("run_post6", "phase28", K8V4, "S8", 65536)]["k"],
            success[("run_post6", "phase28", K8V4, "S8", 65536)]["n_matched_distractor"],
            success[("run_post6", "phase28", K8V4, "S8", LONGEST)]["k"]) == ("20", "5", "0")
    with open(out / "success_by_length_batch5.csv") as f:
        batch5_rows = [x for x in csv.DictReader(f) if x["combo"] == "C3"]
    assert batch5_rows == [x for x in lengths if x["run_id"] == "run_post5"]
    # errors_by_length_batch6.csv: batch 6's own S8 side (K8V4, phase 28) per length by kind,
    # as batch 5's table (its f16-f16 and q4_0-q4_0 rows are there)
    with open(out / "errors_by_length_batch6.csv") as f:
        assert next(csv.reader(f)) == ERROR_COLS
    with open(out / "errors_by_length_batch6.csv") as f:
        errors = list(csv.DictReader(f))
    assert {(x["run_id"], x["job"], x["combo"], x["kv"], x["scenario"]) for x in errors} == {
        ("run_post6", "phase28", "C3", K8V4, "S8")}
    assert [int(x["length"]) for x in errors] == list(LENGTHS)
    for x in errors:
        n = int(x["length"])
        want = Counter(GEMMA_S8_K8V4(n, dd, r) for dd in range(len(DEPTHS)) for r in range(REPS))
        assert {k: int(x[k]) for k in ("n_valid", *S8_ERROR_KINDS)} == {
            "n_valid": 25, **{k: want[k] for k in S8_ERROR_KINDS}}, n
        assert x["correct"] == success[("run_post6", "phase28", K8V4, "S8", n)]["k"]
    assert errors[-1]["matched_distractor"] == "5" and errors[-1]["fabricated"] == "5"
    with open(out / "errors_by_length_batch5.csv") as f:
        assert {(x["job"], x["kv"]) for x in csv.DictReader(f) if x["combo"] == "C3"} == {
            ("phase26", F16), ("phase26", Q4)}
    assert b6["errors_problems"] == []
    # the console: batch 6 under its own heading, after batch 5's lines
    lines = posthoc.report_lines(s, out)
    head = next(x for x in lines if x.startswith("post-hoc batch 6 ("))
    assert head.startswith("post-hoc batch 6 (docs/posthoc_plan.md, 6차 사후 탐색 (2026-11-26); "
                           "exploratory, its own Holm family): ")
    assert "Holm over the 4 primary comparisons of batch 6" in head
    assert "A = run_post6 K8V4 q8_0-q4_0, B = batch 5's run_post5" in head
    assert "not applied to batch 6" in head
    assert lines.index(head) > max(i for i, x in enumerate(lines)
                                   if x.startswith(("post-hoc batch 5 (", "batch 5 ")))
    qline = next(x for x in lines if x.startswith("  gemma_k8v4_vs_q4_S8: "))
    assert qline.startswith("  gemma_k8v4_vs_q4_S8: ok, diff +0.125 [")
    assert "pairs 200/200, b 25 c 0" in qline
    assert not any(x.startswith("batch 6 interim") for x in lines)
    kinds = next(x for x in lines if x.startswith("batch 6 S8 answers by kind"))
    assert kinds.endswith("errors_by_length_batch6.csv, 1 of 1 S8 sides")
    assert lines[-1].endswith("reference_by_length_batch5.csv, comparisons_batch6.csv, "
                              "success_by_length_batch6.csv, errors_by_length_batch6.csv")


def test_batch_6_interim_while_run_post6_is_missing_or_short(world, tmp_path):
    # results with run1 ... run_post5 only (no run_post6): batch 6 is "not run", interim, and
    # every output is written
    results, files = b5_world(world, tmp_path)
    s = run(tmp_path)
    b6 = s["batch6"]
    rows = BY_ID(b6)
    assert b6["status_counts"] == {"ok": 0, "not run": 4, "error": 0}
    for cid, job in zip(BATCH6_IDS, ("phase28", "phase28", "phase29", "phase29")):
        assert (rows[cid]["status"], rows[cid]["detail"]) == (
            NOT_RUN, f"run_post6/{job} not found [A]")
        assert rows[cid]["side_b"]["status"] == OK and rows[cid]["holm_p"] is None
    assert b6["holm"] == {"family": "primary", "alpha": 0.05, "n_tests": 4, "ids": BATCH6_IDS,
                          "ids_p_one": BATCH6_IDS}
    assert (b6["interim"], b6["interim_reasons"]) == (True, [f"{i} not run" for i in BATCH6_IDS])
    assert b6["errors_problems"] == [
        {"run_id": "run_post6", "job": "phase28", "combo": "C3", "kv": K8V4, "scenario": "S8",
         "status": NOT_RUN, "problem": "run_post6/phase28 not found"}]
    assert not posthoc.has_errors(s)
    assert s["batch5"]["status_counts"] == {"ok": 3, "not run": 0, "error": 0}
    out = tmp_path / "out"
    with open(out / "comparisons_batch6.csv") as f:
        assert [x["status"] for x in csv.DictReader(f)] == [NOT_RUN] * 4
    with open(out / "errors_by_length_batch6.csv") as f:
        assert list(csv.reader(f)) == [ERROR_COLS]
    with open(out / "success_by_length_batch6.csv") as f:
        assert {x["run_id"] for x in csv.DictReader(f)} == {"run_post5"}
    lines = posthoc.report_lines(s, out)
    assert ("batch 6 interim: 4 of 4 primary comparisons not ok or short of pairs ("
            + "; ".join(f"{i} not run" for i in BATCH6_IDS)
            + "); every batch-6 Holm p may change once they are complete") in lines
    kinds = next(x for x in lines if x.startswith("batch 6 S8 answers by kind"))
    assert kinds.endswith("0 of 1 S8 sides; no rows for run_post6/phase28 C3 q8_0-q4_0: not run")
    # phase 28 done, phase 29 not started (only its lock file): S8 ok, S6 not run; Holm over 4
    write_job(results / "run_post6" / "phase28", b5_grid("C3", K8V4, "S8", GEMMA_S8_K8V4), files)
    (results / "run_post6" / "phase29").mkdir()
    (results / "run_post6" / "phase29" / ".lock").touch()
    s = run(tmp_path)
    rows = BY_ID(s["batch6"])
    assert [rows[i]["status"] for i in BATCH6_IDS] == [OK, OK, NOT_RUN, NOT_RUN]
    assert rows["gemma_k8v4_vs_f16_S6"]["detail"] == (
        "run_post6/phase29 has not started (no job_meta.json) [A]")
    assert s["batch6"]["holm"]["ids_p_one"] == BATCH6_IDS[2:]
    p = [rows[i]["p"] for i in BATCH6_IDS[:2]] + [1.0, 1.0]
    assert [rows[i]["holm_p"] for i in BATCH6_IDS[:2]] == pytest.approx(holm(p)[:2])
    assert s["batch6"]["interim_reasons"] == [f"{i} not run" for i in BATCH6_IDS[2:]]
    assert s["batch6"]["errors_problems"] == []
    # phase 29 run; three K8V4 S8 trials missing: ok, short of pairs, still interim
    shutil.rmtree(results / "run_post6" / "phase29")
    write_job(results / "run_post6" / "phase29", b5_grid("C3", K8V4, "S6", GEMMA_S6_K8V4), files)
    answers = results / "run_post6" / "phase28" / f"answers_C3_{K8V4}.jsonl"
    answers.write_text("\n".join(answers.read_text().splitlines()[3:]) + "\n")
    s = run(tmp_path)
    r = BY_ID(s["batch6"])["gemma_k8v4_vs_f16_S8"]
    assert (r["status"], r["n_pairs"], r["n_expected"], r["dropped_invalid_or_missing"]) == (
        OK, 197, 200, 3)
    assert s["batch6"]["interim_reasons"] == ["gemma_k8v4_vs_f16_S8 pairs 197/200",
                                              "gemma_k8v4_vs_q4_S8 pairs 197/200"]
    assert not posthoc.has_errors(s)
    with open(tmp_path / "out" / "errors_by_length_batch6.csv") as f:
        assert next(csv.DictReader(f))["n_valid"] == "22"         # 2048: the first three cells
    # run_post6 complete but batch 5's run_post5 not here: its sides B are not run
    shutil.rmtree(results / "run_post5")
    s = run(tmp_path)
    rows = BY_ID(s["batch6"])
    assert s["batch6"]["status_counts"] == {"ok": 0, "not run": 4, "error": 0}
    assert rows["gemma_k8v4_vs_f16_S8"]["detail"] == "run_post5/phase26 not found [B]"
    assert rows["gemma_k8v4_vs_q4_S6"]["detail"] == "run_post5/phase25 not found [B]"
    assert not posthoc.has_errors(s)


def test_batch_6_sides_need_batch_5s_task_files_server_and_model(world, tmp_path):
    results, files = b6_world(world, tmp_path)
    gemma = files[MODEL["C3"]]
    # A and B come from different runs, so the task files are compared (_task_files_differ):
    # both recorded batch 5's sha256
    reader = posthoc._Reader(results, tmp_path)
    for cmp, sc in zip(posthoc.POSTHOC_BATCH6_COMPARISONS, ("S8", "S8", "S6", "S6")):
        da, db = reader.side(cmp.a), reader.side(cmp.b)
        assert (da.status, db.status) == (OK, OK)
        assert (cmp.a.run_id, cmp.b.run_id) == ("run_post6", "run_post5")
        assert reader.task_sha(cmp.a, da, sc) == reader.task_sha(cmp.b, db, sc) == (
            gemma[f"{sc}.jsonl"])
        assert posthoc._task_files_differ(reader, cmp, da, db) is None
        other = replace(da, meta={**da.meta, "tasks": {**da.meta["tasks"],
                                                       "files": {f"{sc}.jsonl": "0" * 64}}})
        assert posthoc._task_files_differ(reader, cmp, other, db) == (
            f"task files differ: {sc}.jsonl {cmp.a.where} (tasks) 000000000000 vs {cmp.b.where} "
            f"(tasks) {gemma[f'{sc}.jsonl'][:12]} (pairs need the same task of each scenario, "
            "length, depth and rep)")
    # run_post6 run with another S8 task file than the home folder's (and batch 5's): run_post6
    # cannot be scored, every batch-6 comparison is an error; batch 5 stays ok
    meta_path = results / "run_post6" / "phase28" / "job_meta.json"
    good = meta_path.read_text()
    meta = json.loads(good)
    meta["tasks"]["files"]["S8.jsonl"] = "0" * 64
    meta_path.write_text(json.dumps(meta))
    s = run(tmp_path)
    rows = BY_ID(s["batch6"])
    assert s["batch6"]["status_counts"] == {"ok": 0, "not run": 0, "error": 4}
    assert all("task file sha256 differ" in rows[i]["detail"] for i in BATCH6_IDS)
    assert s["batch5"]["status_counts"] == {"ok": 3, "not run": 0, "error": 0}
    assert posthoc.has_errors(s)
    assert [(p["job"], p["status"]) for p in s["batch6"]["errors_problems"]] == [
        ("phase28", ERROR)]
    meta_path.write_text(good)
    # phase 29 with another llama-server than batch 5's phase 25: its two comparisons are errors
    meta_path = results / "run_post6" / "phase29" / "job_meta.json"
    meta_path.write_text(json.dumps({**json.loads(meta_path.read_text()),
                                     "llama_server_version": "version: 9999 (other)"}))
    s = run(tmp_path)
    rows = BY_ID(s["batch6"])
    assert [rows[i]["status"] for i in BATCH6_IDS] == [OK, OK, ERROR, ERROR]
    for cid in BATCH6_IDS[2:]:
        assert rows[cid]["detail"].startswith(
            "run_post6/phase29 and run_post5/phase25 ran with a different llama_server_version")
    assert s["batch6"]["holm"]["ids_p_one"] == BATCH6_IDS[2:]
    # phase 28 run with rotation off: an error, its S8 side gives no error-kind rows
    set_env(results / "run_post6" / "phase28", ROT_OFF)
    s = run(tmp_path)
    rows = BY_ID(s["batch6"])
    assert [rows[i]["status"] for i in BATCH6_IDS] == [ERROR] * 4
    assert rows["gemma_k8v4_vs_f16_S8"]["detail"] == (
        "rotation mismatch: run_post6/phase28 ran with attention rotation off "
        "(LLAMA_ATTN_ROT_DISABLE=1), this comparison needs it on [A]")
    assert s["batch6"]["errors_problems"] == [
        {"run_id": "run_post6", "job": "phase28", "combo": "C3", "kv": K8V4, "scenario": "S8",
         "status": ERROR, "problem": rows["gemma_k8v4_vs_f16_S8"]["detail"][:-len(" [A]")]}]
    with open(tmp_path / "out" / "errors_by_length_batch6.csv") as f:
        assert list(csv.reader(f)) == [ERROR_COLS]
    kinds = next(x for x in posthoc.report_lines(s, tmp_path / "out")
                 if x.startswith("batch 6 S8 answers by kind"))
    assert kinds.endswith("0 of 1 S8 sides; no rows for run_post6/phase28 C3 q8_0-q4_0: error")
    assert s["batch5"]["status_counts"] == {"ok": 3, "not run": 0, "error": 0}


def test_batch_1_5_outputs_do_not_change_with_batch_6(world, tmp_path):
    results, files = world
    sets = write_rep_sets(tmp_path)
    write_job(results / "run1" / "phase9",
              grid("C3", F16, ["S1"], wrong=lambda sc, n, d, r: n == 2048 and d == 0), files)
    write_job(results / "run_post" / "phase10",
              grid("C3", Q8, ["S1"], wrong=lambda sc, n, d, r: n >= 65536 and d < 2), files)
    for folder, (q4_wrong, f16_wrong) in REP_WRONG.items():
        write_rep_job(results, folder, sets[folder], q4_wrong, f16_wrong)
    c4 = write_model_tasks(tmp_path / "tasks", "C4", ("S1",))
    write_job(results / "run_post3" / "phase17", grid("C4", F16, ["S1"]) + grid("C4", Q4, ["S1"]),
              c4)
    write_memory(results / "run_post3", "C4", [mem_point("C4", F16, c, 5000 + c // 8)
                                               for c in (4096, 67584)])
    b5_world((results, files), tmp_path)
    before = analyze_posthoc(results, tmp_path / "before", base_dir=tmp_path)
    assert before["batch6"]["status_counts"] == {"ok": 0, "not run": 4, "error": 0}
    assert (before["batch4"]["status_counts"]["ok"], before["batch5"]["status_counts"]["ok"]) == (
        8, 3)
    # batch 6: its runs only (its task files are batch 5's)
    write_batch_6_runs(results, files)
    after = analyze_posthoc(results, tmp_path / "after", base_dir=tmp_path)
    assert after["batch6"]["status_counts"] == {"ok": 4, "not run": 0, "error": 0}
    # every key of batches 1-5 (and the memory curves) in its place and unchanged; batch 6 last
    keys = BATCH12_KEYS + ["batch3", "memory_curves", "batch4", "batch5"]
    assert list(before) == list(after) == keys + ["batch6"]
    for key in keys[1:]:
        assert after[key] == before[key], key
    assert "run_post6" not in after["memory_curves"]["run_ids"]
    tables = ("comparisons.csv", "success_by_length.csv", "comparisons_batch3.csv",
              "success_by_length_batch3.csv", "comparisons_batch4.csv",
              "success_by_length_batch4.csv", *BATCH5_TABLES.values())
    for name in tables:
        assert (tmp_path / "before" / name).read_bytes() == (tmp_path / "after" / name).read_bytes()
    # summary.json: the same text up to batch 6's key (but the creation time)
    created = re.compile(r'^  "created": .*$', re.M)
    texts = [created.sub("", (tmp_path / d / "summary.json").read_text(encoding="utf-8"))
             for d in ("before", "after")]
    assert texts[0].split('\n  "batch6": ', 1)[0] == texts[1].split('\n  "batch6": ', 1)[0]
    # without batch 6 the same, its block empty
    alone = analyze_posthoc(results, tmp_path / "alone", base_dir=tmp_path, batch6=())
    assert {k: alone[k] for k in keys[1:]} == {k: after[k] for k in keys[1:]}
    assert alone["batch6"]["comparisons"] == [] and alone["batch6"]["holm"]["n_tests"] == 0
    assert alone["batch6"]["errors_problems"] == []
    for name in tables:
        assert (tmp_path / "alone" / name).read_bytes() == (tmp_path / "after" / name).read_bytes()
    # the console of batches 1-5: the same lines before batch 6's (the files written aside)
    before_lines = posthoc.report_lines(before, tmp_path / "out")
    after_lines = posthoc.report_lines(after, tmp_path / "out")
    head = next(i for i, x in enumerate(after_lines) if x.startswith("post-hoc batch 6 ("))
    assert after_lines[:head] == before_lines[:head]
    assert any(x.startswith("post-hoc batch 5 (") for x in after_lines[:head])


def test_has_errors_counts_batch_6():
    base = {"comparisons": [], "f16_rotation_check": {"status": OK}}
    row = lambda status: {"id": "x", "status": status}
    assert not posthoc.has_errors({**base, "batch6": {"comparisons": [row(OK), row(NOT_RUN)]}})
    assert posthoc.has_errors({**base, "batch6": {"comparisons": [row(OK), row(ERROR)]}})
    # its S8 side without error-kind rows is no error status
    assert not posthoc.has_errors({**base, "batch6": {
        "comparisons": [], "errors_problems": [{"status": ERROR}]}})
    assert not posthoc.has_errors({**base, "batch5": {"comparisons": [row(OK)]}})


# ---------------------------------------------------------------- runbook step 18 (batch 5)
def _runbook_step_18() -> str:
    runbook = (ROOT / "docs" / "runbook.md").read_text(encoding="utf-8")
    assert runbook.count("\n## 18단계") == 1
    return runbook.split("\n## 18단계: 5차 사후 탐색 (docs/posthoc_plan.md)", 1)[1].split(
        "\n## ", 1)[0]


def _step_18_commands(prefix: str = "$ ") -> list[str]:
    """The command lines of step 18 (code block lines starting with `prefix`), in order."""
    return [line for line in _runbook_step_18().splitlines() if line.startswith(prefix)]


def _step_18_memcliff(name: str) -> list:
    """The parsed `python -m memcliff <name>` commands of step 18 (argparse.Namespace), in
    order."""
    lines = [line[len("$ python -m memcliff "):].split(" 2>&1")[0]
             for line in _step_18_commands(f"$ python -m memcliff {name}")]
    return [cli._parser().parse_args(shlex.split(c)) for c in lines]


GEMMA_S6_REDO = "\n## Gemma S6 다시 만들기 (5차, 2026-11-24)"


def test_runbook_gemma_s6_redo_section():
    # docs/posthoc_plan.md, 5차 실험 (실행 전 수정 2026-11-24): window A ran phase 27 alone;
    # after it, the same window pulls the S6 refit, builds Gemma S6 on the freed pair and runs
    # phase 25, before step 18's checks
    runbook = (ROOT / "docs" / "runbook.md").read_text(encoding="utf-8")
    assert runbook.count(GEMMA_S6_REDO) == 1
    assert (runbook.index("\n## 18단계: 5차") < runbook.index(GEMMA_S6_REDO)
            < runbook.index("\n## 중단된 뒤 이어서 하기"))
    section = runbook.split(GEMMA_S6_REDO, 1)[1].split("\n## ", 1)[0]
    lines = [line for line in section.splitlines() if line.startswith("$ ")]
    assert [line.split("  ")[0] for line in lines[:2]] == ["$ git pull", "$ git log -1 --oneline"]
    gen, run = [cli._parser().parse_args(shlex.split(
        line[len("$ python -m memcliff "):].split(" 2>&1")[0]))
        for line in lines if line.startswith("$ python -m memcliff ")]
    assert (gen.command, gen.model_id, gen.scenarios, gen.gpus) == (
        "gen-tasks", "gemma3-12b-q4km", (Scenario.S6,), cli._gpu_list("0,1"))
    assert (gen.tasks_dir, gen.force, gen.lengths, gen.logs, gen.log_lines) == (
        "tasks", False, None, "data/logs/openssh.log", cli.DEFAULT_LOG_LINES)
    assert (run.command, run.phases, run.gpus, run.port, run.run_id, run.tasks_dir) == (
        "run", (25,), cli._gpu_list("0,1"), 8090, "run_post5", "tasks")
    assert lines.index(next(x for x in lines if "echo" in x)) == len(lines) - 2
    assert "tee -ai results/console_post5_A.log" in lines[-1]
    # the line gen-tasks prints for the refit tasks is the one the section asks to write down
    assert "fitted by cutting an edge line" in section
    assert "fitted by cutting " in (ROOT / "memcliff" / "cli.py").read_text(encoding="utf-8")
    assert "phase 27: ok" in section and "창 B" in section


def test_runbook_step_18_order_in_the_runbook():
    runbook = (ROOT / "docs" / "runbook.md").read_text(encoding="utf-8")
    assert (runbook.index("\n## 16단계 (집)") < runbook.index("\n## 17단계: 4차")
            < runbook.index("\n## 18단계: 5차") < runbook.index("\n## 중단된 뒤 이어서 하기"))
    for n in range(19):          # steps 0-17 keep their numbers
        assert runbook.count(f"\n## {n}단계") == 1, n


def test_runbook_step_18_commands_parse():
    commands = [line[len("$ python -m memcliff "):].split(" 2>&1")[0]
                for line in _step_18_commands("$ python -m memcliff ")]
    assert commands == [
        "check --gpus 0,1 --run-id run_post5",
        "gen-tasks --model-id gemma3-12b-q4km --scenarios S6 --gpus 0,1",
        "gen-tasks --model-id gemma3-12b-q4km --scenarios S8 --gpus 0,1",
        "gen-tasks --model-id llama31-8b-q4km --scenarios S8 --gpus 0,1",
        "run --phases 25,27 --gpus 0,1 --port 8090 --run-id run_post5",
        "run --phases 26 --gpus 2,3 --port 8091 --run-id run_post5",
        "bundle --run-id run_post5",
        "analyze-posthoc"]
    p = [cli._parser().parse_args(shlex.split(c)) for c in commands]
    assert (p[0].command, p[0].gpus, p[0].run_id) == ("check", cli._gpu_list("0,1"), "run_post5")
    # gen-tasks on the default task set: one scenario per command (the manifest is written
    # only after a command's last scenario, so a failed S8 must not hold back Gemma's S6), at
    # every length; S6 from the default log and line count (as run1), S8 from the pinned CSV
    phases = {ph.number: ph for ph in PHASES}
    for args, combo, numbers in ((p[1], "C3", (25,)), (p[2], "C3", (26,)), (p[3], "C1", (27,))):
        assert len(args.scenarios) == 1
        assert (args.command, args.model_id, args.gpus) == (
            "gen-tasks", COMBOS[combo].model.id, cli._gpu_list("0,1"))
        assert {phases[n].combo_id for n in numbers} == {combo}
        assert args.scenarios == tuple(sc for n in numbers for sc in phases[n].scenarios)
        assert args.lengths is None and all(phases[n].lengths == LENGTHS for n in numbers)
        assert (args.tasks_dir, args.seed, args.doc_shift, args.force) == ("tasks", SEED, 0, False)
        assert (args.logs, args.log_lines, args.sysmon) == (
            "data/logs/openssh.log", cli.DEFAULT_LOG_LINES, SYSMON_PATH)
    assert cli.DEFAULT_LOG_LINES == 20000
    # the runs: window A 25 then 27 on 0,1 / 8090; window B 26 on 2,3 / 8091; one run-id
    for args, phases_, gpus, port in ((p[4], "25,27", "0,1", 8090), (p[5], "26", "2,3", 8091)):
        assert (args.command, args.phases, args.gpus, args.port, args.run_id, args.tasks_dir) == (
            "run", cli._phase_list(phases_), cli._gpu_list(gpus), port, "run_post5", "tasks")
    assert sorted(p[4].phases + p[5].phases) == [25, 26, 27]
    assert not set(p[4].phases + p[5].phases) & set(ROTATION_OFF_PHASES)
    assert (p[6].command, p[6].run_id, p[6].tasks_dir) == ("bundle", "run_post5", "tasks")
    assert (p[7].command, p[7].results_dir, p[7].out) == (
        "analyze-posthoc", "results", "analysis/posthoc")


def test_runbook_step_18_text():
    step = _runbook_step_18()
    # one command per block (paste one line at a time)
    blocks = re.findall(r"^```(\w+)\n(.*?)^```$", step, re.M | re.S)
    assert len(blocks) == len(_step_18_commands()) + len(_step_18_commands("PS> "))
    for lang, body in blocks:
        assert len(body.splitlines()) == 1, body
        assert body.startswith({"bash": "$ ", "powershell": "PS> "}[lang]), body
    assert "**명령은 한 줄씩 붙여 넣는다**" in step
    # after batch 4: both of its windows done and its bundles made
    assert "17단계(4차)의 두 창이 모두 끝나고" in step and "4차 묶음" in step
    cmds = _step_18_commands()
    marks = ("$ git pull", "$ git log -1 --oneline", "$ bash scripts/fetch_data.sh sysmon",
             "$ ls -l data/logs/openssh.log", "$ sha256sum data/logs/openssh.log",
             "$ python -m pytest -q", "check --", "gen-tasks --model-id gemma3-12b",
             "$ date", "gen-tasks --model-id llama31", "run --phases 25,27 ",
             "run --phases 26 ", "status.jsonl", "n_predict", "bundle --run-id run_post5",
             "$ tar xzf", "$ mkdir tasks_before_batch5", "$ mv ", "sha256sum */*.jsonl",
             "$ cp -r", "sha256sum -c", "analyze-posthoc")
    found = [next(i for i, c in enumerate(cmds) if m in c) for m in marks]
    assert found == sorted(found), marks
    # the data: the Sysmon CSV (size, GPL-3.0) and the run1 OpenSSH log with its sha256
    for needed in ("4.3 MB", "GPL-3.0", "89eee9e36c182722f9fadc6e5617a4818ffc66109e7e222b8f9e8b78fc3aa2f3",
                   "`bash scripts/fetch_data.sh logs`", "S8 실제 자료 시험"):
        assert needed in step, needed
    sha = step.index("$ sha256sum data/logs/openssh.log")
    assert "다르면 멈추고" in step[sha:step.index("$ python -m pytest -q")]
    # the Sysmon fetch: "already complete" (the script's own line, pinned size and sha256) is a
    # pass; if the host is unreachable, the home copy goes over scp and the fetch runs again
    script = (ROOT / "scripts" / "fetch_data.sh").read_text(encoding="utf-8")
    assert 'echo "sysmon: $dest is already complete ($SYSMON_BYTES bytes, sha256 $SYSMON_SHA256)"' \
        in script
    assert f'SYSMON_BYTES={SYSMON_BYTES}' in script and f'SYSMON_SHA256="{SYSMON_SHA256}"' in script
    done = f"is already complete ({SYSMON_BYTES} bytes, sha256 {SYSMON_SHA256})"
    assert step.count(done) == 2 and "이것도 통과다" in step
    fetch = cmds.index("$ bash scripts/fetch_data.sh sysmon")
    assert cmds[fetch + 1] == "$ mkdir -p data/sysmon"
    assert cmds[fetch + 2] == "$ ls -l data/logs/openssh.log"
    pre = step[:step.index("$ ls -l data/logs/openssh.log")]
    assert [ln for ln in pre.splitlines() if ln.startswith("PS> ")] == [
        r"PS> mkdir E:\memcliff-results\sysmon -Force",
        r"PS> cd E:\memcliff-results\sysmon",
        r"PS> Copy-Item \\wsl.localhost\Ubuntu\root\memory-cliff\data\sysmon\evtx_data.csv .",
        "PS> scp evtx_data.csv cpsgpu:~/memory-cliff/data/sysmon/"]
    assert SYSMON_PATH == "data/sysmon/evtx_data.csv"
    assert "raw.githubusercontent.com" in step and "raw.githubusercontent.com" in script
    # a failed gen-tasks: its error goes home, no blind retry, only the phases with task files
    assert "`error:`로 끝나면 그 메시지를 집으로 보내고" in step and "무작정 다시 돌리지 않는다" in step
    for needed in ("`--phases 25,27`", "`--phases 25`", "`--phases 27`", "창 B는 시작하지 않고"):
        assert needed in step, needed
    # the task files hold GPL-3.0 data: never uploaded
    assert "저장소나 공개 페이지에 올리지 않는다" in step
    # gen-tasks only while no run starts or resumes, never without --scenarios; the server's
    # files get entries in the manifest, the old ones stay byte for byte
    assert "어떤 `run`도 시작하거나 이어서 돌고 있지 않을 때만" in step
    assert "`--scenarios` 없이 돌리지 않는다" in step
    assert "바이트 그대로" in step
    # no home values: after each gen-tasks the operator writes down its sha256; the build date
    # of the Llama 3.1 tasks, `date` just before and after its gen-tasks
    assert not re.findall(r"`[0-9a-f]{16}`", step)
    gen = [step.index(c) for c in cmds if " gen-tasks " in c]
    ends = gen[1:] + [step.index("**창 A**")]
    for start, end in zip(gen, ends):
        assert "sha256" in step[start:end] and "적는다" in step[start:end]
    i = cmds.index("$ python -m memcliff gen-tasks --model-id llama31-8b-q4km --scenarios S8 "
                   "--gpus 0,1")
    assert cmds[i - 1] == cmds[i + 1] == "$ date" and cmds.count("$ date") == 2
    assert "Today Date" in step and "`date` 출력 두 개" in step
    # the windows: rotation unset in both, checked first; their times and logs
    rot = '$ echo "rot=${LLAMA_ATTN_ROT_DISABLE:-unset}"     # rot=unset 이어야 한다'
    window_a = step.split("**창 A**", 1)[1].split("**창 B**", 1)[0]
    window_b = step.split("**창 B**", 1)[1].split("**두 창이 모두 끝나면", 1)[0]
    for window, run_ in ((window_a, "run --phases 25,27 "), (window_b, "run --phases 26 ")):
        assert window.splitlines().count(rot) == 1 and window.index(rot) < window.index(run_)
        assert "export" not in window
    assert "약 9.5시간" in window_a and "약 6.5시간" in window_b
    for log in ("console_post5_A.log", "console_post5_B.log"):
        assert step.count(f"2>&1 | tee -ai results/{log}") == 1, log
    assert "--tasks-dir" not in "\n".join(cmds)
    # the checks as step 9 (ctx 131072), and the generation cap of each phase's records
    assert "9단계와 같다" in step and "`131072`" in step
    assert ("$ grep -h -v '\"ctx_used\": 131072, \"oom_lengths\": \\[\\]' "
            "results/run_post5/phase*/status.jsonl") in cmds
    assert '`"n_predict": 160`' in step and '`"n_predict": 64`' in step
    # the answer checks (step 16) are not applied to batch 5
    assert "확인 도우미(16단계: `analyze-verify`, `ask`)는 5차 자료에 쓰지 않는다" in step
    # the bundle and the server's batch-5 task folders go to their own home folder
    home = step.split("집 Windows PowerShell에서", 1)[1]
    assert [ln for ln in home.splitlines() if ln.startswith("PS> ")] == [
        r"PS> mkdir E:\memcliff-results\batch5 -Force",
        r"PS> cd E:\memcliff-results\batch5",
        "PS> scp cpsgpu:~/memory-cliff/memcliff_run_post5.tar.gz .",
        "PS> scp -r cpsgpu:~/memory-cliff/tasks/gemma3-12b-q4km .",
        "PS> scp -r cpsgpu:~/memory-cliff/tasks/llama31-8b-q4km .",
        "PS> Get-FileHash memcliff_run_post5.tar.gz -Algorithm SHA256"]
    assert "그 결과 폴더(`run_post5`)를 읽는 비교가 모두 `error`가 되고" in home
    # the bundle, then the server's task folders into home tasks/ (analyze-posthoc reads
    # ./tasks only): the old folders moved aside with the sha256 of their task files, which
    # must hold for the copies
    server = "/mnt/e/memcliff-results/batch5"
    models = (MODEL["C3"], MODEL["C1"])
    assert [ln for ln in home.splitlines() if ln.startswith("$ ")] == [
        f"$ tar xzf {server}/memcliff_run_post5.tar.gz results/run_post5",
        "$ mkdir tasks_before_batch5",
        "$ mv " + " ".join(f"tasks/{m}" for m in models) + " tasks_before_batch5/",
        "$ (cd tasks_before_batch5 && sha256sum */*.jsonl > sha256.txt)",
        "$ cp -r " + " ".join(f"{server}/{m}" for m in models) + " tasks/",
        "$ (cd tasks && sha256sum -c ../tasks_before_batch5/sha256.txt)",
        "$ python -m memcliff analyze-posthoc"]
    assert "`FAILED`가 한 줄이라도 나오면 백업에서 되돌리고" in home
    assert ("`rm -rf " + " ".join(f"tasks/{m}" for m in models) + "` 뒤 `mv "
            + " ".join(f"tasks_before_batch5/{m}" for m in models) + " tasks/`") in home
    assert "`analyze-posthoc`를 돌리지 않는다" in home
    assert "묶음 안의 `tasks/*/manifest.json`은 풀지 않는다" in home
    # what batch 5 writes
    assert "`batch5`" in home
    for name in BATCH5_TABLES.values():
        assert f"`{name}`" in home, name


def test_runbook_step_18_n_predict_check_reads_the_records(tmp_path):
    # the check's grep runs on the answer files the step's `run` commands write
    # (cli._phase_job: results/<run-id>/phase<N>, Job.answers_path), one record of each
    # scenario per condition (runner.run_condition: a request refused, so recorded invalid,
    # with the request's n_predict)
    def refused(url, json=None, timeout=None):
        raise requests.ConnectionError("refused")
    want = {}
    for args in _step_18_memcliff("run "):
        for number in args.phases:
            phase = next(ph for ph in PHASES if ph.number == number)
            job = cli._phase_job(args, phase)
            for kv in phase.kvs:
                path = job.answers_path(kv)
                for sc in phase.scenarios:
                    task = Task(task_key(MODEL[phase.combo_id], sc, 2048, 0, 0),
                                MODEL[phase.combo_id], sc, 2048, 0, 0, "prompt", 2048, "x")
                    run_condition("http://127.0.0.1:1", [task], phase.combo_id, kv,
                                  tmp_path / path, post=refused,
                                  stamp={"ctx": 131072, "repo_commit": "abc1234"})
                want[str(path)] = 160 if phase.scenarios == (Scenario.S8,) else 64
    assert len(want) == 6 and sorted(set(want.values())) == [64, 160]
    grep = next(c[2:] for c in _step_18_commands("$ grep") if "n_predict" in c)
    out = subprocess.run(["bash", "-c", grep], cwd=tmp_path, capture_output=True, text=True,
                         check=True).stdout
    got = {}
    for line in out.splitlines():
        count, rest = line.split(None, 1)
        path, value = rest.rsplit(':"n_predict": ', 1)
        assert count == "1", line
        got[path] = int(value)
    assert got == want
    # the step reads it so: phases 26 and 27 (S8) 160, phase 25 (S6) 64
    assert {p.split("/")[2]: v for p, v in got.items()} == {
        "phase25": 64, "phase26": 160, "phase27": 160}


def test_runbook_step_18_early_s8_check_reads_window_b_records(tmp_path):
    # window B's early tail reads the f16-f16 answer file its `run` command writes first
    # (cli._phase_job, Job.answers_path; f16-f16 before q4_0-q4_0), whose records hold the
    # fields the step names: "valid": true, "n_predict": 160, "output" (one record line each)
    step = _runbook_step_18()
    window_b = step.split("**창 B**", 1)[1].split("**두 창이 모두 끝나면", 1)[0]
    tails = [ln for ln in window_b.splitlines() if ln.startswith("$ tail ")]
    assert len(tails) == 1 and [c for c in _step_18_commands() if c.startswith("$ tail ")] == tails
    assert window_b.index("$ python -m memcliff run --phases 26 ") < window_b.index(tails[0])
    assert "10분쯤 뒤" in window_b and "창 B를 멈추지 않고 다른 셸에서" in window_b
    for needed in ('`"valid": true`', '`"n_predict": 160`', '`"output"`', "64자리 16진수",
                   "창 B를 멈추고"):
        assert needed in window_b, needed
    (args,) = _step_18_memcliff("run --phases 26 ")
    (phase,) = [ph for ph in PHASES if ph.number in args.phases]
    assert phase.scenarios == (Scenario.S8,) and phase.kvs[0].label == F16
    path = cli._phase_job(args, phase).answers_path(phase.kvs[0])
    hexes = ["ab" * 32, "cd" * 32, "ef" * 32]
    tasks = [Task(task_key(MODEL["C3"], Scenario.S8, 2048, d, 0), MODEL["C3"], Scenario.S8,
                  2048, d, 0, f"prompt {d}", 2048, h) for d, h in enumerate(hexes)]
    bodies = iter({"content": h, "tokens_evaluated": 2048, "truncated": False} for h in hexes)

    class Ok:
        def __init__(self):
            self.body = next(bodies)

        def raise_for_status(self):
            pass

        def json(self):
            return self.body

    run_condition("http://127.0.0.1:1", tasks, phase.combo_id, phase.kvs[0], tmp_path / path,
                  post=lambda url, json=None, timeout=None: Ok(),
                  stamp={"ctx": 131072, "repo_commit": "abc1234"})
    out = subprocess.run(["bash", "-c", tails[0][2:]], cwd=tmp_path, capture_output=True,
                         text=True, check=True).stdout
    lines = out.splitlines()
    assert len(lines) == 2
    for line, h in zip(lines, hexes[1:]):
        assert '"valid": true' in line and '"n_predict": 160' in line
        assert json.loads(line)["output"] == h and re.fullmatch(r"[0-9a-f]{64}", h)


# ---------------------------------------------------------------- runbook step 19 (batch 6)
STEP_19 = "\n## 19단계: 6차 사후 탐색 (K8V4)"
ROT_ECHO = '$ echo "rot=${LLAMA_ATTN_ROT_DISABLE:-unset}"     # rot=unset 이어야 한다'


def _runbook_step_19() -> str:
    runbook = (ROOT / "docs" / "runbook.md").read_text(encoding="utf-8")
    assert runbook.count("\n## 19단계") == 1
    return runbook.split(STEP_19, 1)[1].split("\n## ", 1)[0]


def _step_19_commands(prefix: str = "$ ") -> list[str]:
    """The command lines of step 19 (code block lines starting with `prefix`), in order."""
    return [line for line in _runbook_step_19().splitlines() if line.startswith(prefix)]


def _step_19_memcliff(name: str) -> list:
    """The parsed `python -m memcliff <name>` commands of step 19, in order."""
    lines = [line[len("$ python -m memcliff "):].split(" 2>&1")[0]
             for line in _step_19_commands(f"$ python -m memcliff {name}")]
    return [cli._parser().parse_args(shlex.split(c)) for c in lines]


def test_runbook_step_19_order_in_the_runbook():
    # after step 18 (batch 5), before the section on Gemma S6 of batch 5
    runbook = (ROOT / "docs" / "runbook.md").read_text(encoding="utf-8")
    assert (runbook.index("\n## 18단계: 5차") < runbook.index(STEP_19)
            < runbook.index(GEMMA_S6_REDO) < runbook.index("\n## 중단된 뒤 이어서 하기"))
    for n in range(20):          # steps 0-18 keep their numbers
        assert runbook.count(f"\n## {n}단계") == 1, n


def test_runbook_step_19_commands_parse():
    # docs/posthoc_plan.md, 6차 서버 일정: each phase on the pair of its batch-5 baseline (S6
    # phase 25 ran on pair A, S8 phase 26 on pair B), at once
    commands = [line[len("$ python -m memcliff "):].split(" 2>&1")[0]
                for line in _step_19_commands("$ python -m memcliff ")]
    assert commands == [
        "check --gpus 0,1 --run-id run_post6",
        "run --phases 29 --gpus 0,1 --port 8090 --run-id run_post6",
        "run --phases 28 --gpus 2,3 --port 8091 --run-id run_post6",
        "bundle --run-id run_post6"]
    p = [cli._parser().parse_args(shlex.split(c)) for c in commands]
    assert (p[0].command, p[0].gpus, p[0].run_id) == ("check", cli._gpu_list("0,1"), "run_post6")
    phases = {ph.number: ph for ph in PHASES}
    for args, numbers, gpus, port, scenario in ((p[1], (29,), "0,1", 8090, Scenario.S6),
                                                (p[2], (28,), "2,3", 8091, Scenario.S8)):
        assert (args.command, args.phases, args.gpus, args.port, args.run_id, args.tasks_dir) == (
            "run", numbers, cli._gpu_list(gpus), port, "run_post6", "tasks")
        (ph,) = [phases[n] for n in args.phases]
        assert (ph.combo_id, [kv.label for kv in ph.kvs], ph.scenarios) == (
            "C3", ["q8_0-q4_0"], (scenario,))
        assert ph.number not in ROTATION_OFF_PHASES and ph.lengths == LENGTHS
    # the two runs write the folders batch 6's sides A read
    assert {(c.a.run_id, c.a.job) for c in posthoc.POSTHOC_BATCH6_COMPARISONS} == {
        (args.run_id, f"phase{n}") for args in p[1:3] for n in args.phases}
    assert (p[3].command, p[3].run_id, p[3].tasks_dir, p[3].with_tasks) == (
        "bundle", "run_post6", "tasks", False)


def test_runbook_step_19_text():
    step = _runbook_step_19()
    # one command per block (paste one line at a time)
    blocks = re.findall(r"^```(\w+)\n(.*?)^```$", step, re.M | re.S)
    assert len(blocks) == len(_step_19_commands()) + len(_step_19_commands("PS> "))
    for lang, body in blocks:
        assert len(body.splitlines()) == 1, body
        assert body.startswith({"bash": "$ ", "powershell": "PS> "}[lang]), body
    assert "**명령은 한 줄씩 붙여 넣는다**" in step
    # after batch 5: its phases done and its bundle made
    assert "18단계(5차)의 단계 25~27이 모두 끝나고" in step and "memcliff_run_post5.tar.gz" in step
    # the server commands, in the order they are typed (comments aside)
    cmds = _step_19_commands()
    assert [re.sub(r"\s+# .*$", "", c) for c in cmds] == [
        "$ git pull", "$ git log -1 --oneline", "$ python -m pytest -q",
        "$ python -m memcliff check --gpus 0,1 --run-id run_post6",
        '$ echo "rot=${LLAMA_ATTN_ROT_DISABLE:-unset}"',
        "$ python -m memcliff run --phases 29 --gpus 0,1 --port 8090 --run-id run_post6 2>&1 | "
        "tee -ai results/console_post6_A.log",
        '$ echo "rot=${LLAMA_ATTN_ROT_DISABLE:-unset}"',
        "$ python -m memcliff run --phases 28 --gpus 2,3 --port 8091 --run-id run_post6 2>&1 | "
        "tee -ai results/console_post6_B.log",
        "$ grep -h -v '\"ctx_used\": 131072, \"oom_lengths\": \\[\\]' "
        "results/run_post6/phase*/status.jsonl",
        "$ grep -o '\"n_predict\": [0-9]*' results/run_post6/phase2[89]/answers_*.jsonl | sort | "
        "uniq -c",
        "$ python -m memcliff bundle --run-id run_post6"]
    assert cmds.count(ROT_ECHO) == 2
    # every server command in a named tmux window: window 0 is pair A (GPUs 0,1, port 8090),
    # window 1 pair B (GPUs 2,3, port 8091)
    assert "**tmux 창 0**은 쌍 A(GPU 0,1, 포트 8090), **tmux 창 1**은 쌍 B(GPU 2,3, 포트 8091)" in step
    prep = step.split("**준비** (tmux 창 0 안에서):", 1)[1].split("**두 창 동시에**", 1)[0]
    assert [ln for ln in prep.splitlines() if ln.startswith("$ ")] == cmds[:4]
    window_0 = step.split("**tmux 창 0** (쌍 A: GPU 0,1, 포트 8090.", 1)[1].split(
        "**tmux 창 1** (쌍 B", 1)[0]
    window_1 = step.split("**tmux 창 1** (쌍 B: GPU 2,3, 포트 8091.", 1)[1].split(
        "**두 창이 모두 끝나면**", 1)[0]
    for window, run_ in ((window_0, cmds[5]), (window_1, cmds[7])):
        lines = [ln for ln in window.splitlines() if ln.startswith("$ ")]
        assert lines == [ROT_ECHO, run_]
        assert "약 3.5시간" in window and "export" not in window
    assert "단계 29" in window_0.splitlines()[0] and "단계 28" in window_1.splitlines()[0]
    # each phase on the pair of its batch-5 baseline
    assert "5차 단계와 **같은 GPU 쌍**에서 돌린다" in step
    done = step.split("**두 창이 모두 끝나면**", 1)[1]
    assert done.startswith(" tmux 창 0 안에서")
    assert [ln for ln in done.splitlines() if ln.startswith("$ ")] == cmds[8:]
    # no gen-tasks: batch 5's task files; a missing one goes home, gen-tasks is not run
    assert not any("gen-tasks" in c for c in cmds)
    assert "**과제 만들기(`gen-tasks`)는 하지 않는다.**" in step
    assert "`gen-tasks`를 돌리지 않는다" in step and "그 메시지를 집으로 보낸다" in step
    assert "--tasks-dir" not in "\n".join(cmds)
    # stray terminal characters at a returned prompt: Ctrl+C once before typing
    assert "`Ctrl+C`를 한 번 누른다" in window_1
    # the checks: status lines as step 18, two generation-cap lines (28: 160, 29: 64)
    assert "9단계와 같다" in window_1 and "`131072`" in window_1 and "`q8_0/q4_0`" in window_1
    assert "두 줄이 나와야 한다" in done
    assert '`phase28`(S8)의 줄은 모두 `"n_predict": 160`' in done
    assert '`phase29`(S6)의 줄은 모두 `"n_predict": 64`' in done
    for log in ("console_post6_A.log", "console_post6_B.log"):
        assert step.count(f"2>&1 | tee -ai results/{log}") == 1, log
    # the bundle's sha256 written down; the KV buffer sizes (읽기 규칙 4) from its server logs
    bundle = done.split("$ python -m memcliff bundle --run-id run_post6", 1)[1]
    assert "`sha256 <값>`이 나온다. 그 값을 적어" in bundle and "server_logs/" in bundle
    # the answer checks (step 16) are not applied to batch 6
    assert "확인 도우미(16단계: `analyze-verify`, `ask`)는 6차 자료에 쓰지 않는다" in step
    # home: the bundle alone into its own folder (task folders unchanged), never public
    home = step.split("집 Windows PowerShell에서", 1)[1]
    assert [ln for ln in home.splitlines() if ln.startswith("PS> ")] == [
        r"PS> mkdir E:\memcliff-results\batch6 -Force",
        r"PS> cd E:\memcliff-results\batch6",
        "PS> scp cpsgpu:~/memory-cliff/memcliff_run_post6.tar.gz ."]
    assert "복사하지 않는다" in home and "GPL-3.0" in home and "공개하는 곳에 두지 않는다" in home
    assert not [ln for ln in home.splitlines() if ln.startswith("$ ")]
    assert "`batch6`" in home
    for name in BATCH6_TABLES.values():
        assert f"`{name}`" in home, name


def test_runbook_step_19_n_predict_check_reads_the_records(tmp_path):
    # the check's grep runs on the answer files the step's `run` commands write
    # (cli._phase_job: results/run_post6/phase<N>, Job.answers_path), one record per condition
    # (runner.run_condition: a request refused, so recorded invalid, with its n_predict)
    def refused(url, json=None, timeout=None):
        raise requests.ConnectionError("refused")
    want = {}
    for args in _step_19_memcliff("run "):
        for number in args.phases:
            phase = next(ph for ph in PHASES if ph.number == number)
            job = cli._phase_job(args, phase)
            for kv in phase.kvs:
                path = job.answers_path(kv)
                for sc in phase.scenarios:
                    task = Task(task_key(MODEL[phase.combo_id], sc, 2048, 0, 0),
                                MODEL[phase.combo_id], sc, 2048, 0, 0, "prompt", 2048, "x")
                    run_condition("http://127.0.0.1:1", [task], phase.combo_id, kv,
                                  tmp_path / path, post=refused,
                                  stamp={"ctx": 131072, "repo_commit": "abc1234"})
                want[str(path)] = 160 if phase.scenarios == (Scenario.S8,) else 64
    assert len(want) == 2
    grep = next(c[2:] for c in _step_19_commands("$ grep") if "n_predict" in c)
    out = subprocess.run(["bash", "-c", grep], cwd=tmp_path, capture_output=True, text=True,
                         check=True).stdout
    got = {}
    for line in out.splitlines():
        count, rest = line.split(None, 1)
        path, value = rest.rsplit(':"n_predict": ', 1)
        assert count == "1", line
        got[path] = int(value)
    assert got == want
    # the step reads it so: two lines, phase 28 (S8) 160, phase 29 (S6) 64
    assert {p.split("/")[2]: (p.split("/")[3], v) for p, v in got.items()} == {
        "phase28": ("answers_C3_q8_0-q4_0.jsonl", 160),
        "phase29": ("answers_C3_q8_0-q4_0.jsonl", 64)}


def test_runbook_step_19_status_check_passes_good_status_lines(tmp_path):
    # the status grep prints nothing for the line a condition that ended ok at server ctx
    # 131072 writes (cli: "ctx_used": 131072, "oom_lengths": []), and prints any other
    grep = next(c[2:] for c in _step_19_commands("$ grep") if "status.jsonl" in c)
    job = tmp_path / "results" / "run_post6" / "phase28"
    job.mkdir(parents=True)
    good = {"phase": 28, "combo": "C3", "kv": K8V4, "status": "ok", "ctx_used": 131072,
            "oom_lengths": []}
    (job / "status.jsonl").write_text(json.dumps(good) + "\n")
    out = subprocess.run(["bash", "-c", grep], cwd=tmp_path, capture_output=True, text=True)
    assert (out.returncode, out.stdout) == (1, "")
    bad = {**good, "status": "error", "ctx_used": 100352, "oom_lengths": [129024]}
    with open(job / "status.jsonl", "a") as f:
        f.write(json.dumps(bad) + "\n")
    out = subprocess.run(["bash", "-c", grep], cwd=tmp_path, capture_output=True, text=True)
    assert out.stdout == json.dumps(bad) + "\n"


# ---------------------------------------------------------------- command line
def test_cli_lines_and_exit_codes(world, tmp_path, monkeypatch, capsys):
    results, files = world
    monkeypatch.chdir(tmp_path)          # tasks/ and tasks_rep2/ relative to the working folder
    write_job(results / "run1" / "phase9",
              grid("C3", F16, ["S1"], wrong=lambda sc, n, d, r: n == 2048 and d == 0), files)
    write_job(results / "run_post" / "phase10",
              grid("C3", Q8, ["S1"], wrong=lambda sc, n, d, r: n >= 65536 and d < 2), files)
    assert main(["analyze-posthoc"]) == 0               # "not run" is not an error
    out = capsys.readouterr().out
    lines = {line.split(":")[0].strip(): line for line in out.splitlines() if ": " in line}
    assert lines["gemma_q8_vs_f16_S1"].startswith("  gemma_q8_vs_f16_S1: ok, diff -0.125 [")
    p = sign_flip_p([-2] * REPS + [-3] * REPS + [0] * (REPS * 3))
    holm_p = min(1.0, 9 * p)                    # the 8 other primary comparisons count as p = 1
    assert (f"p {p:.3g}, Holm p {holm_p:.3g}; pairs 200/200, b 5 c 30"
            in lines["gemma_q8_vs_f16_S1"])
    assert "Holm over the 9 primary comparisons (one not ok counts as p = 1; alpha 0.05)" in out
    assert lines["interim"].startswith("interim: 8 of 9 primary comparisons not ok or short of "
                                       "pairs (gemma_konly_vs_f16_S1 not run; ")
    assert lines["gemma_q4_vs_f16_S7"].startswith(
        "  gemma_q4_vs_f16_S7: not run, diff - [-, -], p -, Holm p -;")
    assert "Holm p - (secondary, not corrected)" in lines["gemma_q4_rotoff_vs_roton_S1"]
    # one line per comparison: 11 of batches 1-2, then 7 of batch 3, 8 of batch 4, 3 of batch 5
    # and 4 of batch 6, each under its own heading
    batch12, batch3 = out.split("\npost-hoc batch 3 (")
    batch3, batch4 = batch3.split("\npost-hoc batch 4 (")
    batch4, batch5 = batch4.split("\npost-hoc batch 5 (")
    batch5, batch6 = batch5.split("\npost-hoc batch 6 (")
    for part, n in ((batch12, 11), (batch3, 7), (batch4, 8), (batch5, 3), (batch6, 4)):
        assert sum(re.match(r"  \w+: (ok|not run|error), ", line) is not None
                   for line in part.splitlines()) == n
    assert lines["gemma_q4_vs_f16_S1_rep_pooled"].startswith(
        "  gemma_q4_vs_f16_S1_rep_pooled: not run, diff - [-, -], p -, Holm p -; tasks_rep2: "
        "run_rep2/phase12 not found [A, B]; ")
    assert lines["batch 3 interim"].startswith("batch 3 interim: 5 of 5 primary comparisons ")
    assert lines["batch 4 interim"].startswith("batch 4 interim: 6 of 6 primary comparisons ")
    assert lines["batch 5 interim"].startswith("batch 5 interim: 3 of 3 primary comparisons ")
    assert lines["batch 6 interim"].startswith("batch 6 interim: 4 of 4 primary comparisons ")
    assert lines["gemma_k8v4_vs_q4_S6"] == (
        "  gemma_k8v4_vs_q4_S6: not run, diff - [-, -], p -, Holm p -; run_post6/phase29 not "
        "found [A]; run_post5/phase25 not found [B] (trials A 0, B 0)")
    assert lines["qwen_q4_vs_f16"] == (
        "  qwen_q4_vs_f16: not run, diff - [-, -], p -, Holm p -; run_post4/phase23 not found "
        "[A, B] (trials A 0, B 0)")
    assert lines["llama8b_q4_vs_f16_S8"] == (
        "  llama8b_q4_vs_f16_S8: not run, diff - [-, -], p -, Holm p -; run_post5/phase27 not "
        "found [A, B] (trials A 0, B 0)")
    assert "post-hoc memory curves: none (" in out
    assert out.rstrip().endswith("summary.json, comparisons.csv, success_by_length.csv, "
                                 "comparisons_batch3.csv, success_by_length_batch3.csv, "
                                 "comparisons_batch4.csv, success_by_length_batch4.csv, "
                                 "comparisons_batch5.csv, success_by_length_batch5.csv, "
                                 "errors_by_length_batch5.csv, reference_by_length_batch5.csv, "
                                 "comparisons_batch6.csv, success_by_length_batch6.csv, "
                                 "errors_by_length_batch6.csv")
    assert "f16 rotation check" in out and (tmp_path / "analysis/posthoc/summary.json").is_file()
    # a side run with the wrong rotation: exit 1
    write_job(results / "run_rot" / "phase14", grid("C3", Q4, ["S1"]), files)
    assert main(["analyze-posthoc", "--results-dir", "results", "--out", "elsewhere"]) == 1
    out = capsys.readouterr().out
    assert "gemma_q4_rotoff_vs_f16_S1: error, " in out and "rotation mismatch" in out
    assert (tmp_path / "elsewhere" / "comparisons.csv").is_file()
    assert (tmp_path / "elsewhere" / "comparisons_batch3.csv").is_file()
    assert (tmp_path / "elsewhere" / "comparisons_batch4.csv").is_file()
    assert (tmp_path / "elsewhere" / "errors_by_length_batch5.csv").is_file()
    assert (tmp_path / "elsewhere" / "errors_by_length_batch6.csv").is_file()
    # a batch-5 comparison the only one of batches 1-5 with status error: exit 1 too (batch 6's
    # S6 comparisons read the same run_post5/phase25 sides as B, so they are errors as well)
    shutil.rmtree(results / "run_rot")
    write_batch_5_tasks(tmp_path / "tasks", files)
    write_batch_5_runs(results, files)
    set_env(results / "run_post5" / "phase25", ROT_OFF)
    assert main(["analyze-posthoc", "--out", "third"]) == 1
    out = capsys.readouterr().out
    errors = [line.split(":")[0].strip() for line in out.splitlines()
              if re.match(r"  \w+: error, ", line)]
    assert errors == ["gemma_q4_vs_f16_S6", "gemma_k8v4_vs_f16_S6", "gemma_k8v4_vs_q4_S6"]
    # a batch-6 comparison the only one with status error: exit 1 too
    set_env(results / "run_post5" / "phase25", {})
    write_batch_6_runs(results, files)
    set_env(results / "run_post6" / "phase28", ROT_OFF)
    assert main(["analyze-posthoc", "--out", "fourth"]) == 1
    out = capsys.readouterr().out
    errors = [line.split(":")[0].strip() for line in out.splitlines()
              if re.match(r"  \w+: error, ", line)]
    assert errors == ["gemma_k8v4_vs_f16_S8", "gemma_k8v4_vs_q4_S8"]
