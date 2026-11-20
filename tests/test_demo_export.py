"""Tests for memcliff.demo_export (export-demo, the offline demo page's data): determinism,
the size limit, the schema the page reads, the selection rule, the per-trial content and the
metrics (the same functions as analyze-verify)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest

from memcliff import ask, demo_export, verify
from memcliff.cli import main
from memcliff.config import COMBOS, DEPTHS, REPS, Scenario, trial_key
from memcliff.demo_export import (
    CONTEXT_CHARS, EVIDENCE_CHARS, EXCERPT_CHARS, MAX_BYTES, PAGE_KEYS, DemoExportError,
    build_demo_data, clip, excerpt, export_demo, parse, pick_order, render, select_trials,
)
from memcliff.tasks import ANSWER_INSTRUCTION, Task, task_key, write_tasks

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "demo"
LLAMA = COMBOS["C1"].model.id
ANSWER = "4817305"
OTHER = "7654321"              # in the document, but not the answer
QUESTION = "What is the access code for the old archive room?"
LENGTHS3 = (2048, 32768, 65536)
CELLS = [(n, d, r) for n in LENGTHS3 for d in range(len(DEPTHS)) for r in range(REPS)]
FILLER = " ".join(f"word{i}" for i in range(400))       # a long essay line around the needle


def steps(*margins: float) -> list:
    return [[["t", (1 + m) / 2], ["u", (1 - m) / 2]] for m in margins]


def llama_prompt(document: str, question: str) -> str:
    return ("<|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December "
            "2023\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>"
            f"\n\n{document}\n\n{question} {ANSWER_INSTRUCTION}<|eot_id|><|start_header_id|>"
            "assistant<|end_header_id|>\n\n")


def document(n: int, d: int, r: int) -> str:
    return "\n".join([f"Essay start {n} {d} {r}.",
                      f"{FILLER} The access code for the old archive room is {ANSWER}. {FILLER}",
                      f"Another line mentions {OTHER} in passing, {FILLER}",
                      "The end."])


def write_tasks_dir(tasks_dir: Path) -> dict[str, str]:
    tasks = [Task(task_key(LLAMA, Scenario.S2, n, d, r), LLAMA, Scenario.S2, n, d, r,
                  llama_prompt(document(n, d, r), QUESTION), n, ANSWER) for n, d, r in CELLS]
    files = {"S2.jsonl": write_tasks(tasks, tasks_dir / LLAMA / "S2.jsonl")}
    (tasks_dir / LLAMA / "manifest.json").write_text(json.dumps(files))
    return files


def answer(kv: str, n: int, d: int, r: int) -> tuple[str, float]:
    """(output, margin). q4_0-q4_0: at 65536 depth 0 a value not in the document, at (65536,
    1, 0) a value of another line with low confidence, at (2048, 2, 0) a refusal; f16 always
    right."""
    if kv == "q4_0-q4_0":
        if n == 65536 and d == 0:
            return "1234567", 0.95
        if (n, d, r) == (65536, 1, 0):
            return f"The code is {OTHER}.", 0.5
        if (n, d, r) == (2048, 2, 0):
            return "I don't know.", 0.3
    return ANSWER, 0.95


def write_job(job_dir: Path, kvs, files: dict, env: dict | None = None) -> None:
    job_dir.mkdir(parents=True)
    (job_dir / "job_meta.json").write_text(json.dumps(
        {"env_vars": env or {}, "tasks": {"model_id": LLAMA, "files": files}}))
    for kv in kvs:
        with open(job_dir / f"answers_C1_{kv}.jsonl", "w") as f:
            for n, d, r in CELLS:
                output, margin = answer(kv, n, d, r)
                f.write(json.dumps({
                    "trial": trial_key("C1", kv, Scenario.S2, n, d, r),
                    "task_key": task_key(LLAMA, Scenario.S2, n, d, r), "combo": "C1", "kv": kv,
                    "model_id": LLAMA, "scenario": "S2", "length": n, "depth_idx": d, "rep": r,
                    "output": output, "top2": steps(margin, margin), "valid": True,
                    "ctx": 131072}) + "\n")


def fake_table() -> dict:
    row = {"length": 32768, "reliable_lo": 16384, "reliable_hi": 65536, "censored": False,
           "stop_reason": "below_threshold"}
    return {"source": "test", "run_id": "run1", "threshold": 0.9,
            "lengths": {"C1": {"f16-f16": {"S2": row}, "q4_0-q4_0": {"S2": row}}}}


def fit_rows() -> list[dict]:
    rows = []
    for kv, docs, ctxs in (("f16-f16", (51200, 47104, 43008), (53248, 49152, 45056)),
                           ("q4_0-q4_0", (129024,) * 3, (131072,) * 3)):
        for reserve, doc, ctx in zip((0.5, 1.0, 1.5), docs, ctxs):
            rows.append({"combo": "C1", "kv": kv, "gpu_gib": 12, "reserve_gib": reserve,
                         "ctx": ctx, "doc_length": doc, "extrapolated": False})
        rows.append({"combo": "C1", "kv": kv, "gpu_gib": 8, "reserve_gib": 1.0, "ctx": 2048,
                     "doc_length": 0, "extrapolated": False})
    return rows


@pytest.fixture
def world(tmp_path):
    files = write_tasks_dir(tmp_path / "tasks")
    results = tmp_path / "results"
    write_job(results / "run1" / "phase1", ("f16-f16", "q4_0-q4_0"), files)
    summary = tmp_path / "analysis" / "run1" / "summary.json"
    summary.parent.mkdir(parents=True)
    summary.write_text(json.dumps({"run_id": "run1", "fit_lengths": fit_rows()}))
    return tmp_path


def export(world: Path, out: str = "data.js", runs=(("run1", "tasks"),), **kw) -> dict:
    return export_demo(world / "results", world / out, runs,
                       summary_path=world / "analysis" / "run1" / "summary.json",
                       base_dir=world, table=fake_table(), reps=200, **kw)


# ---------------------------------------------------------------- selection
def test_select_trials_rule():
    rows = []
    for kv in ("f16-f16", "q4_0-q4_0"):
        for n in (2048, 4096):
            for i in range(5):
                rows.append({"run_id": "run1", "combo": "C1", "kv": kv, "scenario": "S2",
                             "length": n, "trial": f"C1|{kv}|S2|{n}|{i}|0",
                             "correct": not (kv == "q4_0-q4_0" and n == 4096 and i < 4)})
    df = pd.DataFrame(rows)
    chosen = df.loc[select_trials(df)]
    # every wrong answer
    assert set(df.index[~df["correct"]]) <= set(chosen.index)
    for (kv, n), part in chosen[chosen["correct"]].groupby(["kv", "length"]):
        pool = df[(df["kv"] == kv) & (df["length"] == n) & df["correct"]]
        expect = sorted(pool["trial"], key=lambda t: pick_order("run1", t))[:2]
        assert sorted(part["trial"]) == sorted(expect)
    # q4 at 4096: one correct answer only, so one
    assert len(chosen[(chosen["kv"] == "q4_0-q4_0") & (chosen["length"] == 4096)]) == 5
    assert len(chosen) == 2 + 2 + 2 + 5
    assert select_trials(df) == select_trials(df.sample(frac=1, random_state=3).sort_index())


def test_export_selection_and_determinism(world):
    data = export(world)
    first = (world / "data.js").read_bytes()
    export(world, "again.js")
    assert (world / "again.js").read_bytes() == first           # same input, same bytes
    text = first.decode("utf-8")
    assert text.startswith("//") and "\nwindow.DEMO_DATA = {" in text and text.endswith("};\n")
    assert parse(text) == parse(render(data))
    assert parse(text)["trials"] == json.loads(json.dumps(data["trials"]))
    trials = data["trials"]
    by = {(t["kv"], t["length"], t["depth_idx"], t["rep"]): t for t in trials}
    f16 = [t for t in trials if t["kv"] == "f16-f16"]
    q4 = [t for t in trials if t["kv"] == "q4_0-q4_0"]
    assert len(f16) == 3 * 2 and all(t["correct"] for t in f16)
    wrong = [t for t in q4 if not t["correct"]]
    assert len(wrong) == 5 + 1 + 1 and len(q4) == len(wrong) + 3 * 2
    assert ("q4_0-q4_0", 2048, 2, 0) in by and ("q4_0-q4_0", 65536, 1, 0) in by
    conds = {(c["kv"], c["scenario"]): c for c in data["conditions"]}
    assert conds[("q4_0-q4_0", "S2")] == {"run_id": "run1", "data": "reference", "combo": "C1",
                                          "kv": "q4_0-q4_0", "scenario": "S2", "n": 75,
                                          "n_wrong": 7, "n_selected": 13}
    run = data["sources"]["runs"][0]
    assert (run["label"], run["n_valid"], run["n_selected"]) == ("기준 데이터", 150, 19)
    assert len(render(data).encode("utf-8")) <= MAX_BYTES


def test_size_limit(world):
    with pytest.raises(DemoExportError, match="more than 1,000"):
        export(world, max_bytes=1000)
    assert not (world / "data.js").exists()


# ---------------------------------------------------------------- what a trial holds
def test_trial_content(world):
    data = export(world)
    by = {(t["kv"], t["length"], t["depth_idx"], t["rep"]): t for t in data["trials"]}
    t = by[("q4_0-q4_0", 65536, 1, 0)]
    c = t["check"]
    assert set(c) == set(verify.CHECK_KEYS)
    assert (c["extracted"], c["absent"], c["low_confidence"], c["warn"]) == (OTHER, False, True,
                                                                            True)
    assert (c["reliable_length"], c["over_reliable"]) == (32768, True)
    assert c["confidence"] == pytest.approx(0.5)
    # evidence: the line holding the value (line 3) cut around it, the line before it to its end
    (ev,) = t["evidence"]
    assert ev["line"] == 3 and [s["line"] for s in ev["lines"]] == [2, 3, 4]
    assert t["evidence_total"] == 1               # how many lines hold the value
    before, hit, after = ev["lines"]
    assert OTHER in hit["text"] and len(hit["text"]) <= len(OTHER) + 2 * EVIDENCE_CHARS
    assert hit["cut_right"] and not hit["cut_left"]
    assert before["cut_left"] and len(before["text"]) <= CONTEXT_CHARS
    assert after == {"line": 4, "text": "The end.", "cut_left": False, "cut_right": False}
    # the same sentences as ask
    assert t["guidance"] == ask.guidance(c, "q4_0-q4_0", document_tokens=65536, own_server=True)
    assert t["guidance"][2].startswith("(3) 메모리가 되면 압축을 낮춰")
    # f16 of the same task, the 32K document of the same slot and KV condition
    assert (t["f16"]["kv"], t["f16"]["correct"], t["f16"]["length"]) == ("f16-f16", True, 65536)
    assert (t["short"]["kv"], t["short"]["length"], t["short"]["correct"]) == ("q4_0-q4_0",
                                                                                32768, True)
    assert t["short"]["trial"] is None or t["short"]["trial"].startswith("run1|C1|q4_0-q4_0|S2|32768")
    # no f16 for an f16 trial, no short document at or below 32K
    f16 = next(x for x in data["trials"] if x["kv"] == "f16-f16" and x["length"] == 65536)
    assert f16["f16"] is None and f16["short"]["kv"] == "f16-f16"
    assert by[("q4_0-q4_0", 2048, 2, 0)]["short"] is None
    refusal = by[("q4_0-q4_0", 2048, 2, 0)]
    assert refusal["failure"] == "refusal" and refusal["check"]["refusal"] is True
    assert refusal["evidence"] == [] and refusal["guidance"][0].startswith("(1) 근거 줄을 보세요: 뽑은 값이 없어")
    absent = by[("q4_0-q4_0", 65536, 0, 0)]
    assert absent["check"]["absent"] is True and absent["check"]["warn"] is True
    assert absent["evidence"] == []
    ok = next(x for x in data["trials"] if x["correct"] and not x["check"]["warn"])
    assert ok["guidance"] == []


def test_task_content(world):
    data = export(world)
    t = next(x for x in data["trials"] if (x["kv"], x["length"], x["depth_idx"], x["rep"]) ==
             ("q4_0-q4_0", 65536, 1, 0))
    task = data["tasks"][t["task"]]
    assert (task["question"], task["answer"]) == (QUESTION, ANSWER)
    assert task["task_key"] == task_key(LLAMA, Scenario.S2, 65536, 1, 0)
    assert [(r["kv"], r["correct"]) for r in task["results"]] == [("f16-f16", True),
                                                                  ("q4_0-q4_0", False)]
    assert task["short_task"] == "tasks|" + task_key(LLAMA, Scenario.S2, 32768, 1, 0)
    assert [r["kv"] for r in task["short_results"]] == ["f16-f16", "q4_0-q4_0"]
    ex = task["excerpt"]
    doc = document(65536, 1, 0)
    assert ex["found"] and ex["needle_line"] == 2 and ex["doc_chars"] == len(doc)
    (seg,) = ex["lines"]
    assert seg["line"] == 2 and ANSWER in seg["text"] and seg["cut_left"] and seg["cut_right"]
    assert len(seg["text"]) <= 2 * EXCERPT_CHARS + len(ANSWER)      # never the whole document
    small = data["tasks"]["tasks|" + task_key(LLAMA, Scenario.S2, 2048, 2, 0)]
    assert small["short_task"] is None and small["short_results"] is None


def test_excerpt_log_line_and_numbers():
    lines = [f"Dec 10 07:{i:02d}:00 LabSZ sshd[{i}]: Failed password for root from 10.0.0.{i}"
             for i in range(60)]
    lines[30] = "Dec 10 07:30:00 LabSZ sshd[30]: Accepted publickey for svc from 192.0.2.155 port 1"
    doc = "\n".join(lines)
    ex = excerpt(doc, "192.0.2.155", 0.5, "S6", chars=200)
    assert ex["needle_line"] == 31
    hit = next(s for s in ex["lines"] if s["line"] == 31)
    assert hit["text"] == lines[30] and not hit["cut_left"] and not hit["cut_right"]
    # numbered as verify.evidence_lines numbers them
    assert verify.evidence_lines(doc, "192.0.2.155")[0]["line"] == 31
    whole = [s for s in ex["lines"] if not s["cut_left"] and not s["cut_right"]]
    assert all(s["text"] == lines[s["line"] - 1] for s in whole)
    assert sum(len(s["text"]) for s in ex["lines"]) <= len(lines[30]) + 2 * 200 + 10
    # the occurrence nearest the depth; none: the start, found False
    twice = "a 4817305 b\n" + "x " * 500 + "\nc 4817305 d"
    assert excerpt(twice, ANSWER, 1.0, "S2", chars=5)["needle_line"] == 3
    assert excerpt(twice, ANSWER, 0.0, "S2", chars=5)["needle_line"] == 1
    none = excerpt("no needle here\nat all", ANSWER, 0.5, "S2", chars=5)
    assert none["found"] is False and none["needle_line"] is None and none["lines"][0]["line"] == 1


def test_clip_cuts_at_spaces():
    text = "alpha beta gamma delta epsilon zeta"
    c = clip(text, 8, 20)                       # "ta gamma del" -> whole words
    assert c == {"text": "gamma", "cut_left": True, "cut_right": True}
    assert clip(text, 0, len(text)) == {"text": text, "cut_left": False, "cut_right": False}
    hexes = "0123456789abcdef" * 8                 # no space: cut where asked
    assert clip(hexes, 10, 30)["text"] == hexes[10:30]


# ---------------------------------------------------------------- lengths and metrics
def test_two_lengths(world):
    data = export(world)
    rows = {r["kv"]: r for r in data["lengths"]}
    assert list(rows) == ["f16-f16", "q4_0-q4_0"]
    assert rows["f16-f16"]["fit"] == {"doc_length": 47104, "ctx": 49152, "lo": 43008,
                                      "hi": 51200, "extrapolated": False, "capped": False}
    assert rows["q4_0-q4_0"]["fit"]["capped"] is True
    assert rows["f16-f16"]["reliable"] == [{"scenario": "S2", "length": 32768,
                                            "reliable_lo": 16384, "reliable_hi": 65536,
                                            "censored": False,
                                            "stop_reason": "below_threshold"}]
    assert rows["f16-f16"]["model_id"] == LLAMA


def test_metrics_computed_as_analyze_verify(world):
    data = export(world)
    m = data["metrics"]
    assert (m["source"], m["path"]) == ("export-demo", None)
    ref, test = m["sections"]
    assert (ref["data"], ref["label"], test["label"]) == ("reference", "기준 데이터", "사후 데이터")
    assert test["groups"] == [] and test["runs"] == []
    summary = verify.analyze_verify(world / "results", world / "verify_out", [],
                                    [("run1", "tasks")], base_dir=world, table=fake_table(),
                                    reps=200)
    expect = json.loads(json.dumps([{k: v for k, v in g.items() if k != "data"}
                                    for g in summary["reference"]["groups"]]))
    assert json.loads(json.dumps(ref["groups"])) == expect
    g = ref["groups"][0]
    assert (g["group_by"], g["n"], g["n_warn"], g["n_target"], g["n_caught"]) == ("all", 150, 7,
                                                                                  6, 6)


def test_metrics_from_verify_summary(world):
    verify.analyze_verify(world / "results", world / "verify_out", [("run_post", "tasks")],
                          [("run1", "tasks")], base_dir=world, table=fake_table(), reps=100)
    path = world / "verify_out" / "summary.json"
    data = export(world, verify_summary_path=path)
    m = data["metrics"]
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert (m["source"], m["path"], m["created"]) == ("analyze-verify", str(path),
                                                      saved["created"])
    ref, test = m["sections"]
    assert ref["groups"][0]["n_warn"] == saved["reference"]["groups"][0]["n_warn"]
    assert test["runs"] == [{"run_id": "run_post", "tasks_dir": "tasks", "status": "not run",
                             "n_valid": 0}] and test["groups"] == []
    assert data["sources"]["verify_summary"] == str(path)
    # what the post-hoc section lacks of the plan, as analyze-verify's verdicts say
    assert test["missing"] == saved["verdicts"]["missing"] == [
        f"{run}/{job}" for run, jobs in verify.PLANNED_JOBS.items() for job in jobs]
    assert ref["missing"] == []


def test_sections_say_what_the_plan_lacks(world):
    """run_post with batch 1 only (phases 10, 11): the post-hoc section lacks its phases 15, 16
    and the other planned runs, computed here as from an analyze-verify summary."""
    files = json.loads((world / "tasks" / LLAMA / "manifest.json").read_text())
    write_job(world / "results" / "run_post" / "phase10", ("q8_0-q8_0",), files)
    write_job(world / "results" / "run_post" / "phase11", ("q4_0-f16",), files)
    runs = (("run1", "tasks"), ("run_post", "tasks"))
    lacking = ["run_post/phase15", "run_post/phase16", "run_rot/phase13", "run_rot/phase14",
               "run_rep2/phase12"]
    ref, test = export(world, runs=runs)["metrics"]["sections"]
    assert test["groups"] and test["missing"] == lacking and ref["missing"] == []
    verify.analyze_verify(world / "results", world / "verify_out", [("run_post", "tasks")],
                          [("run1", "tasks")], base_dir=world, table=fake_table(), reps=50)
    path = world / "verify_out" / "summary.json"
    ref, test = export(world, runs=runs, verify_summary_path=path)["metrics"]["sections"]
    assert test["missing"] == lacking
    assert json.loads(path.read_text(encoding="utf-8"))["verdicts"]["missing"] == lacking


def test_post_hoc_run_is_labelled(world):
    files = json.loads((world / "tasks" / LLAMA / "manifest.json").read_text())
    write_job(world / "results" / "run_rot" / "phase13", ("q4_0-q4_0",), files,
              env={"LLAMA_ATTN_ROT_DISABLE": "1"})
    data = export(world, runs=(("run1", "tasks"), ("run_rot", "tasks")))
    rot = [t for t in data["trials"] if t["run_id"] == "run_rot"]
    assert rot and all(t["data"] == "test" and t["rotation"] == "off" for t in rot)
    assert all(t["check"]["over_reliable"] is None for t in rot)        # no check 3
    t = next(x for x in rot if x["length"] == 65536 and not x["correct"])
    assert t["f16"]["run_id"] == "run1"           # the same task's f16 answer from run1
    assert t["short"]["run_id"] == "run_rot"      # the 32K answer of the same run only
    labels = {r["run_id"]: r["label"] for r in data["sources"]["runs"]}
    assert labels == {"run1": "기준 데이터", "run_rot": "사후 데이터"}
    task = data["tasks"][t["task"]]
    assert [(r["run_id"], r["kv"]) for r in task["results"]] == [
        ("run1", "f16-f16"), ("run1", "q4_0-q4_0"), ("run_rot", "q4_0-q4_0")]
    ref, test = data["metrics"]["sections"]
    assert [g["n"] for g in test["groups"] if g["group_by"] == "all"] == [75]


def test_missing_inputs(world):
    with pytest.raises(DemoExportError, match="not found"):
        export(world, runs=(("run_post", "tasks"),))
    with pytest.raises(DemoExportError, match="not found"):
        export_demo(world / "results", world / "x.js", summary_path=world / "nope.json",
                    base_dir=world, table=fake_table())
    with pytest.raises(DemoExportError, match="twice"):
        build_demo_data(world / "results", [("run1", "tasks"), ("run1", "tasks")],
                        summary={"run_id": "run1"}, summary_path="s", base_dir=world)


# ---------------------------------------------------------------- the page and its schema
def check_keys(data: dict) -> None:
    """Every object of window.DEMO_DATA has the keys the page reads (PAGE_KEYS)."""
    def has(obj, kind):
        missing = set(PAGE_KEYS[kind]) - set(obj)
        assert not missing, f"{kind} lacks {sorted(missing)}"

    has(data, "top")
    has(data["rules"], "rules")
    for r in data["sources"]["runs"]:
        has(r, "source_run")
    for c in data["conditions"]:
        has(c, "condition")
    for t in data["trials"]:
        has(t, "trial")
        has(t["check"], "check")
        for e in t["evidence"]:
            has(e, "evidence")
            for s in e["lines"]:
                has(s, "segment")
        for alt in (t["f16"], t["short"]):
            if alt is not None:
                has(alt, "result")
        assert t["task"] in data["tasks"]
    for task in data["tasks"].values():
        has(task, "task")
        has(task["excerpt"], "excerpt")
        for s in task["excerpt"]["lines"]:
            has(s, "segment")
        for r in task["results"] + (task["short_results"] or []):
            has(r, "result")
            assert r["trial"] is None or any(t["id"] == r["trial"] for t in data["trials"])
    for row in data["lengths"]:
        has(row, "length_row")
        if row["fit"] is not None:
            has(row["fit"], "fit")
        for rel in row["reliable"]:
            has(rel, "reliable")
    has(data["metrics"], "metrics")
    for sec in data["metrics"]["sections"]:
        has(sec, "section")
        for r in sec["runs"]:
            has(r, "metrics_run")
        for g in sec["groups"]:
            has(g, "group")
            has(g["stages"], "stages")
            has(g["verdicts"], "verdicts")
            for c in g["length_comparisons"]:
                has(c, "comparison")


def test_schema_has_what_the_page_reads(world):
    check_keys(export(world))
    app = (DEMO / "app.js").read_text(encoding="utf-8")
    assert f"var SCHEMA = {demo_export.SCHEMA};" in app
    for kind, keys in PAGE_KEYS.items():
        for key in keys:
            if kind == "top":
                assert re.search(rf"\bD\.{key}\b", app), f"app.js does not read D.{key}"
            else:
                assert re.search(rf"\.{key}\b", app), f"app.js does not read .{key} ({kind})"


def test_list_warning_badge_reads_the_trials_warn(world):
    """A trial keeps its warning under "check" and a per-setting result (results, f16, short)
    at the top: warnBadge takes the warning itself, and the list item passes t.check.warn
    (passing the trial made every list badge read "경고 없음")."""
    data = export(world)
    trial = data["trials"][0]
    assert "warn" not in trial and isinstance(trial["check"]["warn"], bool)
    assert all("warn" in r and "check" not in r for t in data["trials"]
               for r in (t["f16"], t["short"]) if r is not None)
    assert {t["check"]["warn"] for t in data["trials"]} == {True, False}
    app = (DEMO / "app.js").read_text(encoding="utf-8")
    fn = re.search(r"function warnBadge\((\w+)\) \{(.*?)\n  \}", app, re.S)
    assert fn and fn.group(1) == "warn"
    assert 'if (warn === true) return badge("warn", "⚠ 경고");' in fn.group(2)
    calls = [c for c in re.findall(r"warnBadge\(([^)]*)\)", app) if c != "warn"]
    assert calls and all(re.fullmatch(r"\w+(\.check)?\.warn", c) for c in calls), calls
    item = re.search(r"function trialItem\(t\) \{.*?\n  \}", app, re.S).group(0)
    assert "warnBadge(t.check.warn)" in item
    block = re.search(r"function resultBlock\(r, emptyText\) \{.*?\n  \}", app, re.S).group(0)
    assert "warnBadge(r.warn)" in block


def test_lengths_tab_says_the_fit_length_is_computed():
    html = (DEMO / "index.html").read_text(encoding="utf-8")
    note = re.search(r'<p class="srcnote" id="lengths-source">(.*?)</p>', html, re.S).group(1)
    assert "두 길이 모두" not in html
    assert "믿을 수 있는 길이</b>는 run1에서 잰 값" in note
    assert "들어가는 길이</b>는 잰 값이 아니라 계산한 값" in note
    assert "1,024토큰 단위로 내린" in note and "2,048토큰을 뺐습니다" in note
    app = (DEMO / "app.js").read_text(encoding="utf-8")
    assert '" GiB GPU, 계산)"' in app                   # the fit bar's label
    assert '"들어가는 길이 (계산: 여유 메모리 "' in app     # the legend
    assert '"믿을 수 있는 길이 (측정: 정답률 "' in app


def _js_function(app: str, name: str) -> str:
    """The source of `function <name>(...) { ... }` in app.js (two-space indent)."""
    return re.search(rf"\n  function {name}\(.*?\n  \}}", app, re.S).group(0)


def test_verdict_table_marks_reference_and_provisional_verdicts():
    """Reference (run1) verdicts are titled as a reference; post-hoc verdicts lacking part of
    the plan's test data (the section's "missing", verify.missing_parts) are provisional;
    "confidence beats length" carries the primary comparison's difference and its interval."""
    app = (DEMO / "app.js").read_text(encoding="utf-8")
    assert 'var REFERENCE_VERDICT_CAPTION = "참고 (기준을 정한 데이터 — 판정은 사후 데이터로)";' in app
    assert 'var PROVISIONAL = "일부 run만 — 잠정";' in app
    caption = _js_function(app, "verdictCaption")
    assert 'if (sec.data === "reference") return REFERENCE_VERDICT_CAPTION;' in caption
    assert ("if (missing.length) return VERDICT_CAPTION + \" — \" + PROVISIONAL + \" (빠진 것: \""
            in caption)
    section = _js_function(app, "renderSection")
    assert 'var missing = sec.data === "reference" ? [] : sec.missing;' in section
    assert "r.status !== \"ok\"" not in section           # not re-derived from run statuses
    assert "table(verdictCaption(sec, missing)" in section
    assert '"미리 정한 판정", ["묶음"' not in section
    assert "확신도가 길이보다 낫다 (차이, 95% 구간)" in section
    assert ("pp(c.recall_minus_length) + \" \" + ciText(c.recall_minus_length_ci, true)"
            in section)
    assert "yesNo(g.verdicts.helpful, ref)" in section
    assert 'if (reference) return badge("neutral", v ? "예" : "아니오");' in _js_function(app, "yesNo")


def test_lengths_note_is_limited_to_the_measured_kinds():
    app = (DEMO / "app.js").read_text(encoding="utf-8")
    assert "✓ 들어가는 길이 안쪽은 모두 믿을 수 있는 길이 안입니다." not in app
    lengths = _js_function(app, "renderLengths")
    assert '"✓ 잰 질문 종류(" + measured + ")에서는 들어가는 길이 안쪽이 모두' in lengths
    assert '" (잰 질문 종류: " + measured + ")"' in lengths
    assert "row.reliable.map(function (rel) { return scName(rel.scenario); })" in _js_function(
        app, "measuredText")
    summary = _js_function(app, "initLengths")
    assert '"잰 질문 종류에서 보면, 모델·압축 설정 "' in summary
    assert "재지 않은 질문 종류는 알 수 없습니다." in summary


def test_no_evidence_text_follows_check_1():
    """S3c is compared with punctuation and spacing ignored: in the document (absent false) with
    no literal line is not "not in the document"."""
    app = (DEMO / "app.js").read_text(encoding="utf-8")
    fn = _js_function(app, "noEvidenceText")
    assert "if (c.absent === true) return \"모델이 답한 값 \"" in fn
    assert ('return "문장부호·띄어쓰기를 무시하면 문서에 있으나, 그대로 적힌 줄은 찾지 '
            '못했습니다.";') in fn
    assert fn.index("c.absent === true") < fn.index("문장부호·띄어쓰기를 무시하면")
    assert "noEvidenceText(t)" in _js_function(app, "renderTrial")


def test_page_shows_the_evidence_count_number_note_and_check_2():
    app = (DEMO / "app.js").read_text(encoding="utf-8")
    count = _js_function(app, "evidenceCount")
    assert '"값이 든 줄 총 " + fmtInt(total) + "개 중 처음 " + shown + "개"' in count
    assert "evidenceCount(t)" in _js_function(app, "renderTrial")
    # numbers are compared as bare digits (ask's NUMBER_SCENARIOS), said where check 1 fails
    assert "var NUMBER_SCENARIOS = { S2: true, S7: true };" in app
    assert ask.NUMBER_SCENARIOS == ("S2", "S7")
    assert f'var NUMBER_COMPARE_NOTE = " {ask.NUMBER_COMPARE_NOTE}";' in app
    assert "numberNote(t.scenario)" in _js_function(app, "stageRows")
    # the gauge reads check 2's own result, not the rounded confidence against 0.79
    gauge = _js_function(app, "gauge")
    assert "var low = lowConfidence === true;" in gauge and "conf <= thr" not in gauge
    assert "gauge(c.confidence, c.low_confidence)" in app


def test_page_files_work_offline():
    html = (DEMO / "index.html").read_text(encoding="utf-8")
    assert '<html lang="ko">' in html and 'name="viewport"' in html and 'charset="utf-8"' in html
    assert re.findall(r'<script src="([^"]+)"', html) == ["data.js", "app.js"]
    assert re.findall(r'<link rel="stylesheet" href="([^"]+)"', html) == ["style.css"]
    for name in ("index.html", "app.js", "style.css"):
        text = (DEMO / name).read_text(encoding="utf-8")
        assert not re.search(r"https?://|//cdn|@import|url\(", text), name
        assert "fetch(" not in text and "XMLHttpRequest" not in text, name
    for tab in ("둘러보기", "같은 질문, 다른 설정", "두 길이", "경고 성적"):
        assert tab in html


def test_committed_data_file():
    path = DEMO / "data.js"
    if not path.exists():
        pytest.skip("demo/data.js not generated")
    assert path.stat().st_size <= MAX_BYTES
    data = parse(path.read_text(encoding="utf-8"))
    check_keys(data)
    assert data["schema"] == demo_export.SCHEMA
    assert all(r["data"] == "reference" for r in data["sources"]["runs"])   # run1 only


# ---------------------------------------------------------------- the command
def test_cli_export_demo(world, monkeypatch, capsys):
    monkeypatch.chdir(world)                  # task folders relative to the working folder
    monkeypatch.setattr(verify, "load_reliable_table", lambda *a: fake_table())
    assert main(["export-demo"]) == 0
    out = capsys.readouterr().out
    assert (world / "demo" / "data.js").is_file()
    assert "run1 (tasks, 기준 데이터): 유효 시도 150개 중 19개 (오답 7개 전부" in out
    assert "경고 성적: 이 명령이 verify 함수로 계산" in out
    # an analyze-verify summary in its default place is used
    vs = world / "analysis" / "verify" / "summary.json"
    vs.parent.mkdir(parents=True)
    vs.write_text(json.dumps({"created": "t", "reference": {"runs": [], "groups": []},
                              "test": {"runs": [], "groups": []}}))
    assert main(["export-demo", "--out", "o2.js"]) == 0
    assert "analyze-verify 결과 (analysis/verify/summary.json)" in capsys.readouterr().out
    assert main(["export-demo", "--run", "run_post=tasks"]) == 2
    assert "results/run_post not found" in capsys.readouterr().err
    assert main(["export-demo", "--summary", "missing.json"]) == 2
    assert "missing.json not found" in capsys.readouterr().err
    assert main(["export-demo", "--run", "run1"]) == 2
    assert "RUN=TASKS" in capsys.readouterr().err
