"""Synthetic S8 prompts only: no GPL Sysmon data or real answers in the repository."""
import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import pytest

from memcliff.analysis import AnalysisError
from memcliff.config import COMBOS, Scenario, trial_key
from memcliff.tasks import Task, task_key, write_tasks

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "describe_s8.py"
spec = importlib.util.spec_from_file_location("describe_s8", SCRIPT)
ds = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ds)

ANSWER, DISTRACTOR = "a" * 64, "b" * 64
IMAGE = r"C:\Program Files\demo.exe"


def event(value, image=IMAGE, pid="123", event_id=1):
    return f"EventID={event_id} ProcessId={pid} Image={image} Hashes=SHA256={value}"


def task(prompt=None):
    model = COMBOS["C3"].model.id
    return Task(task_key(model, Scenario.S8, 2048, 0, 0), model, Scenario.S8,
                2048, 0, 0, prompt or event(ANSWER) + "\n" + event(DISTRACTOR),
                2048, ANSWER, (DISTRACTOR,))


def test_lenient_is_case_insensitive_substring_without_changing_strict():
    t = task()
    row = ds.describe_trial(t, DISTRACTOR.upper() + " " + ANSWER.upper())
    assert row["strict"] is False and row["lenient"] is True
    assert row["error_kind"] == "matched_distractor"
    attached = ds.describe_trial(t, "f" + ANSWER.upper() + "f")
    assert attached["strict"] is False and attached["lenient"] is True
    assert not ds.describe_trial(t, ANSWER[:-1])["lenient"]


@pytest.mark.parametrize("image,pid,relation", [
    (IMAGE.upper(), "123", "same_process"),
    (IMAGE.upper(), "456", "same_program"),
    (r"C:\other.exe", "123", "other"),
])
def test_distractor_relations_and_fields(image, pid, relation):
    row = ds.distractor_details([event(ANSWER), event(DISTRACTOR, image, pid)], ANSWER, DISTRACTOR)
    assert row["relation"] == relation
    assert row["line_distance"] == 1 and row["direction"] == "after"
    assert row["multiplicity"] == "single"
    assert ds.fields(event(ANSWER) + r" ParentImage=C:\parent.exe")["Image"] == IMAGE


def test_multiple_distractor_lines_nearest_and_preceding_on_ties():
    lines = [event(DISTRACTOR, pid="999"), "text", event(DISTRACTOR), event(ANSWER),
             event(DISTRACTOR, image=r"C:\other.exe"), "text"]
    r = ds.distractor_details(lines, ANSWER, DISTRACTOR)
    assert (r["n_matching_lines"], r["multiplicity"], r["relation"], r["line_distance"]) == (
        3, "multiple", "same_process", -1)
    with pytest.raises(AnalysisError):
        ds.distractor_details([event(ANSWER), event(ANSWER), event(DISTRACTOR)], ANSWER, DISTRACTOR)
    with pytest.raises(AnalysisError):
        ds.distractor_details([event(ANSWER)], ANSWER, DISTRACTOR)


@pytest.mark.parametrize("n,bin_name", [(1, "1"), (2, "2-5"), (5, "2-5"),
                                       (6, "6-20"), (20, "6-20"), (21, "21+")])
def test_signed_distance_bins(n, bin_name):
    assert ds.distance_bin(n) == ds.distance_bin(-n) == bin_name


def test_partial_prefix_and_hamming_use_extracted_value():
    r = ds.describe_trial(task(), "answer: " + ANSWER[:40].upper())
    assert r["error_kind"] == "partial"
    assert (r["common_prefix"], r["truncated_prefix"], r["hamming"]) == (40, True, None)
    r = ds.describe_trial(task(), "a" * 10 + "c" + "a" * 53)
    assert (r["common_prefix"], r["truncated_prefix"], r["hamming"]) == (10, False, 1)
    r = ds.describe_trial(task(), "deadbeef")
    assert r["error_kind"] == "fabricated" and r["common_prefix"] == 0
    assert r["extracted_length"] == 8 and r["hamming"] is None


@pytest.mark.parametrize("n,bin_name", [(5, "<=5"), (6, "6-20"), (20, "6-20"),
                                       (21, "21-50"), (50, "21-50"), (51, "51+")])
def test_unique_hash_counts_and_bins(n, bin_name):
    values = [f"{i:064x}" for i in range(n)]
    prompt = "\n".join(event(v) for v in values + values[:1])
    prompt += "\n" + event(values[-1].upper()) + "\n" + event("f" * 65)
    t = replace(task(prompt), answer=values[0], distractors=tuple(values[1:]))
    r = ds.describe_trial(t, values[0])
    assert r["n_hashes"] == n and r["hash_bin"] == bin_name


def test_tables_keep_length_kv_and_multiplicity_separate():
    t = task()
    prompts = [t, replace(t, prompt=t.prompt + "\n" + event(DISTRACTOR)),
               replace(t, key=t.key + "other", prompt=t.prompt + "\n" + event("c" * 64))]
    rows = [{**ds.describe_trial(p, output), "combo": "C3", "kv": kv}
            for p, output, kv in ((prompts[0], DISTRACTOR, "f16-f16"),
                                   (prompts[1], DISTRACTOR + " " + ANSWER, "f16-f16"),
                                   (prompts[2], ANSWER, "f16-f16"),
                                   (prompts[0], ANSWER[:40], "q4_0-q4_0"))]
    rows.append({**rows[2], "length": 4096})
    result = ds.tables(rows)
    g = result["grading"].set_index(["kv", "length"])
    assert (g.loc[("f16-f16", 2048), "n"], g.loc[("f16-f16", 2048), "strict_k"],
            g.loc[("f16-f16", 2048), "lenient_k"]) == (3, 1, 2)
    rc = result["distractor_relations"].query("kv == 'f16-f16' and length == 2048")
    assert rc.set_index("multiplicity")["n"].to_dict() == {"single": 1, "multiple": 1}
    assert rc.same_process.sum() == 2
    dc = result["distractor_distances"].query("kv == 'f16-f16' and length == 2048")
    assert dc["1"].sum() == 2
    assert len(result["partial_trials"]) == 1
    counts = result["hash_counts"].query("kv == 'f16-f16' and length == 2048").iloc[0]
    assert (counts["median"], counts["min"], counts["max"]) == (2, 2, 3)
    bins = result["hash_bin_rates"].query("kv == 'f16-f16' and length == 2048").set_index("hash_bin")
    assert bins.loc["<=5", "rate"] == pytest.approx(1 / 3)
    assert bins.loc["6-20", "n"] == 0 and bins.loc["6-20", "k"] == 0
    assert bins.loc["6-20", "rate"] != bins.loc["6-20", "rate"]  # absent != zero success


def test_loader_validates_sha_and_uses_last_trial_then_valid_only(tmp_path):
    for phase, combo in ((26, "C3"), (27, "C1")):
        model = COMBOS[combo].model.id
        t = replace(task(), key=task_key(model, Scenario.S8, 2048, 0, 0), model_id=model)
        folder = tmp_path / "tasks" / model
        invalid = replace(t, key=task_key(model, Scenario.S8, 2048, 0, 1), rep=1)
        digest = write_tasks([t, invalid], folder / "S8.jsonl")
        (folder / "manifest.json").write_text(json.dumps({"S8.jsonl": digest}))
        job = tmp_path / "results" / "run_post5" / f"phase{phase}"
        job.mkdir(parents=True)
        (job / "job_meta.json").write_text(json.dumps({"env_vars": {}, "tasks": {
            "model_id": model, "files": {"S8.jsonl": digest}}}))
        for kv in ("f16-f16", "q4_0-q4_0"):
            rec = {"trial": trial_key(combo, kv, Scenario.S8, 2048, 0, 0),
                   "task_key": t.key, "combo": combo, "kv": kv, "model_id": model,
                   "scenario": "S8", "length": 2048, "depth_idx": 0, "rep": 0,
                   "valid": True, "ctx": 131072, "output": ANSWER}
            invalid_rec = {**rec, "trial": trial_key(combo, kv, Scenario.S8, 2048, 0, 1),
                           "task_key": invalid.key, "rep": 1}
            records = [{**rec, "valid": False, "output": DISTRACTOR}, rec,
                       invalid_rec, {**invalid_rec, "valid": False}]
            (job / f"answers_{combo}_{kv}.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in records))
    rows = ds.load_trials(tmp_path)
    assert len(rows) == 4 and all(r["strict"] for r in rows)
    assert ds.main(["--work", str(tmp_path)]) == 0
    out = tmp_path / "analysis" / "s8_descriptive"
    meta = json.loads((out / "summary.json").read_text())
    assert meta["tests_of_significance"] is False and "Post-execution" in meta["distractor_line_policy"]
    assert len(meta["tables"]) == 7
    assert (out / "partial_trials.csv").read_text().count("\n") == 1
    p = tmp_path / "tasks" / COMBOS["C3"].model.id / "S8.jsonl"
    p.write_text(p.read_text() + "\n")
    with pytest.raises(AnalysisError, match="sha256|differs"):
        ds.load_trials(tmp_path)
