"""Tests for memcliff.verify: the three checks, the reliable-length table, the metrics of
docs/verifier_plan.md on small hand-made data, and analyze-verify on synthetic run folders."""
from __future__ import annotations

import csv
import json
import re
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from memcliff import verify
from memcliff.analysis import _margins, slot_bootstrap_ci
from memcliff.cli import main
from memcliff.config import (
    COMBOS, DEPTHS, LENGTHS, POSTHOC_BATCH12_PHASES, POSTHOC_PHASES, REPLICATION_PHASES,
    REPLICATION_TASKS_DIR, REPS, ROTATION_OFF_PHASES, Scenario, trial_key,
)
from memcliff.posthoc import POSTHOC_COMPARISONS
from memcliff.scoring import extract_value, score
from memcliff.tasks import ANSWER_INSTRUCTION, Task, task_key, write_tasks
from memcliff.verify import (
    CONF_THRESHOLD, ERROR, NOT_RUN, OK, PLANNED_JOBS, analyze_verify, auc, build_reliable_table,
    check, evidence_lines, group_metrics, length_rule_caught, prompt_document, verdicts,
)

ROOT = Path(__file__).resolve().parent.parent
LLAMA = COMBOS["C1"].model.id


def steps(*margins: float) -> list:
    """top2 of a generated answer with these per-token margins (top-1 - top-2)."""
    return [[["t", (1 + m) / 2], ["u", (1 - m) / 2]] for m in margins]


def llama_prompt(document: str, question: str) -> str:
    """A task prompt as Llama 3.1's chat template gives it (system header first)."""
    return ("<|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December "
            "2023\nToday Date: 17 Nov 2026\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>"
            f"\n\n{document}\n\n{question} {ANSWER_INSTRUCTION}<|eot_id|><|start_header_id|>"
            "assistant<|end_header_id|>\n\n")


DOC = ("Some essay text about startups.\n"
       "The access code for the old archive room is 4817305.\n"
       "More text, and an address 192.0.2.155 in a log.\n"
       "The motto of the club is \"The gentle kettle sleeps\".\n"
       "A hash 0123456789ABCDEF0123456789abcdef appears here.\n"
       "The end.")
TABLE = {"source": "test", "run_id": "run1", "threshold": 0.9,
         "lengths": {"C1": {"f16-f16": {
             "S2": {"length": 32768, "reliable_lo": 16384, "reliable_hi": 65536,
                    "censored": False, "stop_reason": "below_threshold"},
             "S3": {"length": None, "reliable_lo": None, "reliable_hi": 2048,
                    "censored": False, "stop_reason": "below_threshold"}}}}}


def run_check(scenario="S2", output="4817305", top2=None, doc_tokens=32768, combo="C1",
              kv="f16-f16", reliable=TABLE, document=DOC) -> dict:
    return check(scenario=scenario, document=document, output=output,
                 top2=steps(0.99) if top2 is None else top2, doc_tokens=doc_tokens,
                 combo=combo, kv=kv, reliable=reliable)


# ---------------------------------------------------------------- the plan
def test_rules_are_the_plan():
    plan = (ROOT / "docs" / "verifier_plan.md").read_text(encoding="utf-8")
    assert f"확신도가 {CONF_THRESHOLD} 이하이면" in plan
    assert "글자 그대로 답하는 질문(" + ", ".join(verify.LITERAL_SCENARIOS) + ")" in plan
    assert ("거절이 아닌 오답의 50% 이상을 잡으면서 경고 비율이 20% 이하" in plan
            and verify.HELPFUL_MIN_RECALL == Fraction(1, 2)
            and verify.HELPFUL_MAX_WARN_RATE == Fraction(1, 5))
    assert "성공률 90% 기준" in plan and verify.RELIABLE_THRESHOLD == 0.9
    assert "10,000회, seed 20261208" in plan
    assert (verify.BOOTSTRAP_REPS, verify.SEED) == (10_000, 20261208)
    # 명확화: verdict 2 compares the confidence rule alone over non-refusal wrong answers
    clarified = plan.split("\n## 명확화 (2026-11-20, 사후 데이터를 보기 전)\n", 1)[1]
    assert "확신도 규칙만(2단계, 확신도 0.79 이하)" in clarified
    assert "거절이 아닌 오답에 대해 잰다" in clarified
    assert verify.LENGTH_COMPARISONS[0] == ("confidence", "non_refusal_wrong")
    assert set(verify.LENGTH_COMPARISONS[1:]) == {("warning", "non_refusal_wrong"),
                                                  ("confidence", "all_wrong"),
                                                  ("warning", "all_wrong")}


# ---------------------------------------------------------------- the checks
def test_confidence_is_the_third_margin():
    for top2 in (steps(0.9, 0.3), steps(0.5), [[["a", 0.7]], [["b", 0.6], ["c", 0.1]]],
                 [[], [["a", 0.8], ["b", 0.1]]]):
        assert verify.confidence(top2) == _margins(top2)[2]
    assert verify.confidence(steps(0.9, 0.3)) == pytest.approx(0.6)
    for empty in (None, [], [[]], float("nan")):
        assert verify.confidence(empty) is None


def test_extract_value_is_what_score_grades():
    cases = [("S2", "The code is 4,817,305.", "4817305"), ("S7", "481-7305", "4817305"),
             ("S3", "Hash: 0123456789ABCDEF0123456789abcdef", "0123456789abcdef0123456789abcdef"),
             ("S6", "From 192.0.2.155.", "192.0.2.155"), ("S2", "I don't know", None),
             ("S1", "smoked paprika", None), ("S3c", "'The Gentle kettle.'", "the gentle kettle"),
             ("S3c", " ... ", None)]
    for sc, output, value in cases:
        assert extract_value(sc, output) == value, (sc, output)
        if sc not in ("S1", "S3c"):
            assert score(Scenario(sc), "0000000", output).extracted == value


def test_evidence_lines():
    doc = "\n".join(["alpha", "the CODE is 4817305", "gamma", "delta 4817305", "epsilon"])
    got = evidence_lines(doc, "code")
    assert got == [{"line": 2, "text": "the CODE is 4817305",
                    "context": [{"line": 1, "text": "alpha"},
                                {"line": 2, "text": "the CODE is 4817305"},
                                {"line": 3, "text": "gamma"}]}]
    two = evidence_lines(doc, "4817305", context=0)
    assert [(e["line"], e["context"]) for e in two] == [
        (2, [{"line": 2, "text": "the CODE is 4817305"}]),
        (4, [{"line": 4, "text": "delta 4817305"}])]
    assert [e["line"] for e in evidence_lines(doc, "4817305", max_lines=1)] == [2]
    edge = evidence_lines(doc, "epsilon", context=2)[0]       # context stops at the last line
    assert [c["line"] for c in edge["context"]] == [3, 4, 5]
    assert evidence_lines(doc, "absent") == [] and evidence_lines(doc, "") == []
    assert verify.value_line_count(doc, "4817305") == 2
    assert verify.value_line_count(doc, "code") == 1 and verify.value_line_count(doc, "") == 0


def test_check_counts_every_line_holding_the_value():
    many = "\n".join(f"line {i}: 4817305" for i in range(7))
    c = run_check(output="4817305", document=many)
    assert len(c["evidence"]) == verify.EVIDENCE_MAX_LINES == 5 and c["evidence_total"] == 7
    assert run_check(output="4817305")["evidence_total"] == 1
    assert run_check(output="9990001")["evidence_total"] == 0          # not in the document
    # the count does not change the warning
    assert c["warn"] is False and c["absent"] is False


def test_s3c_value_in_the_document_without_a_literal_line():
    # check 1 compares S3c with punctuation and spacing ignored (as scoring does); the evidence
    # lines are literal: in the document, but no line holds it as written (the demo says so)
    doc = "First line.\nThe motto is: the gentle kettle, sleeps.\nLast line."
    c = run_check("S3c", "The gentle kettle sleeps", document=doc)
    assert c["absent"] is False and c["evidence"] == [] and c["evidence_total"] == 0


def test_check_value_in_the_document():
    c = run_check(output="The code is 4817305.")
    assert c["extracted"] == "4817305" and c["absent"] is False and c["refusal"] is False
    assert c["confidence"] == pytest.approx(0.99) and c["low_confidence"] is False
    assert c["warn"] is False
    assert [e["line"] for e in c["evidence"]] == [2]
    for sc, output in (("S6", "192.0.2.155"), ("S3", "0123456789abcdef0123456789ABCDEF"),
                       ("S3c", "the GENTLE kettle, sleeps")):
        assert run_check(sc, output)["absent"] is False, sc


def test_check_value_not_in_the_document_warns():
    c = run_check(output="9990001")
    assert c["absent"] is True and c["warn"] is True and c["low_confidence"] is False
    assert c["evidence"] == []
    # a substring check: a value inside a longer string of the document counts as there
    assert run_check(output="1234567")["absent"] is False         # in the hash of DOC
    for sc, output in (("S7", "7654321"), ("S6", "10.0.0.1"), ("S3", "ffffffffffffffff"),
                       ("S3c", "the angry kettle")):
        assert run_check(sc, output)["absent"] is True, sc


def test_check_low_confidence_warns():
    c = run_check(top2=steps(0.9, 0.6))           # mean 0.75
    assert c["low_confidence"] is True and c["absent"] is False and c["warn"] is True
    exactly = run_check(top2=[[["t", CONF_THRESHOLD]]])       # one candidate: margin = p
    assert exactly["confidence"] == CONF_THRESHOLD and exactly["low_confidence"] is True
    assert run_check(top2=steps(0.8))["low_confidence"] is False
    none = run_check(top2=[])
    assert none["confidence"] is None and none["low_confidence"] is None and not none["warn"]


def test_check_refusal_is_reported_apart():
    c = run_check(output="I don't know.", top2=steps(0.95))
    assert c["refusal"] is True and c["extracted"] is None and c["absent"] is None
    assert c["warn"] is False and c["evidence"] == []
    low = run_check(output="Not found.", top2=steps(0.2))      # a refusal can still be warned
    assert low["refusal"] is True and low["warn"] is True
    assert run_check("S1", "It is not mentioned.")["refusal"] is True
    assert run_check("S1", "Smoked paprika.")["refusal"] is False


def test_sentence_questions_have_no_string_check():
    c = run_check("S1", "something nowhere in the text")
    assert c["absent"] is None and c["extracted"] is None and c["warn"] is False
    assert c["evidence"] == []
    assert run_check("S1", "x", top2=steps(0.1))["warn"] is True      # check 2 still applies


def test_check_three_only_for_conditions_in_the_table():
    assert run_check(doc_tokens=65536)["over_reliable"] is True
    at = run_check(doc_tokens=32768)
    assert at["over_reliable"] is False and at["reliable_length"] == 32768
    over = run_check(output="4817305", doc_tokens=129024)
    assert over["over_reliable"] is True and over["warn"] is False     # never part of warn
    for missing in (dict(combo="C3"), dict(kv="q4_0-q4_0"), dict(scenario="S6", output="1.2.3.4"),
                    dict(reliable=None), dict(combo=None), dict(kv=None)):
        c = run_check(**missing)
        assert c["reliable_length"] is None and c["over_reliable"] is None, missing
    nothing_reliable = run_check("S3", "0123456789abcdef0123456789abcdef", doc_tokens=1024)
    assert nothing_reliable["reliable_length"] is None and nothing_reliable["over_reliable"] is True


def test_prompt_document():
    q = "What is the access code for the old archive room?"
    assert prompt_document(llama_prompt(DOC, q)) == DOC
    gemma = (f"<start_of_turn>user\n{DOC}\n\n{q} {ANSWER_INSTRUCTION}<end_of_turn>\n"
             "<start_of_turn>model\n")
    assert prompt_document(gemma) == DOC
    assert prompt_document(f"{DOC}\n\n{q} {ANSWER_INSTRUCTION}") == DOC
    with pytest.raises(ValueError):
        prompt_document("no instruction here")


# ---------------------------------------------------------------- the reliable-length table
def _summary_rows() -> list[dict]:
    rows = []
    for th, length in ((0.8, 129024), (0.9, 98304), (0.95, 65536)):
        rows.append({"combo": "C1", "kv": "f16-f16", "scenario": "S1", "threshold": th,
                     "length": length, "censored": False, "stop_length": 129024,
                     "stop_reason": "below_threshold", "reliable_lo": 16384,
                     "reliable_hi": 129024, "source": "measured"})
    rows.append({"combo": "C3", "kv": "q4_0-q4_0", "scenario": "S1", "threshold": 0.9,
                 "length": None, "censored": False, "stop_length": 2048,
                 "stop_reason": "below_threshold", "reliable_lo": None, "reliable_hi": 4096})
    return rows


def test_build_reliable_table():
    table = build_reliable_table({"run_id": "run1", "reliable_lengths": _summary_rows()})
    assert table["threshold"] == 0.9 and table["run_id"] == "run1"
    assert table["lengths"] == {
        "C1": {"f16-f16": {"S1": {"length": 98304, "reliable_lo": 16384, "reliable_hi": 129024,
                                  "censored": False, "stop_reason": "below_threshold"}}},
        "C3": {"q4_0-q4_0": {"S1": {"length": None, "reliable_lo": None, "reliable_hi": 4096,
                                    "censored": False, "stop_reason": "below_threshold"}}}}
    text = verify.dump_reliable_table(table)
    assert json.loads(text) == table and text == verify.dump_reliable_table(json.loads(text))
    with pytest.raises(ValueError):
        build_reliable_table({"reliable_lengths": [r for r in _summary_rows()
                                                   if r["threshold"] != 0.9]})
    with pytest.raises(ValueError):
        build_reliable_table({"reliable_lengths": _summary_rows() + _summary_rows()[1:2]})


def test_committed_reliable_table():
    table = verify.load_reliable_table()
    assert verify.RELIABLE_TABLE == ROOT / "memcliff" / "data" / "reliable_lengths.json"
    assert verify.RELIABLE_TABLE.read_text(encoding="utf-8") == verify.dump_reliable_table(table)
    assert (table["run_id"], table["threshold"]) == ("run1", 0.9)
    entries = [(c, k, s, e) for c, kvs in table["lengths"].items() for k, scs in kvs.items()
               for s, e in scs.items()]
    assert len(entries) == 29              # every curve of run1
    for c, k, s, e in entries:
        assert c in COMBOS and s in {sc.value for sc in Scenario}
        assert set(e) == {"length", "reliable_lo", "reliable_hi", "censored", "stop_reason"}
        assert e["length"] is None or e["length"] in LENGTHS
    assert table["lengths"]["C1"]["f16-f16"]["S1"]["length"] == 98304
    assert table["lengths"]["C3"]["q4_0-q4_0"]["S1"]["length"] == 16384


# ---------------------------------------------------------------- metrics
def frame(rows) -> pd.DataFrame:
    """Checked trials from (length, depth_idx, rep, correct, failure, absent, confidence), as
    check() gives them: low_confidence = confidence <= CONF_THRESHOLD, warn = absent or low."""
    out = []
    for n, d, r, ok, failure, absent, conf in rows:
        low = None if conf is None else conf <= CONF_THRESHOLD
        out.append({"run_id": "run1", "job": "phase1", "combo": "C1", "kv": "f16-f16",
                    "model_id": LLAMA, "scenario": "S2", "length": n, "depth_idx": d, "rep": r,
                    "correct": ok, "failure": failure, "refusal": failure == "refusal",
                    "extracted": None, "absent": absent, "confidence": conf,
                    "low_confidence": low, "reliable_length": None, "over_reliable": None,
                    "warn": bool(absent) or bool(low)})
    return pd.DataFrame(out)


# (length, depth_idx, rep, correct, failure, absent, confidence)
HAND = [(4096, 0, 0, True, "correct", False, 0.95),
        (4096, 0, 0, True, "correct", False, 0.70),          # low: false alarm
        (4096, 0, 1, False, "wrong_value", True, 0.85),      # absent: caught by check 1 only
        (4096, 0, 1, True, "correct", False, 0.85),
        (2048, 0, 0, False, "refusal", None, 0.60),          # refusal, low
        (2048, 0, 0, True, "correct", False, 0.99),
        (2048, 0, 1, False, "partial", False, 0.50),         # low: caught by check 2
        (2048, 0, 1, True, "correct", False, 0.97)]


def by_rule(m: dict) -> dict:
    return {(c["rule"], c["targets"]): c for c in m["length_comparisons"]}


def test_metrics_by_hand():
    m = group_metrics(frame(HAND))
    assert (m["n"], m["n_slots"], m["n_warn"]) == (8, 2, 4)
    assert m["warn_rate"] == 1 / 2
    assert (m["n_wrong"], m["n_refusal"], m["n_target"], m["n_caught"]) == (3, 1, 2, 2)
    assert m["recall"] == 1.0
    assert (m["n_caught_wrong"], m["recall_all_wrong"]) == (3, 1.0)
    assert m["precision"] == 3 / 4
    assert (m["n_correct"], m["n_false_alarm"], m["false_alarm_rate"]) == (5, 1, 1 / 5)
    # target 0.50 < every correct (5); 0.85: 3 above, 1 tie, 1 below -> 8.5 of 10 pairs
    assert m["auc"] == pytest.approx(8.5 / 10)
    assert m["auc_all_wrong"] == pytest.approx(13.5 / 15)          # + the refusal at 0.60
    assert m["stages"]["n_refusal_shown"] == 1
    assert (m["stages"]["n_absent"], m["stages"]["n_low_confidence"]) == (1, 3)
    # slot bootstrap: the warn rate as analysis.slot_bootstrap_ci over the slot sums
    # (slot (0,0): 2 of 4 warned, (0,1): 2 of 4)
    assert m["warn_rate_ci"] == pytest.approx(slot_bootstrap_ci([2, 2], [4, 4]))
    # recall: only slot (0,1) has targets (both caught); resamples without it are skipped
    assert m["recall_ci"] == (1.0, 1.0)

    comparisons = by_rule(m)
    assert [c["role"] for c in m["length_comparisons"]] == ["primary"] + ["secondary"] * 3
    # primary: the confidence rule alone warns 3 (rows 2, 5, 7) and catches row 7 of the 2
    # targets; the length rule's 3 warnings go to the 4 trials of 4096 (one target): 3/4
    conf = comparisons[("confidence", "non_refusal_wrong")]
    assert m["length_comparisons"][0] is conf
    assert conf["comparison"] == "confidence_vs_length"
    assert (conf["n_warn"], conf["n_targets"], conf["caught"], conf["recall"]) == (3, 2, 1, 0.5)
    assert (conf["length_caught"], conf["length_recall"]) == (0.75, 0.375)
    assert conf["recall_minus_length"] == pytest.approx(0.125)
    assert conf["recall_ci"] == (0.5, 0.5)
    lo, hi = conf["length_recall_ci"]
    assert lo <= 0.375 <= hi
    # secondary: the full warning (4 warnings: all of 4096), and recall over all wrong answers
    warning = comparisons[("warning", "non_refusal_wrong")]
    assert (warning["n_warn"], warning["caught"], warning["length_caught"]) == (4, 2, 1.0)
    assert warning["recall_minus_length"] == pytest.approx(0.5)
    conf_all = comparisons[("confidence", "all_wrong")]
    assert (conf_all["n_targets"], conf_all["caught"], conf_all["length_caught"]) == (3, 2, 0.75)
    assert conf_all["recall_minus_length"] == pytest.approx(2 / 3 - 1 / 4)
    warn_all = comparisons[("warning", "all_wrong")]
    assert (warn_all["caught"], warn_all["length_caught"]) == (3, 1.0)
    assert m["verdicts"] == {"helpful": False, "confidence_beats_length": True}


def test_verdict_two_compares_the_confidence_rule_alone():
    # check 1 catches the only target (at the shorter length); check 2 warns one correct
    # answer at the longer length. The length rule with check 2's one warning catches nothing:
    # 0 > 0 is no win. With the full warning it would be (1 > 0): secondary only.
    m = group_metrics(frame([(4096, 0, 0, True, "correct", False, 0.70),
                             (4096, 0, 1, True, "correct", False, 0.95),
                             (2048, 0, 0, False, "wrong_value", True, 0.95),
                             (2048, 0, 1, True, "correct", False, 0.95)]))
    comparisons = by_rule(m)
    assert comparisons[("confidence", "non_refusal_wrong")]["caught"] == 0
    assert comparisons[("confidence", "non_refusal_wrong")]["length_caught"] == 0
    assert comparisons[("warning", "non_refusal_wrong")]["caught"] == 1
    assert comparisons[("warning", "non_refusal_wrong")]["length_caught"] == 0
    assert m["verdicts"]["confidence_beats_length"] is False


def test_metrics_without_wrong_answers_or_confidence():
    m = group_metrics(frame([(2048, 0, 0, True, "correct", False, 0.9),
                             (2048, 1, 0, True, "correct", True, None)]))
    assert m["recall"] is None and m["recall_ci"] == (None, None) and m["auc"] is None
    assert m["n_no_confidence"] == 1 and m["false_alarm_rate"] == 0.5
    assert m["verdicts"] == {"helpful": None, "confidence_beats_length": None}
    assert all(c["recall"] is None and c["recall_minus_length_ci"] == (None, None)
               for c in m["length_comparisons"])
    assert group_metrics(frame([])) == {"n": 0}


def test_auc_ties_count_half():
    assert auc([0.5], [0.5]) == 0.5
    assert auc([0.1, 0.5], [0.5, 0.9]) == pytest.approx(3.5 / 4)
    assert auc([0.9], [0.1]) == 0.0
    assert auc([], [0.3]) is None and auc([0.3], []) is None


def test_length_rule_longest_first_with_ties():
    lengths, target = [3, 3, 2, 2, 2, 1], [1, 0, 1, 1, 0, 1]
    assert length_rule_caught(lengths, target, 0) == 0
    assert length_rule_caught(lengths, target, 2) == 1
    assert length_rule_caught(lengths, target, 3) == Fraction(5, 3)      # 1 + 1/3 of 2
    assert length_rule_caught(lengths, target, 6) == 4
    assert length_rule_caught(lengths, target, 9) == 4
    # the bootstrap form gives the same per resample
    n_len = np.array([[2.0, 3.0, 1.0], [4.0, 0.0, 2.0]])
    t_len = np.array([[1.0, 2.0, 1.0], [2.0, 0.0, 2.0]])
    got = verify._length_rule_star(n_len, t_len, np.array([3.0, 5.0]))
    assert got == pytest.approx([5 / 3, float(length_rule_caught([3] * 4 + [1] * 2,
                                                                 [1, 1, 0, 0, 1, 1], 5))])


def test_verdict_rules():
    # verdicts(n, n_warn, n_target, n_caught, conf_caught, length_caught)
    assert verdicts(100, 20, 10, 5, 5, Fraction(4)) == {"helpful": True,
                                                        "confidence_beats_length": True}
    assert verdicts(100, 21, 10, 5, 5, Fraction(4))["helpful"] is False    # warn rate 21 %
    assert verdicts(100, 20, 10, 4, 4, Fraction(4)) == {"helpful": False,
                                                        "confidence_beats_length": False}
    assert verdicts(100, 20, 10, 5, 5, Fraction(11, 2))["confidence_beats_length"] is False
    # verdict 2 counts what the confidence rule alone caught, not the full warning
    assert verdicts(100, 20, 10, 9, 3, Fraction(4))["confidence_beats_length"] is False
    assert verdicts(100, 20, 10, 2, 3, Fraction(5, 2))["confidence_beats_length"] is True
    assert verdicts(100, 20, 0, 0, 0, Fraction(0)) == {"helpful": None,
                                                       "confidence_beats_length": None}


# ---------------------------------------------------------------- analyze-verify
ANSWER = "4817305"
QUESTION = "What is the access code for the old archive room?"
TWO = LENGTHS[:2]
CELLS = [(n, d, r) for n in TWO for d in range(len(DEPTHS)) for r in range(REPS)]


def write_tasks_dir(tasks_dir: Path) -> dict[str, str]:
    doc = f"Essay text.\nThe access code for the old archive room is {ANSWER}.\nMore text."
    tasks = [Task(task_key(LLAMA, Scenario.S2, n, d, r), LLAMA, Scenario.S2, n, d, r,
                  llama_prompt(doc, QUESTION), n, ANSWER) for n, d, r in CELLS]
    files = {"S2.jsonl": write_tasks(tasks, tasks_dir / LLAMA / "S2.jsonl")}
    (tasks_dir / LLAMA / "manifest.json").write_text(json.dumps(files))
    return files


def answer(n: int, d: int, r: int) -> tuple[str, float]:
    """(output, margin): at the longer length depth 0 a value not in the document; one
    correct answer with low confidence; one refusal with low confidence."""
    if n == TWO[1] and d == 0:
        return "1234567", 0.95
    if (n, d, r) == (TWO[1], 1, 0):
        return ANSWER, 0.5
    if (n, d, r) == (TWO[0], 2, 0):
        return "I don't know.", 0.3
    return ANSWER, 0.95


def write_job(job_dir: Path, kv: str, files: dict, env: dict | None = None) -> None:
    job_dir.mkdir(parents=True)
    (job_dir / "job_meta.json").write_text(json.dumps(
        {"env_vars": env or {}, "tasks": {"model_id": LLAMA, "files": files}}))
    with open(job_dir / f"answers_C1_{kv}.jsonl", "w") as f:
        for n, d, r in CELLS:
            output, margin = answer(n, d, r)
            f.write(json.dumps({
                "trial": trial_key("C1", kv, Scenario.S2, n, d, r),
                "task_key": task_key(LLAMA, Scenario.S2, n, d, r), "combo": "C1", "kv": kv,
                "model_id": LLAMA, "scenario": "S2", "length": n, "depth_idx": d, "rep": r,
                "output": output, "top2": steps(margin, margin), "valid": True,
                "ctx": 131072}) + "\n")


@pytest.fixture
def world(tmp_path):
    files = write_tasks_dir(tmp_path / "tasks")
    results = tmp_path / "results"
    write_job(results / "run1" / "phase1", "f16-f16", files)
    write_job(results / "run_rot" / "phase13", "q4_0-q4_0", files,
              env={"LLAMA_ATTN_ROT_DISABLE": "1"})
    return results


def fake_table() -> dict:
    row = {"length": TWO[0], "reliable_lo": TWO[0], "reliable_hi": TWO[1], "censored": False,
           "stop_reason": "below_threshold"}
    return {"source": "test", "run_id": "run1", "threshold": 0.9,
            "lengths": {"C1": {"f16-f16": {"S2": row}, "q4_0-q4_0": {"S2": row}}}}


def by_group(section: dict) -> dict:
    return {(g["group_by"], g["group"]): g for g in section["groups"]}


def test_analyze_verify_end_to_end(world, tmp_path):
    summary = analyze_verify(world, tmp_path / "out", [("run_rot", "tasks"), ("run_post", "tasks")],
                             [("run1", "tasks")], base_dir=tmp_path, table=fake_table(), reps=500)
    runs = {r["run_id"]: r for r in summary["test"]["runs"]}
    assert runs["run_post"]["status"] == NOT_RUN and runs["run_rot"]["status"] == OK
    assert runs["run_rot"]["jobs"] == [{"job": "phase13", "rotation": "off",
                                        "length_check": False, "n_valid": 50}]
    assert not verify.has_errors(summary)
    for data, length_known in (("test", 0), ("reference", 50)):
        g = by_group(summary[data])[("all", "all")]
        assert (g["n"], g["n_warn"], g["n_wrong"], g["n_refusal"],
                g["n_target"]) == (50, 7, 6, 1, 5)
        assert (g["n_caught"], g["recall"], g["precision"]) == (5, 1.0, 6 / 7)
        assert g["false_alarm_rate"] == 1 / 44
        comparisons = by_rule(g)
        # primary: check 2 alone warns 2 (a correct answer and the refusal) and catches none
        # of the 5 targets; the length rule's 2 warnings go to the 25 trials of the longer
        # length, 5 targets among them: 2/25 * 5
        conf = comparisons[("confidence", "non_refusal_wrong")]
        assert (conf["n_warn"], conf["caught"], conf["recall"]) == (2, 0, 0.0)
        assert conf["length_caught"] == pytest.approx(2 / 25 * 5)
        assert conf["recall_minus_length"] == pytest.approx(-2 / 25)
        # secondary: the full warning, 7 warnings: 7/25 * 5 for the length rule
        warning = comparisons[("warning", "non_refusal_wrong")]
        assert (warning["n_warn"], warning["caught"]) == (7, 5)
        assert warning["length_caught"] == pytest.approx(7 / 25 * 5)
        assert warning["length_recall"] == pytest.approx(7 / 25)
        assert comparisons[("warning", "all_wrong")]["caught"] == 6
        assert comparisons[("confidence", "all_wrong")]["caught"] == 1
        assert g["stages"]["n_absent"] == 5 and g["stages"]["n_absent_wrong"] == 5
        assert g["stages"]["n_low_confidence"] == 2 and g["stages"]["n_refusal_shown"] == 1
        assert g["stages"]["n_length_known"] == length_known       # rotation off: no check 3
        assert g["verdicts"] == {"helpful": True, "confidence_beats_length": False}
        assert set(by_group(summary[data])) == {("all", "all"), ("model", LLAMA),
                                                ("run", "run_rot" if data == "test" else "run1")}
    ref = by_group(summary["reference"])[("all", "all")]["stages"]
    assert (ref["n_over_reliable"], ref["n_over_reliable_target"]) == (25, 5)
    # run_post was asked for but not there, run_rep2 not asked for, run_rot has phase 13 only:
    # the verdicts are on part of the plan's test data
    assert summary["verdicts"] == {
        "data": "test", "group": "all", "complete": False,
        "missing": ["run_post/phase10", "run_post/phase11", "run_post/phase15",
                    "run_post/phase16", "run_rot/phase14", "run_rep2/phase12"],
        "missing_runs": ["run_post"], "helpful": True, "confidence_beats_length": False}
    assert summary["rules"]["planned_jobs"] == {k: list(v) for k, v in PLANNED_JOBS.items()}
    assert summary["reference"]["label"] == "기준을 정한 데이터"
    with open(tmp_path / "out" / "metrics.csv") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == list(verify.METRIC_COLS)
    # per group: the primary row, then the 3 secondary comparisons
    order = ["confidence_vs_length", "warning_vs_length", "confidence_vs_length_all_wrong",
             "warning_vs_length_all_wrong"]
    groups = [(d, by) for d in ("test", "reference") for by in ("all", "run", "model")]
    assert [(r["data"], r["group_by"], r["role"], r["comparison"]) for r in rows] == [
        (d, by, "primary" if c == order[0] else "secondary", c) for d, by in groups for c in order]
    primary, secondary = rows[0], rows[1]
    assert (primary["n_caught"], primary["helpful"], primary["confidence_beats_length"]) == (
        "5", "True", "False")
    assert (primary["rule"], primary["targets"], primary["rule_n_warn"],
            primary["rule_caught"]) == ("confidence", "non_refusal_wrong", "2", "0")
    assert (secondary["rule"], secondary["rule_n_warn"], secondary["rule_caught"]) == (
        "warning", "7", "5")
    assert secondary["n"] == secondary["helpful"] == ""      # only the comparison columns
    saved = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert saved["rules"]["conf_threshold"] == CONF_THRESHOLD


def test_analyze_verify_bad_run_is_an_error(world, tmp_path):
    bad = world / "run_post" / "phase10"
    bad.mkdir(parents=True)
    (bad / "job_meta.json").write_text(json.dumps(
        {"tasks": {"model_id": LLAMA, "files": {"S2.jsonl": "0" * 64}}}))
    summary = analyze_verify(world, tmp_path / "out", [("run_post", "tasks")], [],
                             base_dir=tmp_path, table=fake_table(), reps=50)
    run = summary["test"]["runs"][0]
    assert run["status"] == ERROR and "sha256" in run["detail"]
    assert verify.has_errors(summary) and summary["test"]["groups"] == []
    assert summary["verdicts"]["helpful"] is None
    assert (summary["verdicts"]["complete"], summary["verdicts"]["missing_runs"]) == (
        False, ["run_post"])
    # a run not read lacks every planned job folder of it
    assert summary["verdicts"]["missing"] == [f"{run}/{job}" for run, jobs in PLANNED_JOBS.items()
                                              for job in jobs]


def test_planned_jobs_are_the_plans_test_data():
    # docs/verifier_plan.md 시험 데이터: run_post (10, 11, 15, 16), run_rot (13, 14), run_rep2
    # (12), derived from config: every post-hoc phase of batches 1-2 once (batches 3 and 4,
    # 17-24, are not test data), run_rot the rotation-off phases of batches 1-2 (not batch 4's
    # 24, run_rot4), run_rep2 the replication phases (on tasks_rep2)
    assert PLANNED_JOBS == {"run_post": ("phase10", "phase11", "phase15", "phase16"),
                            "run_rot": ("phase13", "phase14"), "run_rep2": ("phase12",)}
    phases = sorted(int(j[len("phase"):]) for jobs in PLANNED_JOBS.values() for j in jobs)
    assert phases == sorted(POSTHOC_BATCH12_PHASES)
    assert not set(phases) & (set(POSTHOC_PHASES) - set(POSTHOC_BATCH12_PHASES))
    assert PLANNED_JOBS["run_rot"] == tuple(f"phase{n}" for n in ROTATION_OFF_PHASES
                                            if n in POSTHOC_BATCH12_PHASES)
    assert PLANNED_JOBS["run_rep2"] == tuple(f"phase{n}" for n in REPLICATION_PHASES)
    assert [r for r, _ in verify.DEFAULT_RUNS] == list(PLANNED_JOBS)
    assert dict(verify.DEFAULT_RUNS)["run_rep2"] == REPLICATION_TASKS_DIR
    plan = (ROOT / "docs" / "verifier_plan.md").read_text(encoding="utf-8")
    text = ", ".join(f"`{run}`(단계 {', '.join(j[len('phase'):] for j in jobs)})"
                     for run, jobs in PLANNED_JOBS.items())
    assert f"{text}의 유효 시도 전부" in plan
    # the post-hoc comparisons (docs/posthoc_plan.md) use the same run / job folders
    sides = {(s.run_id, s.job) for c in POSTHOC_COMPARISONS for s in (c.a, c.b)
             if s.run_id in PLANNED_JOBS}
    assert sides == {(run, job) for run, jobs in PLANNED_JOBS.items() for job in jobs}


def test_planned_jobs_stay_frozen():
    # the verifier's test data (docs/verifier_plan.md, tag verifier-frozen) never grows with
    # later post-hoc batches (batch 3: phases 17-20, run_post3, run_rep3, run_rep4): literal
    # values, not derived from config
    assert PLANNED_JOBS == {"run_post": ("phase10", "phase11", "phase15", "phase16"),
                            "run_rot": ("phase13", "phase14"), "run_rep2": ("phase12",)}
    assert verify.DEFAULT_RUNS == (("run_post", "tasks"), ("run_rot", "tasks"),
                                   ("run_rep2", "tasks_rep2"))
    assert verify.DEFAULT_REFERENCE == (("run1", "tasks"),)


def test_missing_parts():
    def run(run_id, status=OK, jobs=()):
        return {"run_id": run_id, "status": status, "jobs": [{"job": j} for j in jobs]}

    everything = [run("run_post", jobs=("phase10", "phase11", "phase15", "phase16")),
                  run("run_rot", jobs=("phase13", "phase14")), run("run_rep2", jobs=("phase12",))]
    assert verify.missing_parts({"runs": everything}) == []
    batch_1 = [run("run_post", jobs=("phase10", "phase11")), *everything[1:]]
    assert verify.missing_parts({"runs": batch_1}) == ["run_post/phase15", "run_post/phase16"]
    not_run = [run("run_post", NOT_RUN), *everything[1:]]
    assert verify.missing_parts({"runs": not_run}) == [f"run_post/{j}" for j in
                                                       PLANNED_JOBS["run_post"]]
    # a planned run not asked for lacks all of its job folders; another run asked for counts
    # only when it was not read
    assert verify.missing_parts({"runs": everything[:2]}) == ["run_rep2/phase12"]
    extra = everything + [run("run_x", jobs=("phase3",)), run("run_y", ERROR)]
    assert verify.missing_parts({"runs": extra}) == ["run_y"]


def _add_job(results: Path, tmp_path: Path, run: str, job: str, kv: str, tasks: str = "tasks",
             env: dict | None = None) -> None:
    files = json.loads((tmp_path / tasks / LLAMA / "manifest.json").read_text())
    write_job(results / run / job, kv, files, env)


def test_verdicts_complete_only_with_every_planned_job(world, tmp_path):
    # batch 1 of the post-hoc runs: run_post phases 10, 11 (batch 2, phases 15, 16, not yet),
    # run_rot phases 13, 14, run_rep2 phase 12 on tasks_rep2
    write_tasks_dir(tmp_path / "tasks_rep2")
    off = {"LLAMA_ATTN_ROT_DISABLE": "1"}
    _add_job(world, tmp_path, "run_rot", "phase14", "q8_0-q4_0", env=off)
    _add_job(world, tmp_path, "run_rep2", "phase12", "f16-f16", tasks="tasks_rep2")
    _add_job(world, tmp_path, "run_post", "phase10", "q8_0-q8_0")
    _add_job(world, tmp_path, "run_post", "phase11", "q4_0-f16")
    runs = list(verify.DEFAULT_RUNS)
    summary = analyze_verify(world, tmp_path / "out", runs, [], base_dir=tmp_path,
                             table=fake_table(), reps=50)
    assert all(r["status"] == OK for r in summary["test"]["runs"])
    v = summary["verdicts"]
    assert (v["complete"], v["missing"], v["missing_runs"]) == (
        False, ["run_post/phase15", "run_post/phase16"], [])
    lines = verify.report_lines(summary, tmp_path / "out")
    assert ("  판정은 계획한 시험 데이터의 일부만으로 낸 잠정 값입니다 (빠진 것: run_post/phase15, "
            "run_post/phase16)") in lines
    assert any(ln.startswith("    판정 (일부 run만 — 잠정): 도움이 된다 ") for ln in lines)
    assert not any(ln.startswith("    판정: ") for ln in lines)
    # batch 2 in: every planned job folder loaded, the verdicts are final
    _add_job(world, tmp_path, "run_post", "phase15", "f16-f16")
    _add_job(world, tmp_path, "run_post", "phase16", "f16-q4_0")
    summary = analyze_verify(world, tmp_path / "out", runs, [], base_dir=tmp_path,
                             table=fake_table(), reps=50)
    v = summary["verdicts"]
    assert (v["complete"], v["missing"], v["missing_runs"]) == (True, [], [])
    lines = verify.report_lines(summary, tmp_path / "out")
    assert any(ln.startswith("    판정: 도움이 된다 ") for ln in lines)
    assert not any("잠정" in ln for ln in lines)
    saved = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert saved["verdicts"]["complete"] is True and saved["verdicts"]["missing"] == []


def test_cli_analyze_verify(world, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)               # task folders relative to the working folder
    assert main(["analyze-verify", "--run", "run_rot=tasks", "--reference", "run1=tasks"]) == 0
    out = capsys.readouterr().out
    assert (tmp_path / "analysis" / "verify" / "summary.json").is_file()
    assert "시험 데이터 (사후 실행):" in out and "기준을 정한 데이터:" in out
    assert "  run_rot (tasks): 유효 시도 50개" in out
    assert re.search(r"전체: 시도 50, 경고 7개 14\.0% \[[\d.]+, [\d.]+\], 거절 아닌 오답 5개 중 "
                     r"5개 잡음 100\.0%", out)
    # run_rot's phase 13 only: provisional; "confidence beats length" with the primary
    # comparison's difference and its interval
    missing = ("run_post/phase10, run_post/phase11, run_post/phase15, run_post/phase16, "
               "run_rot/phase14, run_rep2/phase12")
    assert f"  판정은 계획한 시험 데이터의 일부만으로 낸 잠정 값입니다 (빠진 것: {missing})" in out
    assert re.search(r"\n    판정 \(일부 run만 — 잠정\): 도움이 된다 예, 확신도가 길이보다 낫다 아니오 "
                     r"\(-8\.0%p \[[-+][\d.]+, [-+][\d.]+\]\)\n", out)
    assert "\n    판정: " not in out
    # the reference data: a reference only (the rules were set on it)
    assert re.search(r"\n    참고 판정 \(기준을 정한 데이터 — 판정은 사후 데이터로\): 도움이 된다 예, "
                     r"확신도가 길이보다 낫다 아니오 \(-8\.0%p \[", out)
    assert re.search(r"확신도 규칙만 \(2단계\) 대 길이 규칙 \(같은 경고 2개, 긴 문서부터; 거절 "
                     r"아닌 오답\): 재현율 0\.0% \[[\d.]+, [\d.]+\] 대 8\.0% ", out)
    assert "보조 (길이 규칙과의 차이): 경고 전체 (1단계 또는 2단계) +72.0%p" in out
    # the defaults: run_post, run_rot, run_rep2 and run1; the missing ones are "not run", and
    # the verdicts on run_rot alone are provisional
    assert main(["analyze-verify", "--out", "elsewhere"]) == 0
    out = capsys.readouterr().out
    assert "run_rep2 (tasks_rep2): not run:" in out and "run1 (tasks): 유효 시도 50개" in out
    assert f"  판정은 계획한 시험 데이터의 일부만으로 낸 잠정 값입니다 (빠진 것: {missing})" in out
    assert "    판정 (일부 run만 — 잠정): 도움이 된다 예, 확신도가 길이보다 낫다 아니오 (" in out
    assert "\n    판정: " not in out
    saved = json.loads((tmp_path / "elsewhere" / "summary.json").read_text())
    assert saved["verdicts"]["missing_runs"] == ["run_post", "run_rep2"]
    assert saved["verdicts"]["missing"] == missing.split(", ")
    assert main(["analyze-verify", "--run", "run_post"]) == 2
    assert "RUN=TASKS" in capsys.readouterr().err
