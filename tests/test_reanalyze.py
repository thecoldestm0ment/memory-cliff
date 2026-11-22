"""scripts/reanalyze.py: the same-line check, the S7 anatomy, the weighted AUROC and the tables."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from memcliff.verify import auc

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "reanalyze.py"
_spec = importlib.util.spec_from_file_location("reanalyze", SCRIPT)
ra = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ra)

S7_DOC = ("Essay text. The access code for the north greenhouse is 1111111. More text. "
          "The access code for the west archive room is 2222222. Text. "
          "The access code for the west greenhouse is 3333333. Text. "
          "The access code for the main garage is 4444444. End.")
S6_DOC = ("Dec 10 sshd[1]: Failed password for root from 10.0.0.12 port 22 ssh2\n"
          "Dec 10 sshd[2]: Accepted publickey for svc-scanner from 10.0.0.1 port 51 ssh2\n"
          "Dec 10 sshd[3]: Received disconnect from 10.0.0.12")


def test_question_keys():
    assert ra.question_key("S7", "doc\n\nWhat is the access code for the west greenhouse? Answer") \
        == "west greenhouse"
    assert ra.question_key("S6", "doc\n\nFrom which IP address did svc-scanner log in with a "
                                 "public key? Answer") == "svc-scanner"
    assert ra.question_key("S1", "anything") is None


def test_same_line_check_s7():
    assert ra.same_line_ok("S7", S7_DOC, "west greenhouse", "3333333") is True
    assert ra.same_line_ok("S7", S7_DOC, "west greenhouse", "1111111") is False
    assert ra.same_line_ok("S7", S7_DOC, "west greenhouse", "9999999") is False
    assert ra.same_line_ok("S7", S7_DOC, "west greenhouse", None) is None


def test_same_line_check_s6_matches_whole_addresses_only():
    assert ra.same_line_ok("S6", S6_DOC, "svc-scanner", "10.0.0.1") is True
    assert ra.same_line_ok("S6", S6_DOC, "svc-scanner", "10.0.0.12") is False
    assert ra.same_line_ok("S6", S6_DOC, "root", "10.0.0.12") is False   # not a publickey line


def test_anatomy_of_a_distractor_answer():
    # character distances from the target sentence: west archive room 60 before, main garage
    # 57 after, north greenhouse farther before
    a = ra.anatomy(S7_DOC, "west greenhouse", "2222222")
    assert a["rank"] == 2 and a["nearest"] is False
    assert a["before"] is True and a["expected_before"] == pytest.approx(2 / 3)
    assert a["shares_word"] is True                      # "west"
    assert a["expected_shares_word"] == pytest.approx(2 / 3)   # north greenhouse, west archive room
    after = ra.anatomy(S7_DOC, "west greenhouse", "4444444")
    assert after["before"] is False and after["shares_word"] is False
    assert after["rank"] == 1 and after["nearest"] is True
    assert ra.anatomy(S7_DOC, "west greenhouse", "1111111")["rank"] == 3
    assert ra.anatomy(S7_DOC, "west greenhouse", "9999999") is None


def test_weighted_auc_with_unit_weights_is_the_verifier_auc():
    rng = np.random.default_rng(1)
    err, ok = rng.random(30), rng.random(200)
    err[:3] = ok[:3]                                     # some ties
    e_slot, o_slot = rng.integers(0, 25, 30), rng.integers(0, 25, 200)
    got = ra.weighted_auc(err, e_slot, ok, o_slot, np.ones((1, 25)))[0]
    assert got == pytest.approx(auc(err, ok))


def test_slot_draws_resample_25_slots():
    d = ra.slot_draws(reps=50)
    assert d.shape == (50, 25) and (d.sum(1) == 25).all()
    assert (ra.slot_draws(reps=50) == d).all()           # fixed seed


def _row(**kw):
    base = dict(run_id="run_post", job="phase16", combo="C3", model_id="gemma3-12b-q4km",
                kv=ra.F16, scenario="S7", length=16384, depth_idx=0, rep=0, correct=False,
                refusal=False, extracted="2222222", absent=False, confidence=0.95, warn=False,
                matched_distractor=True, same_line=False, anatomy=None)
    base.update(kw)
    return base


def test_a1_counts_catches_and_false_alarms():
    rows = [_row(), _row(rep=1, warn=True), _row(rep=2, correct=True, same_line=True,
                                                  matched_distractor=False),
            _row(rep=3, refusal=True, extracted=None, same_line=None, matched_distractor=False)]
    (r,) = ra.a1_same_line(rows)
    assert (r["n_wrong"], r["n_refusal"], r["n_correct"]) == (2, 1, 1)
    assert (r["verifier_caught"], r["same_line_caught"], r["either_caught"]) == (1, 2, 2)
    assert (r["verifier_false_alarm"], r["same_line_false_alarm"]) == (0, 0)


def test_error_types():
    assert ra.error_type(_row()) == "S7 다른 줄의 값"
    assert ra.error_type(_row(absent=True)) == "문서에 없는 값"
    assert ra.error_type(_row(refusal=True)) == "거절"
    assert ra.error_type(_row(scenario="S1", absent=None)) == "S1 문장 오답"
    assert ra.error_type(_row(scenario="S6", matched_distractor=False)) == "S6 문서 속 다른 IP"
    assert ra.error_type(_row(correct=True)) is None
