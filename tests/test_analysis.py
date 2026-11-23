"""Tests for memcliff.analysis: synthetic result folders built in tmp_path, no server."""
from __future__ import annotations

import csv
import itertools
import json
import math
import random
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from memcliff.analysis import (
    CONFIRMATORY, EQUIVALENCE_MARGIN, H6_SUPPORT_BELOW, AnalysisError, Comparison,
    InteractionComparison, agresti_min_ci, analyze_run, confirmatory_tests, eight_bit_equivalence,
    equivalence_verdict, exploratory_comparisons, exploratory_tests, failure_shapes, find_cliff,
    fit_doc_length, fit_length, fit_length_detail, fit_line, h3_sensitivity, h6_ratio, holm,
    load_all, load_memory_points, load_results, mcnemar_exact, onset_length, oom_cells,
    paired_compare, reliable_detail, reliable_length, reliable_length_interval, reproducibility,
    run_comparison, run_interaction, sign_flip_p, slot_bootstrap_ci, split_invariance,
    success_by_depth, success_table, wilson,
)
from memcliff.cli import main
from memcliff.config import (
    COMBOS, DEPTHS, GPU_SIZES_GIB, LENGTHS, REPS, SEED, Scenario, trial_key,
)
from memcliff.memory import MemPoint
from memcliff.tasks import Task, task_key, write_tasks

MODEL = COMBOS["C1"].model.id
HASH = "0123456789abcdef0123456789abcdef"
PARTIAL_HASH = HASH[:-1] + "0"            # one character wrong: char_match 31/32
ANSWERS = {"S1": "smoked paprika", "S2": "4817305", "S3": HASH,
           "S3c": "bright lanterns guide the quiet harbor", "S6": "198.51.100.23"}
WRONG = {"S1": "I don't know.", "S2": "1234567", "S3": "fedcba9876543210fedcba9876543210",
         "S3c": "no idea", "S6": "203.0.113.9"}
F16, Q8, Q4 = "f16-f16", "q8_0-q8_0", "q4_0-q4_0"
KONLY, VONLY, K8V4 = "q4_0-f16", "f16-q4_0", "q8_0-q4_0"
BASIC = ("S1", "S2", "S3")
ALL_CELLS = [(n, d, r) for n in LENGTHS for d in range(len(DEPTHS)) for r in range(REPS)]


# ---------------------------------------------------------------- brief tests
def test_wilson_25_of_25():
    lo, hi = wilson(25, 25); assert lo == pytest.approx(0.8668, abs=1e-4) and hi == 1.0


def test_reliable_length_requires_all_shorter():
    r = {2048: 1.0, 4096: 0.84, 8192: 0.96, 16384: 0.4}
    assert reliable_length(r) == 2048 and reliable_length(r, threshold=0.8) == 8192


def test_find_cliff():
    assert find_cliff({2048: 1.0, 4096: 0.92, 8192: 0.36, 16384: 0.0}) == (4096, 8192)
    assert find_cliff({2048: 1.0, 4096: 0.8, 8192: 0.6, 16384: 0.4}) is None


def test_mcnemar_exact():
    assert mcnemar_exact(8, 0) == pytest.approx(0.0078125)


def test_fit_length_linear():
    # used at the long request's peak (peak - idle): 10 GiB at 32K, 14 GiB at 64K -> 4 GiB per 32K
    pts = [MemPoint("C1", "f16-f16", 32768, 500, 9 * 1024, 0, 0, "ok",
                    peak_mib=10 * 1024 + 500, long_status="ok"),
           MemPoint("C1", "f16-f16", 65536, 500, 12 * 1024, 0, 0, "ok",
                    peak_mib=14 * 1024 + 500, long_status="ok")]
    assert fit_length(pts, gpu_gib=12, reserve_gib=1.0) == 40960   # up to 11 GiB -> 32768 + 32768/4


def test_oom_cells_marked(tmp_path):
    line = {"combo": "C2", "kv": "f16-f16", "status": "ok", "ctx_used": 100352, "oom_lengths": [129024]}
    (tmp_path / "status.jsonl").write_text(json.dumps(line) + "\n")
    assert ("C2", "f16-f16", 129024) in oom_cells([tmp_path / "status.jsonl"])


# ---------------------------------------------------------------- statistics
def test_wilson_zero_and_half():
    lo, hi = wilson(0, 25)
    assert lo == 0.0 and hi == pytest.approx(1 - 0.8668, abs=1e-4)
    lo, hi = wilson(10, 20)
    assert (lo, hi) == (pytest.approx(0.2993, abs=1e-4), pytest.approx(0.7007, abs=1e-4))
    with pytest.raises(ValueError):
        wilson(0, 0)


def test_mcnemar_no_discordant_pairs_and_power_note():
    assert mcnemar_exact(0, 0) == 1.0
    # preregistration 3-4: 6:0 -> p = 0.031, 5:0 -> p = 0.0625
    assert mcnemar_exact(6, 0) == pytest.approx(0.03125)
    assert mcnemar_exact(0, 5) == pytest.approx(0.0625)


def test_holm_over_three():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, 0.01, 0.6]) == pytest.approx([1.0, 0.03, 1.0])


def test_agresti_min_interval():
    # four cells + 0.5: n* = 102, p12 = 10.5/102, p21 = 2.5/102, Wald interval
    lo, hi = agresti_min_ci(10, 2, 100)
    assert lo == pytest.approx(0.010841, abs=1e-6) and hi == pytest.approx(0.146022, abs=1e-6)


def test_reliable_length_none_when_shortest_fails():
    assert reliable_length({2048: 0.88, 4096: 1.0}) is None


def test_reliable_length_stops_at_oom_cell():
    rates = {2048: 1.0, 4096: 0.96, 8192: None, 16384: 1.0}
    assert reliable_length(rates) == 4096
    d = reliable_detail(rates, oom_lengths={8192})
    assert d == {"length": 4096, "censored": True, "stop_length": 8192, "stop_reason": "oom"}
    d = reliable_detail({2048: 1.0, 4096: 0.6}, threshold=0.9)
    assert d == {"length": 2048, "censored": False, "stop_length": 4096,
                 "stop_reason": "below_threshold"}
    assert reliable_detail({2048: 1.0, 4096: 1.0})["stop_reason"] is None


def test_find_cliff_threshold_and_oom_pairs():
    # 25 trials: 22 -> 9 successes is a 13-success (52 %p) drop, 22 -> 10 only 48 %p
    assert find_cliff({2048: 0.88, 4096: 0.36}) == (2048, 4096)
    assert find_cliff({2048: 0.88, 4096: 0.40}) is None
    # a pair with an out-of-memory side is not judged
    assert find_cliff({2048: 1.0, 4096: None, 8192: 0.0}) is None


# ---------------------------------------------------------------- in-memory frames
def frame(conds, wrong=lambda *k: False, skip=lambda *k: False, reduced=lambda *k: False,
          ctx=None):
    """Valid-trial frame for (combo, kv, scenario) conditions over the full grid;
    `wrong`/`skip`/`reduced`/`ctx` take (combo, kv, scenario, length, depth_idx, rep).
    Without `ctx` the frame has no ctx column (no same-ctx check)."""
    rows = []
    for combo, kv, sc in conds:
        for n, d, r in ALL_CELLS:
            key = (combo, kv, sc, n, d, r)
            if skip(*key):
                continue
            rows.append({"combo": combo, "kv": kv, "scenario": sc, "length": n, "depth_idx": d,
                         "rep": r, "correct": not wrong(*key), "reduced_ctx": reduced(*key),
                         **({"ctx": ctx(*key)} if ctx else {})})
    return pd.DataFrame(rows)


def test_paired_compare_pairs_same_cell():
    def wrong(combo, kv, sc, n, d, r):
        if n != 2048:
            return False
        return (kv == Q4 and (d, r) in {(0, 0), (1, 1), (2, 2)}) or (kv == F16 and (d, r) == (3, 3))
    df = frame([("C1", Q4, "S1"), ("C1", F16, "S1")], wrong)
    res = paired_compare(df, {"combo": "C1", "kv": Q4, "scenario": "S1"},
                         {"combo": "C1", "kv": F16, "scenario": "S1"}, lengths=(2048,))
    assert (res.b, res.c, res.n) == (1, 3, 25)
    assert res.diff == pytest.approx(-2 / 25)
    assert res.rate_a == pytest.approx(22 / 25) and res.rate_b == pytest.approx(24 / 25)
    assert res.p == pytest.approx(mcnemar_exact(1, 3))
    assert res.diff_ci == pytest.approx(agresti_min_ci(1, 3, 25))


def confirmatory_world():
    """C1 frame with hand-countable discordant pairs (see each test)."""
    def wrong(combo, kv, sc, n, d, r):
        if kv == F16:
            return (sc, n, d, r) == ("S2", 2048, 0, 0)
        if kv == Q4:
            if sc == "S1":
                return n >= 98304
            if sc == "S3":
                return n >= 65536
            if sc == "S3c":
                return (n == 129024 and d == 0) or (n, d, r) == (2048, 4, 0)
            return False
        if kv == KONLY:
            return d == 2 and n >= 32768
        if kv == VONLY:
            return (n, d, r) in {(129024, 2, 0), (2048, 0, 0)}
        return False

    def skip(combo, kv, sc, n, d, r):
        return (kv == F16 and n == 129024) or (kv, sc, n, d, r) == (Q4, "S3", 2048, 1, 1)

    conds = ([("C1", F16, sc) for sc in BASIC + ("S3c",)]
             + [("C1", Q4, sc) for sc in BASIC + ("S3c",)]
             + [("C1", KONLY, "S3"), ("C1", VONLY, "S3")])
    return frame(conds, wrong, skip), {("C1", F16, 129024)}


SLOT_P_ALL_SAME_SIGN = 2 / 2 ** 25      # every one of the 25 slot sums has the same sign


def test_confirmatory_h2_slot_test_pooled_over_s1_s3():
    df, oom = confirmatory_world()
    t = confirmatory_tests(df, oom).set_index("hypothesis")
    h2 = t.loc["H2"]
    # 600 expected; f16 at 129024 is out of memory (3 x 25 pairs), q4 S3 2048/1/1 invalid
    assert (h2.n_expected, h2.n_pairs, h2.n_dropped) == (600, 524, 76)
    assert (h2.dropped_oom, h2.dropped_invalid_or_missing, h2.dropped_ctx_mismatch) == (75, 1, 0)
    # b: q4 only right = S2 2048/0/0; c: f16 only right = q4 S1 at 98304 (25) + S3 at 65536, 98304 (50)
    assert (h2.b, h2.c) == (1, 75)
    assert h2["diff"] == pytest.approx(-74 / 524)
    assert h2.p_pairs_mcnemar == pytest.approx(mcnemar_exact(1, 75))     # reference only
    # slot sums (q4 - f16): -3 in every slot, slot (0, 0) -3 + 1 = -2: all negative
    assert h2.n_slots == 25 and h2.p == pytest.approx(SLOT_P_ALL_SAME_SIGN)
    slot_n = [21] * 25
    slot_n[1 * REPS + 1] = 20                       # slot (1, 1) lost its invalid pair
    assert (h2.diff_ci_low, h2.diff_ci_high) == slot_bootstrap_ci([-2] + [-3] * 24, slot_n)
    assert h2.diff_ci_low < h2["diff"] < h2.diff_ci_high < 0
    assert h2.direction_ok and h2.supported


def test_confirmatory_h3_interaction_counts():
    df, oom = confirmatory_world()
    h3 = confirmatory_tests(df, oom).set_index("hypothesis").loc["H3"]
    # quads (S3, S3c) x (f16, q4) per (length, depth, rep): f16 out of memory at 129024 (25),
    # q4 S3 2048/1/1 invalid (1)
    assert (h3.n_expected, h3.n_quads, h3.n_dropped) == (200, 174, 26)
    assert (h3.dropped_oom, h3.dropped_invalid_or_missing, h3.dropped_ctx_mismatch) == (25, 1, 0)
    # x = (S3 drop) - (S3c drop): +1 at 65536 and 98304 (50 quads), -1 at 2048/4/0 (S3c only)
    assert h3.drop_x == pytest.approx(50 / 174) and h3.drop_y == pytest.approx(1 / 174)
    assert h3["diff"] == pytest.approx(49 / 174)
    # slot sums: +2 everywhere, slot (4, 0) +2 - 1 = +1: all positive
    assert h3.n_slots == 25 and h3.p == pytest.approx(SLOT_P_ALL_SAME_SIGN)
    assert h3.direction_ok and h3.supported


def test_confirmatory_h4_k_only_vs_v_only_on_s3():
    df, oom = confirmatory_world()
    h4 = confirmatory_tests(df, oom).set_index("hypothesis").loc["H4"]
    assert (h4.n_expected, h4.n_pairs, h4.n_dropped) == (200, 200, 0)
    # b: K right, V wrong = 2048/0/0; c: V right, K wrong = 20 K failures minus 129024/2/0
    assert (h4.b, h4.c) == (1, 19)
    assert h4.p_pairs_mcnemar == pytest.approx(42 / 2 ** 20)
    assert h4["diff"] == pytest.approx(-18 / 200)
    # every K-only failure sits in the five slots of depth 2: slot sums +1 (0, 0), -3 (2, 0),
    # -4 (2, 1..4); |S| >= 18 for 4 of the 2^6 sign vectors of the nonzero slots
    assert h4.n_slots == 25 and h4.p == pytest.approx(4 / 64)
    assert h4.direction_ok and not h4.supported


def test_confirmatory_rows_and_holm():
    df, oom = confirmatory_world()
    t = confirmatory_tests(df, oom)
    assert list(t.hypothesis) == ["H2", "H3", "H4"]
    assert isinstance(CONFIRMATORY[1], InteractionComparison)
    assert list(t.n_expected) == [600, 200, 200] and t.evaluable.all()
    assert list(t.paired_by) == [["scenario", "length", "depth_idx", "rep"],
                                 ["length", "depth_idx", "rep"], ["length", "depth_idx", "rep"]]
    assert list(t.p_holm) == pytest.approx(holm(list(t.p)))
    assert list(t.p_holm) == pytest.approx([3 * SLOT_P_ALL_SAME_SIGN] * 2 + [4 / 64])
    assert list(t.verdict) == ["supported", "supported", "not supported"]


def test_confirmatory_wrong_direction_is_not_supported():
    # V only fails at the three longest lengths in every slot, K only never: significant,
    # but K only is better (against H4)
    def wrong(combo, kv, sc, n, d, r):
        return kv == VONLY and n >= 65536
    df = frame([("C1", KONLY, "S3"), ("C1", VONLY, "S3")], wrong)
    h4 = confirmatory_tests(df).set_index("hypothesis").loc["H4"]
    assert (h4.b, h4.c) == (75, 0)
    assert h4.p_holm < 0.05
    assert not h4.direction_ok and not h4.supported and h4.verdict == "not supported"
    # no data for H2/H3: no pairs, not evaluable (not "not supported")
    t = confirmatory_tests(df).set_index("hypothesis")
    h2, h3 = t.loc["H2"], t.loc["H3"]
    assert h2.n_pairs == 0 and h2.p == 1.0 and not h2.supported
    assert not h2.evaluable and h2.verdict == "not evaluable"
    assert h3.n_quads == 0 and h3.p == 1.0 and h3.verdict == "not evaluable"


def test_confirmatory_not_evaluable_below_half_of_the_pairs():
    # H2: 300 of 600 pairs at the first four lengths, minus one -> 299 < 300: not evaluable.
    # H4: 100 of 200 pairs (exactly half) -> evaluable. H3: no S3c -> 0 quads, not evaluable.
    late = set(LENGTHS[4:])

    def skip(combo, kv, sc, n, d, r):
        if kv == F16:
            return n in late or (sc, n, d, r) == ("S1", 2048, 0, 0)
        return kv == VONLY and n in late

    def wrong(combo, kv, sc, n, d, r):
        return kv == KONLY and d in (0, 1) and n not in late          # 40 K-only failures

    conds = ([("C1", F16, sc) for sc in BASIC] + [("C1", Q4, sc) for sc in BASIC]
             + [("C1", KONLY, "S3"), ("C1", VONLY, "S3")])
    t = confirmatory_tests(frame(conds, wrong, skip)).set_index("hypothesis")
    assert (t.loc["H2"].n_pairs, t.loc["H3"].n_quads, t.loc["H4"].n_pairs) == (299, 0, 100)
    assert list(t.evaluable) == [False, False, True]
    assert list(t.verdict) == ["not evaluable", "not evaluable", "supported"]
    assert t.loc["H2"].p_holm is None or math.isnan(t.loc["H2"].p_holm)
    assert not t.loc["H2"].supported and not t.loc["H3"].supported
    h4 = t.loc["H4"]
    assert (h4.b, h4.c) == (0, 40)
    assert h4.p == pytest.approx(2 / 2 ** 10)       # ten slots (depth 0, 1) at -4 each
    assert h4.p_holm == pytest.approx(h4.p)        # Holm over the one evaluable test


def test_h3_not_evaluable_below_half_of_the_quads():
    # q4 S3c only at the first four lengths, minus one quad: 99 of 200 quads
    def skip(combo, kv, sc, n, d, r):
        return kv == Q4 and sc == "S3c" and (n in LENGTHS[4:] or (n, d, r) == (2048, 0, 0))
    df = frame([("C1", kv, sc) for kv in (F16, Q4) for sc in ("S3", "S3c")],
               wrong=lambda combo, kv, sc, n, d, r: kv == Q4 and sc == "S3", skip=skip)
    h3 = confirmatory_tests(df).set_index("hypothesis").loc["H3"]
    assert (h3.n_quads, h3.dropped_invalid_or_missing) == (99, 101)
    assert not h3.evaluable and h3.verdict == "not evaluable"


# ---------------------------------------------------------------- slot-level tests (12-B)
def test_sign_flip_exact_small():
    assert sign_flip_p([1, 1, 1]) == pytest.approx(0.25)
    assert sign_flip_p([2, 1]) == pytest.approx(0.5)
    assert sign_flip_p([]) == 1.0 and sign_flip_p([0, 0]) == 1.0
    # signs and zero slots do not matter: |-3 - 1| = 4 is the extreme, 2 of 4 sign vectors
    assert sign_flip_p([-3, -1, 0]) == sign_flip_p([3, 1]) == pytest.approx(0.5)


def test_sign_flip_matches_enumeration():
    for seed in (1, 2, 3):
        rng = random.Random(seed)
        d = [rng.randint(-24, 24) for _ in range(12)]
        observed = abs(sum(d))
        hits = sum(abs(sum(s * x for s, x in zip(signs, d))) >= observed
                   for signs in itertools.product((1, -1), repeat=12))
        assert sign_flip_p(d) == hits / 2 ** 12


@pytest.mark.parametrize("b, c", [(6, 0), (5, 0), (7, 2), (3, 3), (0, 1), (12, 4)])
def test_one_length_sign_flip_equals_mcnemar(b, c):
    # preregistration 3-4: at one length each slot holds one pair, so the slot-level test
    # and the exact McNemar over the 25 pairs give the same p
    d = [1] * b + [-1] * c + [0] * (25 - b - c)
    assert sign_flip_p(d) == pytest.approx(mcnemar_exact(b, c))


def test_sign_flip_25_slots_without_enumeration():
    # 25 slots of H2 size (|d| <= 24): exact, all-same-sign extreme = 2 / 2^25
    assert sign_flip_p([24] * 25) == 2 / 2 ** 25
    assert sign_flip_p([-1] * 25) == 2 / 2 ** 25


def test_slot_bootstrap_deterministic_and_covers_estimate():
    d = [3, 0, -1, 2, 5, 1, 0, 2, 4, -2, 1, 1]
    n = [8, 8, 7, 8, 8, 6, 8, 8, 8, 8, 5, 8]
    ci = slot_bootstrap_ci(d, n)
    assert ci == slot_bootstrap_ci(d, n)                            # fixed seed: repeatable
    assert ci[0] < sum(d) / sum(n) < ci[1]
    # the registered resampling: 10,000 draws of 12 slot indices from default_rng(SEED)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(d), size=(10_000, len(d)))
    stats = np.asarray(d)[idx].sum(axis=1) / np.asarray(n)[idx].sum(axis=1)
    assert ci == tuple(np.percentile(stats, [2.5, 97.5]))
    assert slot_bootstrap_ci(d, n, seed=SEED + 1) != ci
    assert slot_bootstrap_ci([2, 2, 2], [4, 4, 4]) == (0.5, 0.5)
    lo, hi = slot_bootstrap_ci([], [])
    assert math.isnan(lo) and math.isnan(hi)
    with pytest.raises(ValueError):
        slot_bootstrap_ci([0, 1], [0, 2])           # a slot without pairs is never passed
    with pytest.raises(ValueError):
        slot_bootstrap_ci([1, 1], [2])


def test_pairs_with_different_ctx_dropped_and_counted():
    # K only at 65536 and 98304, depth 0, ran at a smaller server ctx (10 pairs); one V-only
    # trial has no ctx (counts as different)
    def ctx(combo, kv, sc, n, d, r):
        if kv == KONLY and n in (65536, 98304) and d == 0:
            return 100352
        return None if (kv, n, d, r) == (VONLY, 2048, 4, 4) else 131072
    df = frame([("C1", KONLY, "S3"), ("C1", VONLY, "S3")], ctx=ctx,
               wrong=lambda combo, kv, sc, n, d, r: kv == KONLY and n == 65536)
    h4 = run_comparison(df, CONFIRMATORY[2], set())
    assert (h4["dropped_ctx_mismatch"], h4["ctx_mismatch_lengths"]) == (11, [2048, 65536, 98304])
    assert (h4["n_pairs"], h4["n_dropped"], h4["dropped_oom"],
            h4["dropped_invalid_or_missing"]) == (189, 11, 0, 0)
    assert (h4["b"], h4["c"]) == (0, 20)            # the five depth-0 failures went with ctx
    # without the ctx column nothing is dropped
    plain = run_comparison(df.drop(columns="ctx"), CONFIRMATORY[2], set())
    assert (plain["n_pairs"], plain["dropped_ctx_mismatch"], plain["c"]) == (200, 0, 25)
    # the same rule in the onset path: the q4 failures at 32768 that make the onset (6:0)
    # ran at another ctx than their f16 pairs, so 32768 is no onset
    def wrong(combo, kv, sc, n, d, r):
        return kv == Q4 and n == 32768 and (d == 0 or (d, r) == (1, 0))
    cond, base = {"combo": "C1", "kv": Q4, "scenario": "S1"}, {"combo": "C1", "kv": F16, "scenario": "S1"}
    ok = frame([("C1", F16, "S1"), ("C1", Q4, "S1")], wrong, ctx=lambda *k: 131072)
    assert onset_length(ok, cond, base) == 32768
    moved = frame([("C1", F16, "S1"), ("C1", Q4, "S1")], wrong,
                  ctx=lambda combo, kv, sc, n, d, r: 100352 if (kv, n, d) == (Q4, 32768, 0) else 131072)
    assert onset_length(moved, cond, base) is None


def test_h3_interaction_ctx_must_match_across_the_quad():
    # f16 S3c at 98304 ran at another ctx: those 25 quads are dropped, not the S3 pairs
    df = frame([("C1", kv, sc) for kv in (F16, Q4) for sc in ("S3", "S3c")],
               wrong=lambda combo, kv, sc, n, d, r: kv == Q4 and sc == "S3",
               ctx=lambda combo, kv, sc, n, d, r: 100352 if (kv, sc, n) == (F16, "S3c", 98304) else 131072)
    h3 = run_interaction(df, CONFIRMATORY[1])
    assert (h3["n_quads"], h3["dropped_ctx_mismatch"], h3["ctx_mismatch_lengths"]) == (175, 25, [98304])
    assert h3["n_dropped"] == 25 and h3["dropped_invalid_or_missing"] == 0


def test_h2_slot_p_larger_than_pair_mcnemar():
    # all 24 pairs (3 scenarios x 8 lengths) of 3 slots fail under q4: 72 discordant pairs
    # make McNemar tiny, but only 3 of 25 independent units moved
    bad = {(0, 0), (2, 3), (4, 1)}
    df = frame([("C1", kv, sc) for kv in (F16, Q4) for sc in BASIC],
               wrong=lambda combo, kv, sc, n, d, r: kv == Q4 and (d, r) in bad)
    h2 = run_comparison(df, CONFIRMATORY[0])
    assert (h2["b"], h2["c"], h2["n_pairs"], h2["n_slots"]) == (0, 72, 600, 25)
    assert h2["p_pairs_mcnemar"] == pytest.approx(mcnemar_exact(0, 72))
    assert h2["p_pairs_mcnemar"] < 1e-20
    assert h2["p"] == pytest.approx(2 / 8)          # three slot sums of -24: 2 of 8 sign vectors
    assert h2["p"] > h2["p_pairs_mcnemar"]
    assert h2["diff"] == pytest.approx(-72 / 600)
    assert h2["rate_a"] == pytest.approx(528 / 600) and h2["rate_b"] == 1.0


def test_h3_interaction_supported_when_hash_drops_more():
    # S3 1 -> 0, S3c 1 -> 1 in every quad: x = 1 everywhere
    df = frame([("C1", kv, sc) for kv in (F16, Q4) for sc in ("S3", "S3c")],
               wrong=lambda combo, kv, sc, n, d, r: kv == Q4 and sc == "S3")
    h3 = run_interaction(df, CONFIRMATORY[1])
    assert h3["n_quads"] == h3["n_expected"] == 200 and h3["n_slots"] == 25
    assert (h3["drop_x"], h3["drop_y"], h3["diff"]) == (1.0, 0.0, 1.0)
    assert h3["p"] == pytest.approx(2 / 2 ** 25)
    assert h3["direction_ok"] and (h3["diff_ci_low"], h3["diff_ci_high"]) == (1.0, 1.0)
    t = confirmatory_tests(df).set_index("hypothesis")
    assert t.loc["H3"].evaluable and t.loc["H3"].verdict == "supported"
    assert not t.loc["H2"].evaluable                 # S3 only: 200 of 600 pairs


def test_h3_interaction_null_when_both_drop_equally():
    # q4 loses S3 and S3c alike from 65536: x = 0 in every quad
    df = frame([("C1", kv, sc) for kv in (F16, Q4) for sc in ("S3", "S3c")],
               wrong=lambda combo, kv, sc, n, d, r: kv == Q4 and n >= 65536)
    h3 = run_interaction(df, CONFIRMATORY[1])
    assert h3["drop_x"] == h3["drop_y"] == pytest.approx(75 / 200)
    assert h3["diff"] == 0.0 and h3["p"] == 1.0 and not h3["direction_ok"]
    assert confirmatory_tests(df).set_index("hypothesis").loc["H3"].verdict == "not supported"


def test_old_h3_level_is_exploratory():
    df = frame([("C1", kv, sc) for kv in (F16, Q8, Q4) for sc in ("S1", "S2", "S3", "S3c")],
               wrong=lambda combo, kv, sc, n, d, r: kv == Q4 and sc == "S3" and n >= 65536)
    assert not any(isinstance(c, Comparison) and c.a.get("scenario") == "S3c" for c in CONFIRMATORY)
    cmps = {c.name: c for c in exploratory_comparisons(df)}
    level = cmps["H3 level [q4_0-q4_0]: S3c vs S3"]
    assert (level.a, level.b, level.direction) == (
        {"combo": "C1", "kv": Q4, "scenario": "S3c"}, {"combo": "C1", "kv": Q4, "scenario": "S3"}, +1)
    assert {"H3 level [f16-f16]: S3c vs S3", "H3 level [q8_0-q8_0]: S3c vs S3"} <= set(cmps)
    row = exploratory_tests(df).set_index("name").loc["H3 level [q4_0-q4_0]: S3c vs S3"]
    assert (row.b, row.c, row.n_slots) == (75, 0, 25)
    assert row.p == pytest.approx(2 / 2 ** 25) and row.p_pairs_mcnemar == pytest.approx(mcnemar_exact(75, 0))
    assert row.p_below_alpha_uncorrected


def test_analyze_and_cli_report_not_evaluable(world, monkeypatch, capsys, tmp_path):
    results, tasks_dir, files = world
    # only phase 3 (K only / V only): H2 and H3 have no pairs
    write_job(results / "run1", "phase3",
              grid(KONLY, BASIC, wrong=lambda sc, n, d, r: sc == "S3" and d < 2) + grid(VONLY, BASIC),
              [status(KONLY, phase=3), status(VONLY, phase=3)], basic_files(files))
    s = analyze_run(results, "run1", tasks_dir, tmp_path / "out")
    conf = s["confirmatory"]
    assert (conf["n_tests"], conf["n_evaluable"]) == (3, 1)
    assert [t["verdict"] for t in conf["tests"]] == ["not evaluable", "not evaluable", "supported"]
    assert [t["evaluable"] for t in conf["tests"]] == [False, False, True]
    assert conf["tests"][0]["p_holm"] is None
    assert numbers_without_source(s) == []
    assert main(["analyze", "--run-id", "run1", "--results-dir", str(results),
                 "--tasks-dir", str(tasks_dir), "--out", str(tmp_path / "a")]) == 0
    out = capsys.readouterr().out
    assert out.count("평가 불가 / not evaluable") == 2 and "1 evaluable" in out


def test_analyze_and_cli_show_slot_tests_and_ctx_mismatch(world, capsys, tmp_path):
    results, tasks_dir, files = world
    # f16 answered 98304 at a smaller server ctx: those pairs and quads leave every test
    f16 = grid(F16, BASIC + ("S3c",), ctx=lambda n: 100352 if n == 98304 else 131072)
    q4 = grid(Q4, BASIC + ("S3c",), wrong=lambda sc, n, d, r: sc != "S3c" and n >= 65536)
    write_job(results / "run1", "phase1", f16 + q4, [status(F16), status(Q4)], files)
    s = analyze_run(results, "run1", tasks_dir, tmp_path / "out")
    tests = {t["hypothesis"]: t for t in s["confirmatory"]["tests"]}
    h2, h3 = tests["H2"], tests["H3"]
    assert (h2["n_pairs"], h2["dropped_ctx_mismatch"], h2["ctx_mismatch_lengths"]) == (525, 75, [98304])
    assert (h2["b"], h2["c"], h2["n_slots"]) == (0, 150, 25)
    assert h2["p"] == pytest.approx(2 / 2 ** 25) and h2["p_pairs_mcnemar"] < h2["p"]
    assert (h3["n_quads"], h3["dropped_ctx_mismatch"], h3["ctx_mismatch_lengths"]) == (175, 25, [98304])
    assert h3["diff"] == pytest.approx(50 / 175) and "b" not in h3
    assert [t["verdict"] for t in tests.values()] == ["supported", "supported", "not evaluable"]
    methods = s["paired_methods"]
    assert methods["p_pairs_mcnemar"] == "reference only (pairs treated as independent)"
    assert "sign-flip" in methods["p"] and "slot bootstrap" in methods["diff_ci"]
    assert (s["parameters"]["bootstrap_reps"], s["parameters"]["bootstrap_seed"]) == (10_000, SEED)
    onset = {(o["kv"], o["scenario"]): o for o in s["onset_lengths"]}[(Q4, "S1")]
    assert onset["onset_length"] == 65536 and onset["dropped_ctx_mismatch"] == 25
    expl = {r["name"]: r for r in s["exploratory_tests"]}
    assert expl["H3 level [q4_0-q4_0]: S3c vs S3"]["exploratory"] is True
    assert expl["H3 level [q4_0-q4_0]: S3c vs S3"]["dropped_ctx_mismatch"] == 0
    assert numbers_without_source(s) == []
    assert main(["analyze", "--run-id", "run1", "--results-dir", str(results),
                 "--tasks-dir", str(tasks_dir), "--out", str(tmp_path / "a")]) == 0
    out = capsys.readouterr().out
    assert "sign-flip" in out and "25 slots" in out
    assert "75 at another ctx (98304)" in out and "25 at another ctx (98304)" in out
    assert out.count("reference only (pairs treated as independent)") == 2   # H2, H4; not H3
    assert "quads 175/200" in out


def test_onset_rows_carry_agresti_min_ci(world, tmp_path):
    # preregistration 4-2: a one-length comparison (25 pairs, one per slot) reports the
    # Agresti-Min interval of its difference; an onset row carries it at its onset length
    # and for every length with pairs
    results, tasks_dir, files = world
    q4_wrong = lambda sc, n, d, r: n >= 65536 or (n == 32768 and d == 0)    # 32768: 0:5
    write_job(results / "run1", "phase1",
              grid(F16, ("S1",)) + grid(Q8, ("S1",)) + grid(Q4, ("S1",), wrong=q4_wrong),
              [status(F16), status(Q8), status(Q4)], files)
    s = analyze_run(results, "run1", tasks_dir, tmp_path / "out")
    rows = {(o["kv"], o["scenario"]): o for o in s["onset_lengths"]}
    q4 = rows[(Q4, "S1")]
    assert q4["onset_length"] == 65536
    assert (q4["n"], q4["b"], q4["c"]) == (25, 0, 25) and q4["diff"] == pytest.approx(-1.0)
    assert (q4["diff_ci_low"], q4["diff_ci_high"]) == pytest.approx(agresti_min_ci(0, 25, 25))
    per = {p["length"]: p for p in q4["per_length"]}
    assert sorted(per) == list(LENGTHS)
    assert (per[32768]["n"], per[32768]["b"], per[32768]["c"]) == (25, 0, 5)
    assert per[32768]["p"] == pytest.approx(0.0625) and per[32768]["diff"] == pytest.approx(-0.2)
    assert (per[32768]["diff_ci_low"], per[32768]["diff_ci_high"]) == pytest.approx(
        agresti_min_ci(0, 5, 25))
    assert per[2048]["diff"] == 0.0
    assert (per[2048]["diff_ci_low"], per[2048]["diff_ci_high"]) == pytest.approx(
        agresti_min_ci(0, 0, 25))
    q8 = rows[(Q8, "S1")]                       # no onset: nothing at an onset length
    assert q8["onset_length"] is None
    assert (q8["n"], q8["diff"], q8["diff_ci_low"], q8["diff_ci_high"]) == (None,) * 4
    assert len(q8["per_length"]) == len(LENGTHS)
    assert "Agresti-Min" in s["paired_methods"]["onset_lengths"]
    assert numbers_without_source(s) == []


def test_confirmatory_reduced_ctx_pairs_counted():
    df = frame([("C1", KONLY, "S3"), ("C1", VONLY, "S3")],
               reduced=lambda combo, kv, sc, n, d, r: kv == KONLY and n == 98304)
    h4 = confirmatory_tests(df).set_index("hypothesis").loc["H4"]
    assert h4.n_reduced_ctx_pairs == 25


def test_onset_length_first_significant_lower_length():
    def wrong(combo, kv, sc, n, d, r):
        if kv == F16:
            return n == 8192 and (d == 0 or (d, r) == (1, 0))    # q4 better here: not an onset
        if n == 16384:
            return d == 0                                         # 5:0 -> p = 0.0625
        if n in (32768, 65536):
            return d == 0 or (d, r) == (1, 0)                     # 6:0 -> p = 0.031
        return False
    df = frame([("C1", F16, "S1"), ("C1", Q4, "S1")], wrong)
    cond, base = {"combo": "C1", "kv": Q4, "scenario": "S1"}, {"combo": "C1", "kv": F16, "scenario": "S1"}
    assert onset_length(df, cond, base) == 32768
    # 32768 out of memory for the baseline: not judged there, the next length is
    df2 = df[~((df.kv == F16) & (df.length == 32768))]
    assert onset_length(df2, cond, base) == 65536


def test_success_table_counts_and_oom_rows():
    df = frame([("C1", Q4, "S1")], wrong=lambda c, k, s, n, d, r: n == 2048 and d == 0 and r < 2,
               reduced=lambda c, k, s, n, d, r: n == 98304,
               skip=lambda c, k, s, n, d, r: n == 129024)
    t = success_table(df, oom={("C1", Q4, 129024)})
    row = t[(t.length == 2048) & ~t.oom].iloc[0]
    assert (row.k, row.n) == (23, 25) and row.rate == pytest.approx(0.92)
    assert (row.ci_low, row.ci_high) == pytest.approx(wilson(23, 25))
    assert t[t.length == 98304].iloc[0].n_reduced_ctx == 25
    oom_row = t[t.oom]
    assert len(oom_row) == 1 and oom_row.iloc[0].length == 129024 and oom_row.iloc[0].n == 0
    assert math.isnan(oom_row.iloc[0].rate)


def test_success_by_depth_five_reps_per_cell():
    df = frame([("C1", Q4, "S1")], wrong=lambda c, k, s, n, d, r: n == 2048 and d == 0 and r < 2)
    t = success_by_depth(df)
    assert len(t) == len(LENGTHS) * len(DEPTHS)
    row = t[(t.length == 2048) & (t.depth_idx == 0)].iloc[0]
    assert (row.k, row.n, row.depth) == (3, 5, 0.0)


def test_failure_shapes_and_char_rate():
    rows = [{"combo": "C1", "kv": KONLY, "scenario": "S3", "correct": True, "failure": "correct",
             "char_match": 1.0, "char_units": 32, "matched_distractor": False}] * 6
    rows += [{"combo": "C1", "kv": KONLY, "scenario": "S3", "correct": False, "failure": "refusal",
              "char_match": None, "char_units": 32, "matched_distractor": False}] * 2
    rows += [{"combo": "C1", "kv": KONLY, "scenario": "S3", "correct": False, "failure": "partial",
              "char_match": 31 / 32, "char_units": 32, "matched_distractor": False},
             {"combo": "C1", "kv": KONLY, "scenario": "S3", "correct": False,
              "failure": "wrong_value", "char_match": 0.25, "char_units": 32,
              "matched_distractor": False}]
    f = failure_shapes(pd.DataFrame(rows)).iloc[0]
    assert (f.n, f.n_fail, f.n_refusal, f.n_partial, f.n_wrong_value) == (10, 4, 2, 1, 1)
    assert f.refusal_rate == 0.5 and f.partial_rate == 0.25 and f.wrong_value_rate == 0.25
    assert (f.refusal_ci_low, f.refusal_ci_high) == pytest.approx(wilson(2, 4))
    assert f.char_match_mean == pytest.approx((31 / 32 + 0.25) / 2)
    assert (f.char_units_matched, f.char_units_total) == (39, 64)
    assert (f.char_ci_low, f.char_ci_high) == pytest.approx(wilson(39, 64))
    # characters of one trial are correlated: the interval must say it is not a real 95 % CI
    assert f.char_ci_method == ("wilson over pooled characters (S3c: answer words); "
                                "not independent; descriptive")


# ---------------------------------------------------------------- design 12-C
def test_h4_grouping_and_char_match_histogram():
    def row(failure, cm):
        return {"combo": "C1", "kv": VONLY, "scenario": "S3", "correct": failure == "correct",
                "failure": failure, "char_match": cm, "char_units": 32, "matched_distractor": False}
    rows = [row("correct", 1.0)] * 3 + [row("refusal", None)] * 2 + [
        row("partial", 31 / 32), row("partial", 0.5), row("partial", 1 - 3 / 10),
        row("wrong_value", 0.0), row("wrong_value", 0.1), row("wrong_value", 1 - 7 / 10),
        row("wrong_value", 0.25)]
    f = failure_shapes(pd.DataFrame(rows)).iloc[0]
    # "not found or another value" (refusal + wrong_value) against "a few characters wrong"
    assert (f.n_fail, f.n_not_found, f.n_partial) == (9, 6, 3)
    assert f.not_found_rate == pytest.approx(6 / 9)
    assert (f.not_found_ci_low, f.not_found_ci_high) == pytest.approx(wilson(6, 9))
    # char_match of the failures that gave a value, bins of 0.1 (the last one, [0.9, 1.0],
    # closed); 1 - 7/10 = 0.30000000000000004 and 1 - 3/10 land in the bins of 0.3 and 0.7
    assert f.char_match_hist == [1, 1, 1, 1, 0, 1, 0, 1, 0, 1]
    assert f.n_fail_with_char_match == 7
    assert "silent_many" not in f.index and "silent_rate" not in f.index


def test_reliable_length_interval_deterministic_and_brackets_point():
    # nested failing slots: (0, 0) from 4096, (0, 1) from 8192, (0, 2) from 16384, every slot
    # from 32768 -> 25, 24, 23, 22 of 25 correct: the 90 % rule stops at 16384, point 8192
    first = {(0, 0): 4096, (0, 1): 8192, (0, 2): 16384}
    df = frame([("C1", F16, "S1")],
               wrong=lambda combo, kv, sc, n, d, r: n >= first.get((d, r), 32768))
    point = reliable_length(dict(df.groupby("length")["correct"].mean()))
    assert point == 8192
    lo, hi = reliable_length_interval(df)
    assert (lo, hi) == reliable_length_interval(df)              # fixed seed: repeatable
    assert lo <= point <= hi and (lo, hi) == (2048, 16384)
    # the registered resampling: draws of the slots (slot order) from default_rng(SEED),
    # per-length rates of the drawn slots, the 90 % rule over all shorter lengths, then the
    # 2.5th / 97.5th percentile lengths (inverted CDF: lengths of the grid; 0 = none)
    slots = sorted(set(zip(df.depth_idx, df.rep)))
    idx = np.random.default_rng(SEED).integers(0, len(slots), size=(2000, len(slots)))
    ok = {(n, d, r): c for n, d, r, c in zip(df.length, df.depth_idx, df.rep, df.correct)}
    found = [reliable_length({n: np.mean([ok[(n, *slots[i])] for i in draw]) for n in LENGTHS}) or 0
             for draw in idx]
    expected = np.percentile(found, [2.5, 97.5], method="inverted_cdf")
    assert reliable_length_interval(df, reps=2000) == tuple(int(x) or None for x in expected)
    # no spread; nothing reliable; an unmeasured length stops every resample like the point
    assert reliable_length_interval(frame([("C1", F16, "S1")])) == (129024, 129024)
    assert reliable_length_interval(frame([("C1", F16, "S1")], wrong=lambda *k: True)) == (None, None)
    no_top = frame([("C1", F16, "S1")], skip=lambda combo, kv, sc, n, d, r: n == 129024)
    assert reliable_length_interval(no_top) == (98304, 98304)
    assert reliable_length_interval(df.iloc[0:0]) == (None, None)
    with pytest.raises(ValueError):
        reliable_length_interval(frame([("C1", F16, "S1"), ("C1", Q4, "S1")]))   # two curves


def test_h3_sensitivity_uses_f16_both_correct_quads():
    # the hash is harder at baseline: f16 S3 fails from 98304; q4 S3 fails from 65536, q4 S3c
    # from 98304. Registered H3: x = +1 at 65536, -1 at 98304 and 129024 (only the phrase can
    # still drop there): slot sums -1, "the phrase drops more", significant
    def wrong(combo, kv, sc, n, d, r):
        if kv == F16:
            return sc == "S3" and n >= 98304
        return n >= (65536 if sc == "S3" else 98304)
    quads = [("C1", kv, sc) for kv in (F16, Q4) for sc in ("S3", "S3c")]
    df = frame(quads, wrong)
    reg = confirmatory_tests(df).set_index("hypothesis").loc["H3"].to_dict()
    assert reg["diff"] == pytest.approx(-25 / 200) and not reg["direction_ok"]
    s = h3_sensitivity(df, registered=reg)
    assert s["name"] == "H3 sensitivity" and s["exploratory"] is True and s["source"] == "measured"
    # only the quads where f16-f16 got both right (2048 .. 65536): q4_0-q4_0 S3 vs S3c
    assert (s["n_quads_complete"], s["n_quads"]) == (200, 150)
    assert s["n_excluded_f16_not_both_correct"] == 50
    assert (s["b"], s["c"], s["n_slots"]) == (0, 25, 25)
    assert (s["rate_a"], s["rate_b"]) == (pytest.approx(125 / 150), 1.0)
    assert s["diff"] == pytest.approx(-25 / 150) and s["p"] == pytest.approx(2 / 2 ** 25)
    assert (s["diff_ci_low"], s["diff_ci_high"]) == slot_bootstrap_ci([-1] * 25, [6] * 25)
    assert s["direction_ok"] and s["significant"]
    assert s["registered"] == {"direction_ok": False, "significant": True,
                               "verdict": "not supported"}
    assert s["scale_dependent"] is True
    # the hash alone drops, f16 at the ceiling: both analyses agree
    agree = frame(quads, wrong=lambda combo, kv, sc, n, d, r: kv == Q4 and sc == "S3" and n >= 65536)
    reg = confirmatory_tests(agree).set_index("hypothesis").loc["H3"].to_dict()
    s = h3_sensitivity(agree, registered=reg)
    assert s["n_quads"] == 200 and s["scale_dependent"] is False
    assert h3_sensitivity(agree)["scale_dependent"] is None        # nothing to compare with
    # the same-ctx rule of H3: all four trials at one server ctx
    moved = frame(quads, wrong, ctx=lambda combo, kv, sc, n, d, r: (
        100352 if (kv, sc, n) == (Q4, "S3c", 2048) else 131072))
    s = h3_sensitivity(moved)
    assert (s["n_quads_complete"], s["dropped_ctx_mismatch"]) == (175, 25)
    assert s["ctx_mismatch_lengths"] == [2048]


def test_8bit_equivalence_margin():
    assert EQUIVALENCE_MARGIN == 0.05
    assert equivalence_verdict(0.04) == "equivalent_within_5pp"
    assert equivalence_verdict(0.06) == "undetermined"
    assert equivalence_verdict(0.05) == "undetermined"            # strictly below the margin
    assert equivalence_verdict(math.nan) == "undetermined"
    conds = [("C1", kv, sc) for kv in (F16, Q8) for sc in BASIC]
    same = eight_bit_equivalence(frame(conds))
    assert (same["n_pairs"], same["diff"]) == (600, 0)
    assert (same["diff_ci_low"], same["diff_ci_high"]) == (0, 0)
    assert same["verdict"] == "equivalent_within_5pp" and same["margin"] == 0.05
    # q8 fails in the five depth-0 slots from 32768, all three scenarios: f16 - q8 = 60 / 600
    worse = eight_bit_equivalence(frame(
        conds, wrong=lambda combo, kv, sc, n, d, r: kv == Q8 and d == 0 and n >= 32768))
    assert worse["diff"] == pytest.approx(0.1)
    slot_sums = [12] * 5 + [0] * 20                          # slots in order: depth 0 first
    assert (worse["diff_ci_low"], worse["diff_ci_high"]) == slot_bootstrap_ci(slot_sums, [24] * 25)
    assert worse["diff_ci_high"] >= 0.05 and worse["verdict"] == "undetermined"
    assert worse["cond_a"] == "C1 f16-f16 S1+S2+S3" and worse["cond_b"] == "C1 q8_0-q8_0 S1+S2+S3"
    assert worse["exploratory"] is True and worse["source"] == "measured"
    assert eight_bit_equivalence(frame(conds[:3])) is None           # no 8-bit trials


def test_h8_gemma_more_sensitive():
    from memcliff.analysis import _curve_sections

    # first failing length of every slot (none: all right)
    first = {("C1", Q4): 65536, ("C3", F16): 65536, ("C3", Q4, "S1"): 8192,
             ("C3", Q4, "S2"): 65536, ("C3", Q4, "S3"): 2048}

    def wrong(combo, kv, sc, n, d, r):
        start = first.get((combo, kv, sc), first.get((combo, kv)))
        return start is not None and n >= start
    df = frame([(c, kv, sc) for c in ("C1", "C3") for kv in (F16, Q4) for sc in BASIC], wrong)
    h8 = {r["scenario"]: r for r in _curve_sections(df, success_table(df), set())["h8"]}
    assert sorted(h8) == list(BASIC)
    s1 = h8["S1"]
    assert (s1["c1_reliable_f16"], s1["c1_reliable_q4"]) == (129024, 32768)
    assert (s1["c3_reliable_f16"], s1["c3_reliable_q4"]) == (32768, 4096)
    assert s1["c1_ratio_q4_over_f16"] == pytest.approx(32768 / 129024)
    assert s1["c3_ratio_q4_over_f16"] == pytest.approx(0.125)
    assert s1["gemma_more_sensitive"] is True
    assert (s1["c1_onset_length"], s1["c3_onset_length"]) == (65536, 8192)
    assert h8["S2"]["c3_ratio_q4_over_f16"] == 1.0 and h8["S2"]["gemma_more_sensitive"] is False
    # Gemma q4 fails at the shortest length: no reliable length, no ratio, no direction
    assert h8["S3"]["c3_reliable_q4"] is None and h8["S3"]["gemma_more_sensitive"] is None
    assert all(r["kv"] == Q4 and r["exploratory"] and r["source"] == "measured" for r in h8.values())


def test_h8_from_phase_4_alone():
    # design 12-D: C3 runs S3 in phase 4 (optional tier 1) and S1/S2 only in phase 9; with
    # phase 4 alone H8 is judged on S3, and a scenario without Gemma data gets no row (C1 has
    # S1-S3 from phase 1)
    from memcliff.analysis import _curve_sections

    first = {("C1", Q4): 65536, ("C3", Q4): 8192}

    def wrong(combo, kv, sc, n, d, r):
        start = first.get((combo, kv))
        return start is not None and n >= start
    conds = [("C1", kv, sc) for kv in (F16, Q4) for sc in BASIC]
    df = frame(conds + [("C3", kv, "S3") for kv in (F16, Q4)], wrong)
    [row] = _curve_sections(df, success_table(df), set())["h8"]
    assert row["scenario"] == "S3"
    assert (row["c1_reliable_f16"], row["c1_reliable_q4"]) == (129024, 32768)
    assert (row["c3_reliable_f16"], row["c3_reliable_q4"]) == (129024, 4096)
    assert row["gemma_more_sensitive"] is True and row["censored"] is False
    # no Gemma data at all (core phases only): no H8 row
    df = frame(conds, wrong)
    assert _curve_sections(df, success_table(df), set())["h8"] == []


def test_eight_bit_pairs_phase_2_with_phase_1(world, tmp_path):
    # design 12-D: q8_0-q8_0 is core phase 2 (pair B), f16-f16 core phase 1 (pair A); the
    # 8-bit rule pairs their trials by key across the two job folders
    results, tasks_dir, files = world
    write_job(results / "run1", "phase1", grid(F16, BASIC) + grid(Q4, BASIC),
              [status(F16), status(Q4)], files)
    write_job(results / "run1", "phase2", grid(Q8, BASIC, wrong=lambda sc, n, d, r: n >= 65536),
              [status(Q8, phase=2)], basic_files(files))
    eight = analyze_run(results, "run1", tasks_dir, tmp_path / "out")["eight_bit"]
    assert (eight["n_pairs"], eight["b"], eight["c"]) == (600, 225, 0)
    assert eight["diff"] == pytest.approx(225 / 600) and eight["verdict"] == "undetermined"


def test_pooled_comparisons_need_all_three_scenarios():
    # design 12-D: C2 runs only S3 (phase 6), C3 S3 (phase 4; S1/S2 in phase 9), K only / V only
    # S3 (phase 3; S1/S2 in phase 8), K8V4 only S3 (phase 7). A "[S1+S2+S3]" comparison of
    # such a condition would repeat its S3 comparison under a pooled name, so it is made only
    # when S1, S2 and S3 all have data on both sides
    conds = [("C1", kv, sc) for kv in (F16, Q4, Q8) for sc in BASIC + ("S3c",)]
    conds += [("C1", kv, "S3") for kv in (KONLY, VONLY, K8V4)]
    conds += [(combo, kv, "S3") for combo in ("C2", "C3") for kv in (F16, Q4)]
    names = {c.name for c in exploratory_comparisons(frame(conds))}
    assert {"C2 q4_0-q4_0 vs f16-f16 [S3]", "C3 q4_0-q4_0 vs f16-f16 [S3]",
            "C1 q8_0-q4_0 vs f16-f16 [S3]", "C1 q4_0-f16 vs f16-f16 [S3]"} <= names
    assert [n for n in names if n.endswith("[S1+S2+S3]")] == ["C1 q8_0-q8_0 vs f16-f16 [S1+S2+S3]"]
    assert not {"H4 [S1]", "H4 [S2]"} & names                  # phase 8 not run
    # phases 8 and 9 run: the pooled comparisons and H4 on S1/S2 come back
    more = [("C1", kv, sc) for kv in (KONLY, VONLY) for sc in ("S1", "S2")]
    more += [("C3", kv, sc) for kv in (F16, Q4) for sc in ("S1", "S2")]
    names = {c.name for c in exploratory_comparisons(frame(conds + more))}
    assert {"C3 q4_0-q4_0 vs f16-f16 [S1+S2+S3]", "C1 q4_0-f16 vs f16-f16 [S1+S2+S3]",
            "C1 f16-q4_0 vs f16-f16 [S1+S2+S3]", "H4 [S1]", "H4 [S2]"} <= names
    assert "C1 q8_0-q4_0 vs f16-f16 [S1+S2+S3]" not in names


def test_h1_judged_curves_present_or_not():
    from memcliff.analysis import _curve_sections

    df = frame([("C1", F16, "S3"), ("C1", F16, "S1")],
               wrong=lambda combo, kv, sc, n, d, r: sc == "S1" and n >= 8192)
    cs = _curve_sections(df, success_table(df), set())
    judged = cs["h1_judged"]
    assert [(c["kv"], c["scenario"], c["measured"], c["cliff"]) for c in judged["curves"]] == [
        (F16, "S3", True, False), (Q4, "S3", False, None)]
    assert (judged["n_curves"], judged["n_measured"], judged["n_with_cliff"]) == (2, 1, 0)
    assert judged["cliff_observed"] is False
    assert (cs["h1_all"]["n_curves"], cs["h1_all"]["n_with_cliff"]) == (2, 1)   # the S1 curve
    none = _curve_sections(df.iloc[0:0], success_table(df.iloc[0:0]), set())["h1_judged"]
    assert none["n_measured"] == 0 and none["cliff_observed"] is None


def test_h1_all_counts_core_phase_curves_only():
    # the count "M of N C1 curves" covers the C1 curves of the core phases 1-3 (S1, S2, S3,
    # S3c); optional phase 7 (K8V4 S3) and phase 8 (K only / V only S1, S2) do not change N
    from memcliff.analysis import _curve_sections

    core = [("C1", kv, sc) for kv in (F16, Q4, Q8) for sc in BASIC + ("S3c",)]
    core += [("C1", kv, "S3") for kv in (KONLY, VONLY)]
    extra = [("C1", K8V4, "S3")] + [("C1", kv, sc) for kv in (KONLY, VONLY) for sc in ("S1", "S2")]
    wrong = lambda combo, kv, sc, n, d, r: kv in (Q4, K8V4) and n >= 65536
    for conds in (core, core + extra):
        df = frame(conds, wrong=wrong)
        every = _curve_sections(df, success_table(df), set())["h1_all"]
        assert (every["n_curves"], every["n_with_cliff"]) == (14, 4)
        assert "C1 q8_0-q4_0 S3" not in every["with_cliff"]
        assert "core phases 1-3" in every["family"]


def test_cliff_sensitivity_drops():
    # post hoc (docs/posthoc_plan.md): cliffs found at drops 0.4, 0.5 and 0.6; H1 stays at 0.5
    from memcliff.analysis import _curve_sections

    def wrong(combo, kv, sc, n, d, r):
        slot = d * REPS + r
        # f16: 11 of 25 wrong from 32768 on (a fall of 0.44); q4: 16 of 25 from 65536 (0.64)
        return (kv == F16 and n >= 32768 and slot < 11) or (kv == Q4 and n >= 65536 and slot < 16)

    df = frame([("C1", F16, "S3"), ("C1", Q4, "S3")], wrong=wrong)
    cs = _curve_sections(df, success_table(df), set())
    sens = cs["cliff_sensitivity"]
    assert sens["drops"] == [0.4, 0.5, 0.6] and sens["registered_drop"] == 0.5
    assert sens["post_hoc"] is True and sens["exploratory"] is True
    got = {b["drop"]: (b["h1_judged_n_with_cliff"], b["h1_all_n_with_cliff"], b["registered"])
           for b in sens["by_drop"]}
    assert got == {0.4: (2, 2, False), 0.5: (1, 1, True), 0.6: (1, 1, False)}
    at_04 = sens["by_drop"][0]
    assert at_04["h1_judged_where"] == ["f16-f16 16384 -> 32768", "q4_0-q4_0 32768 -> 65536"]
    assert [(c["kv"], c["from_length"], c["to_length"]) for c in at_04["curves_with_cliff"]] == [
        (F16, 16384, 32768), (Q4, 32768, 65536)]
    assert cs["h1_judged"]["n_with_cliff"] == 1          # the registered judgement is unchanged


# ---------------------------------------------------------------- memory
def mp(kv, ctx, used, kv_mib=0.0, status="ok", combo="C1", idle=500, shared=None,
       long_status="ok"):
    """A memory point using `used` MiB (peak_mib - idle_mib) at the peak of its long request;
    the reading after the 1-token warm-up (loaded_mib) is lower and enters no fit. A point
    whose server did not start ("oom", "error", ...) made no long request."""
    if status != "ok":
        return MemPoint(combo, kv, ctx, idle, idle + used, kv_mib, 0.0, status, 0.0, shared)
    return MemPoint(combo, kv, ctx, idle, idle + used // 2, kv_mib, 0.0, status, 0.0, shared,
                    peak_mib=idle + used, long_status=long_status,
                    long_tokens=ctx - 2048 if long_status == "ok" else None, long_seconds=1.0)


def test_fit_length_ignores_points_that_are_not_ok():
    pts = [mp(F16, 32768, 10 * 1024), mp(F16, 65536, 14 * 1024),
           mp(F16, 131072, 0, status="oom"), mp(F16, 98304, 99999, status="kv_mismatch")]
    assert fit_length(pts, 12, 1.0) == 40960


def test_fit_length_clips_and_rounds_down():
    pts = [mp(Q4, 32768, 4000), mp(Q4, 65536, 4100)]
    assert fit_length(pts, 24, 1.0) == 131072                  # never above the server maximum
    pts = [mp(Q4, 32768, 30000), mp(Q4, 65536, 31000)]
    assert fit_length(pts, 8, 1.0) == 0                        # model alone does not fit
    pts = [mp(F16, 32768, 9096), mp(F16, 65536, 13192)]        # 5000 + 0.125 MiB/token
    assert fit_length(pts, 8, 1.0) == 16384                    # 17344 rounded down to 1024s
    assert fit_doc_length(16384) == 14336 and fit_doc_length(1024) == 0


def test_fit_length_refuses_unusable_points():
    with pytest.raises(ValueError):
        fit_length([mp(F16, 32768, 9096)], 8, 1.0)              # one ctx: no line
    with pytest.raises(ValueError):
        fit_length([mp(F16, 32768, 9096), mp(Q4, 65536, 7504)], 8, 1.0)   # two conditions


def test_h6_ratio():
    pts = [mp(F16, 32768, 9096, kv_mib=4096), mp(Q4, 32768, 6352, kv_mib=1152),
           mp(KONLY, 32768, 9096 - 736, kv_mib=2624)]
    # actual 2744 MiB saved; theory 4096 x (1 - 4.5/16) = 2944
    assert h6_ratio(pts, Q4, 32768) == pytest.approx(2744 / 2944)
    # K only: theory ratio (4.5/16 + 1) / 2 -> 4096 x 0.359375 = 1472 saved in theory
    assert h6_ratio(pts, KONLY, 32768) == pytest.approx(736 / 1472)
    with pytest.raises(ValueError):
        h6_ratio([mp(F16, 32768, 9096, kv_mib=4096, status="oom"), mp(Q4, 32768, 6352)], Q4, 32768)


def test_fit_uses_peak_and_skips_long_oom():
    # 5000 + 0.125 MiB/token at the long requests' peaks (mp: the loaded readings are lower)
    pts = [mp(F16, 34816, 9352), mp(F16, 67584, 13448),
           mp(F16, 100352, 15900, long_status="oom"),   # server up, the document did not fit
           mp(F16, 18432, 99999, long_status="error"),
           mp(F16, 10240, 99999, long_status="kv_mismatch"),
           MemPoint("C1", F16, 6144, 500, 90000, 0.0, 0.0, "ok")]   # written before the long request
    assert fit_line(pts) == (Fraction(1, 8), Fraction(5000))
    assert fit_length(pts, 8, 1.0) == 16384
    with pytest.raises(ValueError, match="long request"):
        fit_line([mp(F16, 34816, 9352), mp(F16, 67584, 13448, long_status="oom")])


def test_fit_extrapolated_flag():
    # ok points from 4096 up to 67584 (5000 + 0.125 MiB/token); 100352 and 131072 did not
    # start on the 16 GB card
    pts = [mp(F16, c, 5000 + c // 8) for c in (4096, 6144, 10240, 18432, 34816, 67584)] + [
        mp(F16, 100352, 0, status="oom"), mp(F16, 131072, 0, status="oom")]
    assert fit_length_detail(pts, 24, 1.0) == (131072, True)     # beyond the measured range
    assert fit_length_detail(pts, 8, 1.0) == (16384, False)      # 17344 rounded down: inside
    assert fit_length_detail(pts, 12, 1.0) == (49152, False)
    assert fit_length_detail(pts, 6, 1.0) == (0, True)           # below the smallest ctx
    assert fit_length(pts, 24, 1.0) == 131072                     # the ctx alone, as before
    # both ends of the measured range count as inside
    edge = [mp(F16, 16384, 7048), mp(F16, 65536, 13192)]
    assert fit_length_detail(edge, 7.8828125, 1.0) == (16384, False)
    assert fit_length_detail(edge, 13.8828125, 1.0) == (65536, False)


def test_h6_uses_peak():
    pts = [mp(F16, 34816, 9096, kv_mib=4096), mp(Q4, 34816, 6352, kv_mib=1152),
           mp(F16, 67584, 13192, kv_mib=8448),
           mp(Q4, 67584, 15000, kv_mib=2376, long_status="oom")]
    # at the peaks 2744 MiB saved of 2944 in theory (the loaded readings would give 1372)
    assert h6_ratio(pts, Q4, 34816) == pytest.approx(2744 / 2944)
    with pytest.raises(ValueError):          # q4's long request ran out of memory at 67584
        h6_ratio(pts, Q4, 67584)


def test_h6_needs_ratio_below_09():
    from memcliff.analysis import _memory_sections

    assert H6_SUPPORT_BELOW == 0.9
    # f16 KV cache 4096 MiB: theoretical savings q4 2944, q8 1920, K only 1472 MiB
    pts = [mp(F16, 32768, 9096, kv_mib=4096), mp(Q4, 32768, 9096 - 2797),
           mp(Q8, 32768, 9096 - 1728), mp(KONLY, 32768, 9096 - 1251)]
    judge = {j["kv"]: j for j in _memory_sections(pts, {}, {})["h6"]["judgement"]}
    assert judge[Q4]["ratio"] == pytest.approx(2797 / 2944)       # 0.95: below 1, not below 0.9
    assert judge[Q8]["ratio"] == 0.9                               # the bound itself
    assert judge[KONLY]["ratio"] == pytest.approx(1251 / 1472)     # 0.85
    assert {kv: j["supported"] for kv, j in judge.items()} == {Q4: False, Q8: False, KONLY: True}
    assert all("below_one" not in j for j in judge.values())


def test_reproducibility_identical_output_share():
    a = pd.DataFrame({"trial": ["t1", "t2", "t3", "t4", "t5"], "output": ["x", "y", "z", "w", "v"]})
    b = pd.DataFrame({"trial": ["t1", "t2", "t3", "t4", "t9"], "output": ["x", "y", "z", "W", "v"]})
    assert reproducibility(a, b) == pytest.approx(0.75)


# ---------------------------------------------------------------- result folders
def write_task_files(tasks_dir: Path, scenarios=("S1", "S2", "S3", "S3c", "S6")) -> dict[str, str]:
    model_dir = tasks_dir / MODEL
    manifest = {}
    for sc in scenarios:
        tasks = [Task(task_key(MODEL, Scenario(sc), n, d, r), MODEL, Scenario(sc), n, d, r,
                      "prompt", n, ANSWERS[sc]) for n, d, r in ALL_CELLS]
        manifest[f"{sc}.jsonl"] = write_tasks(tasks, model_dir / f"{sc}.jsonl")
    (model_dir / "manifest.json").write_text(json.dumps(manifest, sort_keys=True) + "\n")
    return manifest


def rec(kv, sc, n, d, r, output, *, combo="C1", valid=True, failure=None, ctx=131072):
    return {"trial": trial_key(combo, kv, Scenario(sc), n, d, r),
            "task_key": task_key(MODEL, Scenario(sc), n, d, r), "combo": combo, "kv": kv,
            "model_id": MODEL, "scenario": sc, "length": n, "depth_idx": d, "rep": r,
            "output": output, "tokens_evaluated": n, "truncated": False,
            "prompt_per_second": 1000.0 + n / 1024, "predicted_per_second": 50.0,
            "top2": [[["a", 0.9], ["b", 0.05]], [["c", 0.6], ["d", 0.3]]],
            "valid": valid, "failure": failure, "error": None, "ts": "2026-11-20T00:00:00+00:00",
            "ctx": ctx}


def grid(kv, scenarios, wrong=lambda sc, n, d, r: False, skip=lambda sc, n, d, r: False,
         output=None, reps=range(REPS), ctx=lambda n: 131072):
    out = []
    for sc in scenarios:
        for n, d, r in ALL_CELLS:
            if r not in reps or skip(sc, n, d, r):
                continue
            text = output(sc, n, d, r) if output else (WRONG[sc] if wrong(sc, n, d, r) else ANSWERS[sc])
            out.append(rec(kv, sc, n, d, r, text, ctx=ctx(n)))
    return out


def status(kv, st="ok", oom=(), combo="C1", phase=1, shared=False, detail=None, ctx_used=131072):
    line = {"phase": phase, "combo": combo, "kv": kv, "status": st, "ctx_used": ctx_used,
            "oom_lengths": list(oom), "shared_gpu": shared, "log": None, "ts": "t"}
    if detail:
        line["detail"] = detail
    return line


def write_job(run_dir: Path, job: str, records, lines, files, commit="c0ffee"):
    jd = run_dir / job
    jd.mkdir(parents=True, exist_ok=True)
    meta = {"repo": {"commit": commit, "dirty": False}, "llama_server_version": "version: b12342",
            "build_options": None, "model": {"file": "m.gguf", "bytes": 1},
            "tasks": {"model_id": MODEL, "files": dict(files)}}
    (jd / "job_meta.json").write_text(json.dumps(meta))
    by_cond: dict[tuple, list] = {}
    for r in records:
        by_cond.setdefault((r["combo"], r["kv"]), []).append(r)
    for (combo, kv), recs in by_cond.items():
        with open(jd / f"answers_{combo}_{kv}.jsonl", "a", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
    with open(jd / "status.jsonl", "a", encoding="utf-8") as f:
        for line in lines:
            f.write(json.dumps(line) + "\n")
    return jd


@pytest.fixture
def world(tmp_path):
    tasks_dir = tmp_path / "tasks"
    files = write_task_files(tasks_dir)
    return tmp_path / "results", tasks_dir, files


def basic_files(files):
    return {k: v for k, v in files.items() if k in ("S1.jsonl", "S2.jsonl", "S3.jsonl")}


def test_load_scores_every_record(world):
    results, tasks_dir, files = world
    recs = grid(F16, ["S1"], wrong=lambda sc, n, d, r: n == 2048 and d == 0)
    recs += [rec(F16, "S3", 2048, 0, 0, f"The checksum is {PARTIAL_HASH}.")]
    write_job(results / "run1", "phase1", recs, [status(F16)], files)
    df = load_results([results / "run1"], tasks_dir)
    s1 = df[df.scenario == "S1"]
    assert len(s1) == 200 and s1.correct.sum() == 195
    assert set(s1[~s1.correct].failure) == {"refusal"} and s1.char_match.isna().all()
    s3 = df[df.scenario == "S3"].iloc[0]
    assert s3.failure == "partial" and s3.char_match == pytest.approx(31 / 32)
    assert s3.extracted == PARTIAL_HASH and s3.answer == HASH and s3.char_units == 32
    assert set(df.run_id) == {"run1"} and not df.reduced_ctx.any()


def test_last_record_per_trial_wins(world):
    results, tasks_dir, files = world
    recs = [rec(F16, "S1", 2048, 0, 0, None, valid=False, failure="request"),   # retried ...
            rec(F16, "S1", 2048, 0, 0, ANSWERS["S1"]),                          # ... then answered
            rec(F16, "S1", 2048, 0, 1, ANSWERS["S1"]),
            rec(F16, "S1", 2048, 0, 1, WRONG["S1"]),                            # last line counts
            rec(F16, "S1", 2048, 0, 2, ANSWERS["S1"]),
            rec(F16, "S1", 2048, 0, 2, "x", valid=False, failure="invalid"),    # last is invalid
            rec(F16, "S1", 2048, 0, 3, "x", valid=False, failure="invalid")]
    write_job(results / "run1", "phase1", recs, [status(F16)], files)
    loaded = load_all([results / "run1"], tasks_dir)
    df = loaded.df.set_index("rep")
    assert sorted(df.index) == [0, 1]
    assert df.loc[0, "correct"] and not df.loc[1, "correct"]
    cond = next(c for c in loaded.report["conditions"] if c["kv"] == F16)
    assert (cond["n_trials"], cond["n_valid"], cond["n_invalid"], cond["n_request_failed"],
            cond["n_superseded"]) == (4, 2, 2, 0, 3)


def test_oom_cell_needs_no_valid_record_at_that_length(world):
    results, tasks_dir, files = world
    recs = grid(F16, ["S1"], skip=lambda sc, n, d, r: n in (65536, 129024))
    recs += grid(Q4, ["S1"], skip=lambda sc, n, d, r: n == 129024)          # 98304 measured
    recs += grid(Q8, ["S1"], skip=lambda sc, n, d, r: n == 129024)
    recs += [rec(Q8, "S1", 129024, 0, 0, "x", valid=False, failure="invalid")]  # only invalid
    lines = [status(F16, oom=[129024]), status(Q4, oom=[98304, 129024]),
             status(Q8, oom=[129024])]
    write_job(results / "run1", "phase1", recs, lines, files)
    loaded = load_all([results / "run1"], tasks_dir)
    assert loaded.oom == {("C1", F16, 129024), ("C1", Q4, 129024), ("C1", Q8, 129024)}
    # the public helper agrees once it knows the valid records
    assert oom_cells([results / "run1" / "phase1" / "status.jsonl"], loaded.df) == loaded.oom
    # a length missing without an oom_lengths entry is not an out-of-memory cell
    assert ("C1", F16, 65536) not in loaded.oom


def test_error_and_oom_lines_do_not_drop_a_condition(world):
    results, tasks_dir, files = world
    lines = [status(F16), status(F16, "error", detail="server did not start"),
             status(F16, "oom", oom=LENGTHS, ctx_used=None)]
    write_job(results / "run1", "phase1", grid(F16, ["S1"]), lines, files)
    loaded = load_all([results / "run1"], tasks_dir)
    assert len(loaded.df) == 200 and loaded.oom == set()
    problems = loaded.report["status_problems"]
    assert [p["status"] for p in problems] == ["error", "oom"]
    assert problems[0]["detail"] == "server did not start"
    assert numbers_without_source(loaded.report) == []


def test_kv_mismatch_condition_excluded_from_its_run(world):
    results, tasks_dir, files = world
    recs = grid(KONLY, ["S3"]) + grid(VONLY, ["S3"])
    lines = [status(KONLY, "kv_mismatch", phase=3, detail="K type f16 in log"),
             status(VONLY, phase=3)]
    write_job(results / "run1", "phase3", recs, lines, basic_files(files))
    loaded = load_all([results / "run1"], tasks_dir)
    assert set(loaded.df.kv) == {VONLY}
    (row,) = loaded.report["kv_mismatch"]
    assert (row["combo"], row["kv"], row["job"], row["run_id"], row["replaced_by"],
            row["n_records_excluded"], row["detail"]) == (
        "C1", KONLY, "phase3", "run1", None, 200, "K type f16 in log")


def test_kv_mismatch_condition_replaced_by_remeasure_run(world):
    results, tasks_dir, files = world
    write_job(results / "run1", "phase3",
              grid(KONLY, BASIC, wrong=lambda *k: True) + grid(VONLY, BASIC),
              [status(KONLY, "kv_mismatch", phase=3), status(VONLY, phase=3)], basic_files(files))
    # the re-measure run re-ran the whole phase: only the mismatched condition is taken from it
    write_job(results / "run2", "phase3",
              grid(KONLY, BASIC) + grid(VONLY, BASIC, wrong=lambda *k: True),
              [status(KONLY, phase=3, oom=[129024]), status(VONLY, phase=3)], basic_files(files))
    loaded = load_all([results / "run1", results / "run2"], tasks_dir)
    k = loaded.df[loaded.df.kv == KONLY]
    v = loaded.df[loaded.df.kv == VONLY]
    assert set(k.run_id) == {"run2"} and k.correct.all() and len(k) == 600
    assert set(v.run_id) == {"run1"} and v.correct.all() and len(v) == 600
    assert loaded.report["kv_mismatch"][0]["replaced_by"] == "run2"
    assert {(r["kv"], r["job"], r["run_id"]) for r in loaded.report["ignored_remeasure"]} == {
        (VONLY, "phase3", "run2")}
    assert loaded.oom == set()          # 129024 has valid records in the re-measure run


def test_kv_mismatch_also_in_remeasure_run_is_not_replaced(world):
    results, tasks_dir, files = world
    for run in ("run1", "run2"):
        write_job(results / run, "phase3", grid(KONLY, ["S3"]),
                  [status(KONLY, "kv_mismatch", phase=3)], basic_files(files))
    loaded = load_all([results / "run1", results / "run2"], tasks_dir)
    assert loaded.df.empty
    assert loaded.report["kv_mismatch"][0]["replaced_by"] is None


def test_kv_mismatch_in_rerun_does_not_touch_phase_data(world):
    results, tasks_dir, files = world
    run = results / "run1"
    write_job(run, "phase1", grid(Q4, ["S1"]) + grid(F16, ["S1"]), [status(Q4), status(F16)], files)
    # a mismatch in the final rerun job excludes only the rerun's records of that condition
    write_job(run, "rerun", grid(Q4, ["S1"], reps=(0,)) + grid(F16, ["S1"], reps=(0,)),
              [status(Q4, "kv_mismatch", phase="rerun"), status(F16, phase="rerun")],
              basic_files(files))
    # a dry-run folder moved aside after a rebuild (runbook step 6) does not count
    write_job(run, "dry_run.old", [], [status(F16, "kv_mismatch", phase="dry_run")], files)
    phase = load_all([run], tasks_dir)
    assert set(phase.df.kv) == {F16, Q4} and len(phase.df) == 400
    assert phase.report["kv_mismatch"] == []
    rerun = load_all([run], tasks_dir, kind="rerun")
    assert set(rerun.df.kv) == {F16}
    (row,) = rerun.report["kv_mismatch"]
    assert (row["kv"], row["job"], row["replaced_by"], row["n_records_excluded"]) == (
        Q4, "rerun", None, 40)


def test_kv_mismatch_in_one_phase_keeps_the_condition_in_another(world):
    results, tasks_dir, files = world
    run = results / "run1"
    write_job(run, "phase1", grid(Q4, ["S1"]), [status(Q4)], files)
    write_job(run, "phase5", grid(Q4, ["S6"]), [status(Q4, "kv_mismatch", phase=5)], files)
    loaded = load_all([run], tasks_dir)
    assert set(loaded.df.scenario) == {"S1"} and len(loaded.df) == 200
    cond = next(c for c in loaded.report["conditions"] if c["kv"] == Q4)
    assert cond["run_by_job"] == {"phase1": "run1"} and cond["n_trials"] == 200
    assert [(r["job"], r["n_records_excluded"]) for r in loaded.report["kv_mismatch"]] == [
        ("phase5", 200)]


def test_remeasure_replaces_only_the_mismatched_job_folder(world):
    results, tasks_dir, files = world
    run1, run2 = results / "run1", results / "run2"
    p1 = BASIC + ("S3c",)
    write_job(run1, "phase1", grid(Q4, p1, wrong=lambda *k: True),
              [status(Q4, "kv_mismatch", detail="fallback warning")], files)
    write_job(run1, "phase5", grid(Q4, ["S6"]), [status(Q4, phase=5)], files)
    # run2 re-measured phase 1 for q4 (all right) and, needlessly, phase 3 (all wrong)
    write_job(run2, "phase1", grid(Q4, p1), [status(Q4)], files)
    write_job(run2, "phase5", grid(Q4, ["S6"], wrong=lambda *k: True), [status(Q4, phase=5)], files)
    loaded = load_all([run1, run2], tasks_dir)
    df = loaded.df
    assert {sc: set(part.run_id) for sc, part in df.groupby("scenario")} == {
        "S1": {"run2"}, "S2": {"run2"}, "S3": {"run2"}, "S3c": {"run2"}, "S6": {"run1"}}
    assert df.correct.all() and len(df) == 5 * 200
    (row,) = loaded.report["kv_mismatch"]
    assert (row["job"], row["run_id"], row["replaced_by"], row["n_records_excluded"],
            row["detail"]) == ("phase1", "run1", "run2", 800, "fallback warning")
    assert [(r["kv"], r["job"], r["run_id"], r["n_records"]) for r in
            loaded.report["ignored_remeasure"]] == [(Q4, "phase5", "run2", 200)]
    cond = next(c for c in loaded.report["conditions"] if c["kv"] == Q4)
    assert cond["run_by_job"] == {"phase1": "run2", "phase5": "run1"}


@pytest.mark.parametrize("primary_records", [True, False], ids=["with_records", "at_start"])
def test_replacing_job_missing_a_scenario_is_an_error(world, primary_records):
    results, tasks_dir, files = world
    run1, run2 = results / "run1", results / "run2"
    # a kv_mismatch at the first answer leaves no records: phase 1's scenarios still count
    recs = grid(Q4, BASIC + ("S3c",)) if primary_records else []
    write_job(run1, "phase1", recs, [status(Q4, "kv_mismatch")], files)
    write_job(run2, "phase1", grid(Q4, BASIC), [status(Q4)], files)      # cut short: no S3c
    with pytest.raises(AnalysisError, match=r"run2/phase1 .*S3c"):
        load_all([run1, run2], tasks_dir)


def test_unknown_gpu_sharing_is_reported_as_unknown(world, tmp_path):
    results, tasks_dir, files = world
    run = results / "run1"
    write_job(run, "phase1", grid(F16, ["S1"], skip=lambda sc, n, d, r: n == 129024),
              [status(F16, oom=[129024], shared=None), status(F16)], files)
    cond = load_all([run], tasks_dir).report["conditions"][0]
    assert cond["shared_gpu"] is None             # unknown (no nvidia-smi), not "alone"
    s = analyze_run(results, "run1", tasks_dir, tmp_path / "out")
    assert s["data"]["oom_cells"][0]["shared_gpu"] is None
    with open(run / "phase1" / "status.jsonl", "a") as f:
        f.write(json.dumps(status(F16, shared=True)) + "\n")
    assert load_all([run], tasks_dir).report["conditions"][0]["shared_gpu"] is True


def test_reduced_ctx_trials_flagged(world):
    results, tasks_dir, files = world
    recs = grid(F16, ["S1"], ctx=lambda n: 100352 if n == 98304 else 131072,
                skip=lambda sc, n, d, r: n == 129024)
    write_job(results / "run1", "phase1", recs, [status(F16, oom=[129024], ctx_used=100352)], files)
    loaded = load_all([results / "run1"], tasks_dir)
    df = loaded.df
    assert df[df.reduced_ctx].length.unique().tolist() == [98304]
    assert df.reduced_ctx.sum() == 25
    t = success_table(df, loaded.oom)
    assert t[(t.length == 98304)].n_reduced_ctx.iloc[0] == 25
    assert loaded.report["conditions"][0]["n_reduced_ctx"] == 25


def test_reduced_ctx_is_below_the_combos_server_ctx(world):
    # C6 runs at its own server ctx (config.Combo.ctx = QWEN_CTX, 32768): its trials there are
    # not reduced, one below it is; a combo at CTX_SIZE (C1) at 32768 is, as before
    results, tasks_dir, files = world
    recs = [rec(F16, "S2", n, d, r, ANSWERS["S2"], combo=combo, ctx=ctx)
            for combo, n, ctx in (("C6", 2048, 32768), ("C6", 4096, 18432), ("C1", 2048, 32768))
            for d in range(len(DEPTHS)) for r in range(REPS)]
    write_job(results / "run_x", "phase23", recs,
              [status(F16, combo="C6", phase=23, ctx_used=18432),
               status(F16, combo="C1", phase=23, ctx_used=32768)], files)
    df = load_all([results / "run_x"], tasks_dir).df
    assert {(c, n): bool(g.reduced_ctx.all()) for (c, n), g in df.groupby(["combo", "length"])
            } == {("C6", 2048): False, ("C6", 4096): True, ("C1", 2048): True}
    assert not df[(df.combo == "C6") & (df.length == 2048)].reduced_ctx.any()  # any, not all


def test_job_meta_task_sha_mismatch_is_an_error(world):
    results, tasks_dir, files = world
    bad = {**files, "S1.jsonl": "0" * 64}
    write_job(results / "run1", "phase1", grid(F16, ["S1"]), [status(F16)], bad)
    with pytest.raises(AnalysisError, match="S1.jsonl"):
        load_results([results / "run1"], tasks_dir)


def test_remeasure_run_with_other_tasks_is_an_error(world):
    results, tasks_dir, files = world
    write_job(results / "run1", "phase3", grid(KONLY, ["S3"]),
              [status(KONLY, "kv_mismatch", phase=3)], basic_files(files))
    write_job(results / "run2", "phase3", grid(KONLY, ["S3"]), [status(KONLY, phase=3)],
              {**basic_files(files), "S3.jsonl": "f" * 64})
    with pytest.raises(AnalysisError, match="run2"):
        load_results([results / "run1", results / "run2"], tasks_dir)


def test_task_file_changed_after_manifest_is_an_error(world):
    results, tasks_dir, files = world
    write_job(results / "run1", "phase1", grid(F16, ["S1"]), [status(F16)], files)
    path = tasks_dir / MODEL / "S1.jsonl"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(AnalysisError, match="S1.jsonl"):
        load_results([results / "run1"], tasks_dir)


def test_missing_job_meta_is_an_error(world):
    results, tasks_dir, files = world
    jd = write_job(results / "run1", "phase1", grid(F16, ["S1"]), [status(F16)], files)
    (jd / "job_meta.json").unlink()
    with pytest.raises(AnalysisError, match="job_meta.json"):
        load_results([results / "run1"], tasks_dir)


# ---------------------------------------------------------------- whole run
def mem_lines(points=None):
    """C1 memory curve: f16 = 5000 + 0.125 MiB/token (OOM at 131072); q4 = 5200 + 0.03515625;
    V only has ok points at 65536 and 131072 but a kv_mismatch point at 32768."""
    pts = points if points is not None else [
        mp(F16, 32768, 9096, 4096.0), mp(F16, 65536, 13192, 8192.0),
        mp(F16, 131072, 0, status="oom"),
        mp(Q4, 32768, 6352, 1152.0), mp(Q4, 65536, 7504, 2304.0), mp(Q4, 131072, 9808, 4608.0),
        mp(VONLY, 32768, 6000, 2600.0, status="kv_mismatch"),
        mp(VONLY, 65536, 9000, 5200.0), mp(VONLY, 131072, 12000, 10400.0)]
    return [json.dumps(p.__dict__) for p in pts]


def build_full_run(results: Path, files: dict[str, str]) -> None:
    """C1 phases 1-2, rerun and memory curve with hand-countable outcomes:
    f16 out of memory at 129024; q4 S1-S3 wrong from 65536 and S3c from 98304; K only
    (q4_0-f16) S3 one character wrong from 32768; everything else right."""
    run = results / "run1"
    no_129k = lambda sc, n, d, r: n == 129024
    q4_wrong = lambda sc, n, d, r: n >= (98304 if sc == "S3c" else 65536)
    p1 = (grid(F16, BASIC + ("S3c",), skip=no_129k) + grid(Q8, BASIC + ("S3c",))
          + grid(Q4, BASIC + ("S3c",), wrong=q4_wrong))
    write_job(run, "phase1", p1, [status(F16, oom=[129024], ctx_used=100352), status(Q8), status(Q4)],
              files)
    konly = lambda sc, n, d, r: PARTIAL_HASH if sc == "S3" and n >= 32768 else ANSWERS[sc]
    p2 = grid(KONLY, BASIC, output=konly) + grid(VONLY, BASIC) + grid(K8V4, BASIC)
    write_job(run, "phase3", p2, [status(k, phase=3) for k in (KONLY, VONLY, K8V4)],
              basic_files(files))
    changed = lambda sc, n, d, r: ("I do not know" if (sc, n, d) == ("S1", 65536, 0)
                                   else WRONG[sc] if q4_wrong(sc, n, d, r) else ANSWERS[sc])
    rr = grid(F16, BASIC, reps=(0,), skip=no_129k) + grid(Q4, BASIC, reps=(0,), output=changed)
    write_job(run, "rerun", rr, [status(F16, oom=[129024], phase="rerun"), status(Q4, phase="rerun")],
              basic_files(files))
    (run / "memory").mkdir(parents=True)
    (run / "memory" / "C1.jsonl").write_text("\n".join(mem_lines()) + "\n")


@pytest.fixture
def full_run(world):
    results, tasks_dir, files = world
    build_full_run(results, files)
    return results, tasks_dir


def numbers_without_source(obj, path="$"):
    """Paths of dicts that hold a number (directly or in a list) but no measured/computed source."""
    bad = []
    if isinstance(obj, dict):
        direct = [v for k, v in obj.items() if k != "source"]
        has_number = any(_is_number(v) or (isinstance(v, list) and any(_is_number(x) for x in v))
                         for v in direct)
        if has_number and obj.get("source") not in ("measured", "computed"):
            bad.append(path)
        for k, v in obj.items():
            if path == "$" and k == "parameters":
                continue
            bad += numbers_without_source(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad += numbers_without_source(v, f"{path}[{i}]")
    return bad


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def test_analyze_run_confirmatory_and_descriptives(full_run, tmp_path):
    results, tasks_dir = full_run
    s = analyze_run(results, "run1", tasks_dir, tmp_path / "out")
    tests = {t["hypothesis"]: t for t in s["confirmatory"]["tests"]}
    assert (tests["H2"]["n_pairs"], tests["H2"]["dropped_oom"], tests["H2"]["b"],
            tests["H2"]["c"]) == (525, 75, 0, 150)
    # H3 quads: f16 out of memory at 129024; the hash drops at 65536 and 98304, the phrase
    # only at 98304
    h3 = tests["H3"]
    assert (h3["n_quads"], h3["dropped_oom"], h3["n_slots"]) == (175, 25, 25)
    assert (h3["drop_x"], h3["drop_y"], h3["diff"]) == pytest.approx((50 / 175, 25 / 175, 25 / 175))
    assert (tests["H4"]["n_pairs"], tests["H4"]["b"], tests["H4"]["c"]) == (200, 0, 100)
    assert all(t["p"] == pytest.approx(2 / 2 ** 25) for t in tests.values())
    assert all(t["supported"] and t["exploratory"] is False for t in tests.values())
    assert all(t["source"] == "measured" for t in tests.values())

    rel = {(r["kv"], r["scenario"], r["threshold"]): r for r in s["reliable_lengths"]}
    f16 = rel[(F16, "S1", 0.9)]
    assert (f16["length"], f16["censored"], f16["stop_reason"]) == (98304, True, "oom")
    assert rel[(Q4, "S1", 0.9)]["length"] == 32768
    assert {t for (_, _, t) in rel} == {0.8, 0.9, 0.95}
    # every slot alike: each resample gives the point (f16 stops at its out-of-memory length)
    assert (f16["reliable_lo"], f16["reliable_hi"]) == (98304, 98304)
    q4_s1 = rel[(Q4, "S1", 0.9)]
    assert (q4_s1["reliable_lo"], q4_s1["reliable_hi"]) == (32768, 32768)

    cliffs = {(c["kv"], c["scenario"]): c for c in s["cliffs"]}
    q4 = cliffs[(Q4, "S1")]
    assert (q4["from_length"], q4["to_length"], q4["length_ratio"]) == (32768, 65536, 2.0)
    assert cliffs[(F16, "S1")]["cliff"] is False
    assert s["h1_judged"]["cliff_observed"] is True and s["h1_judged"]["exploratory"] is False

    onset = {(o["kv"], o["scenario"]): o for o in s["onset_lengths"]}
    assert onset[(Q4, "S1")]["onset_length"] == 65536 and onset[(Q4, "S1")]["exploratory"]
    assert onset[(Q8, "S1")]["onset_length"] is None


def test_analyze_run_memory_numbers(full_run, tmp_path):
    results, tasks_dir = full_run
    s = analyze_run(results, "run1", tasks_dir, tmp_path / "out")
    fit = {(f["kv"], f["gpu_gib"], f["reserve_gib"]): f for f in s["fit_lengths"]}
    assert len(fit) == 2 * 3 * 3                    # f16 and q4; V only has a kv_mismatch point
    assert (fit[(F16, 8, 1.0)]["ctx"], fit[(F16, 8, 1.0)]["doc_length"]) == (16384, 14336)
    assert (fit[(Q4, 8, 1.0)]["ctx"], fit[(Q4, 8, 1.0)]["doc_length"]) == (55296, 53248)
    assert all(f["source"] == "computed" and f["exploratory"] for f in fit.values())
    assert {f["reserve_gib"] for f in fit.values()} == {0.5, 1.0, 1.5}

    h5 = {(r["kv"], r["scenario"], r["gpu_gib"], r["reserve_gib"]): r for r in s["h5"]}
    q4 = h5[(Q4, "S1", 8, 1.0)]
    assert q4["usable_length"] == 32768 and q4["gap"] == 53248 - 32768
    assert q4["reliable_length"] == {"value": 32768, "censored": False, "source": "measured"}
    assert q4["source"] == "computed"
    assert h5[(F16, "S1", 8, 1.0)]["usable_length"] == 14336

    judge = {(j["kv"]): j for j in s["h6"]["judgement"]}
    assert judge[Q4]["ctx"] == 65536                          # largest ctx where both are ok
    # 0.966: below 1, but not below the registered 0.9
    assert judge[Q4]["ratio"] == pytest.approx(5688 / 5888) and judge[Q4]["supported"] is False
    ratios = {(r["kv"], r["ctx"]): r for r in s["h6"]["ratios"]}
    assert ratios[(Q4, 32768)]["ratio"] == pytest.approx(2744 / 2944)
    assert all(r["source"] == "computed" for r in ratios.values())


def test_fit_and_h5_rows_flag_extrapolation(full_run, tmp_path, capsys):
    results, tasks_dir = full_run
    s = analyze_run(results, "run1", tasks_dir, tmp_path / "out")
    fit = {(f["kv"], f["gpu_gib"], f["reserve_gib"]): f for f in s["fit_lengths"]}
    # f16 has ok points at 32768 and 65536 only, q4 from 32768 up to 131072
    assert [fit[(F16, g, 1.0)]["extrapolated"] for g in (8, 12, 16)] == [True, False, True]
    assert [fit[(Q4, g, 1.0)]["extrapolated"] for g in (8, 12, 16)] == [False, False, False]
    h5 = {(r["kv"], r["scenario"], r["gpu_gib"], r["reserve_gib"]): r for r in s["h5"]}
    assert h5[(F16, "S3", 8, 1.0)]["extrapolated"] is True
    assert h5[(Q4, "S3", 8, 1.0)]["extrapolated"] is False
    assert main(["analyze", "--run-id", "run1", "--results-dir", str(results),
                 "--tasks-dir", str(tasks_dir), "--out", str(tmp_path / "a")]) == 0
    out = capsys.readouterr().out
    assert ("C1 f16-f16: 8 GiB 14336 (외삽 / extrapolated), 12 GiB 47104, "
            "16 GiB 79872 (외삽 / extrapolated)") in out
    assert "C1 q4_0-q4_0: 8 GiB 53248, 12 GiB 129024, 16 GiB 129024\n" in out


def test_h5_sizes_and_gap(full_run, tmp_path):
    results, tasks_dir = full_run
    assert GPU_SIZES_GIB == (8, 12, 16)              # 24 GiB cannot be measured on 16 GB cards
    s = analyze_run(results, "run1", tasks_dir, tmp_path / "out")
    assert s["parameters"]["gpu_sizes_gib"] == [8, 12, 16]
    h5 = {(r["kv"], r["scenario"], r["gpu_gib"], r["reserve_gib"]): r for r in s["h5"]}
    assert {sc for _, sc, _, _ in h5} == {"S1", "S3"}            # S1 and S3, each
    assert {g for _, _, g, _ in h5} == {8, 12, 16}
    assert all("verdict_vs_f16" not in r and "verdict_uncertain" not in r for r in h5.values())
    # gap = fit_doc_length - reliable_length, with f16-f16's gap alongside
    q4, f16 = h5[(Q4, "S1", 8, 1.0)], h5[(F16, "S1", 8, 1.0)]
    assert (q4["fit_doc_length"], q4["reliable_length"]["value"]) == (53248, 32768)
    assert (f16["fit_doc_length"], f16["reliable_length"]["value"]) == (14336, 98304)
    assert (q4["gap"], f16["gap"]) == (20480, -83968)
    # f16 stops at its out-of-memory length: its reliable length is a lower bound, the gap an
    # upper bound
    assert f16["gap_censored"] is True and q4["gap_censored"] is False
    assert (q4["gap_f16"], q4["gap_f16_censored"]) == (-83968, True)
    assert (f16["gap_f16"], f16["gap_f16_censored"]) == (None, None)
    q4, f16 = h5[(Q4, "S3", 16, 1.0)], h5[(F16, "S3", 16, 1.0)]
    assert (q4["fit_doc_length"], q4["gap"], q4["gap_f16"]) == (129024, 96256, -18432)
    assert (f16["fit_doc_length"], f16["extrapolated"], f16["gap"]) == (79872, True, -18432)
    assert all(r["source"] == "computed" and r["exploratory"] for r in h5.values())


def test_analysis_lists_long_request_oom(full_run, tmp_path, capsys):
    results, tasks_dir = full_run
    # f16 started at 100352 on the 16 GB card, but ran out of memory on its document
    with open(results / "run1" / "memory" / "C1.jsonl", "a") as f:
        f.write(json.dumps(mp(F16, 100352, 15600, 12544.0, long_status="oom").__dict__) + "\n")
    s = analyze_run(results, "run1", tasks_dir, tmp_path / "out")
    assert s["memory"]["long_oom"] == [{"combo": "C1", "kv": F16, "ctx": 100352, "length": 98304,
                                        "shared_gpu": None, "source": "measured"}]
    excluded = {(e["kv"], e["ctx"]): e for e in s["memory"]["excluded_points"]}
    assert excluded == {
        (F16, 131072): {"combo": "C1", "kv": F16, "ctx": 131072, "status": "oom",
                        "long_status": None, "source": "measured"},
        (F16, 100352): {"combo": "C1", "kv": F16, "ctx": 100352, "status": "ok",
                        "long_status": "oom", "source": "measured"}}
    fit = {(f["kv"], f["gpu_gib"], f["reserve_gib"]): f for f in s["fit_lengths"]}
    assert (fit[(F16, 8, 1.0)]["ctx"], fit[(F16, 8, 1.0)]["n_points"]) == (16384, 2)
    assert main(["analyze", "--run-id", "run1", "--results-dir", str(results),
                 "--tasks-dir", str(tasks_dir), "--out", str(tmp_path / "a")]) == 0
    assert ("long request out of memory: C1 f16-f16 ctx 100352 (document 98304 tokens)"
            in capsys.readouterr().out)


def test_long_request_kv_mismatch_excludes_the_condition(full_run, tmp_path):
    results, tasks_dir = full_run
    # q4's K/V types were not the requested ones during its long request at 65536
    (results / "run1" / "memory" / "C1.jsonl").write_text("\n".join(mem_lines([
        mp(F16, 32768, 9096, 4096.0), mp(F16, 65536, 13192, 8192.0),
        mp(Q4, 32768, 6352, 1152.0), mp(Q4, 65536, 7504, 2304.0, long_status="kv_mismatch"),
        mp(Q4, 131072, 9808, 4608.0)])) + "\n")
    s = analyze_run(results, "run1", tasks_dir, tmp_path / "out")
    assert Q4 not in {f["kv"] for f in s["fit_lengths"]}
    assert Q4 not in {r["kv"] for r in s["h6"]["ratios"]}
    assert s["memory"]["kv_mismatch"] == [{"combo": "C1", "kv": Q4, "run_id": "run1",
                                           "evidence": ["memory point"], "replaced_by": None,
                                           "n_points_excluded": 3, "source": "measured"}]


def test_memory_points_written_before_the_long_request_load(full_run, tmp_path):
    results, tasks_dir = full_run
    old = [{"combo_id": "C1", "kv": F16, "ctx": ctx, "idle_mib": 500, "loaded_mib": 500 + used,
            "kv_mib": 0.0, "compute_mib": 0.0, "status": "ok", "host_compute_mib": 0.0,
            "shared_gpu": None} for ctx, used in ((32768, 9096), (65536, 13192))]
    (results / "run1" / "memory" / "C1.jsonl").write_text("".join(json.dumps(d) + "\n" for d in old))
    pts = load_memory_points([results / "run1"])
    assert [(p.ctx, p.peak_mib, p.long_status) for p in pts] == [(32768, None, None),
                                                                 (65536, None, None)]
    s = analyze_run(results, "run1", tasks_dir, tmp_path / "out")
    assert s["fit_lengths"] == [] and s["h5"] == [] and s["h6"]["ratios"] == []
    [unavailable] = s["memory"]["fit_unavailable"]
    assert unavailable["kv"] == F16 and "long request" in unavailable["reason"]


def test_analyze_run_tags_follow_the_preregistration(full_run, tmp_path):
    results, tasks_dir = full_run
    s = analyze_run(results, "run1", tasks_dir, tmp_path / "out")
    # section 2: the H4 failure-shape description (on S3, like H4's test) belongs to a
    # confirmatory hypothesis; K only / V only on S1 and S2 is exploratory (4-1)
    shapes = {(f["kv"], f["scenario"]): f for f in s["failure_shapes"]}
    assert shapes[(KONLY, "S3")]["exploratory"] is False and shapes[(KONLY, "S3")]["h4_description"]
    assert shapes[(VONLY, "S3")]["exploratory"] is False and shapes[(VONLY, "S3")]["h4_description"]
    for kv in (KONLY, VONLY):
        for sc in ("S1", "S2"):
            assert shapes[(kv, sc)]["exploratory"] is True and not shapes[(kv, sc)]["h4_description"]
    assert shapes[(Q4, "S1")]["exploratory"] is True and not shapes[(Q4, "S1")]["h4_description"]
    assert "descriptive" in shapes[(KONLY, "S3")]["char_ci_method"]
    # every reliable-length ratio is per scenario: exploratory (the H2 effect size is the
    # pooled paired difference of the confirmatory test, 4-2)
    ratios = {(r["kv"], r["scenario"]): r for r in s["reliable_ratios"]}
    assert ratios[(Q8, "S1")]["exploratory"] is True
    assert all(ratios[(Q4, sc)]["exploratory"] is True for sc in BASIC + ("S3c",))
    assert ratios[(KONLY, "S3")]["exploratory"] is True
    # H6: the actual saving is a measured MiB difference, the theoretical saving is computed
    h6 = {(r["kv"], r["ctx"]): r for r in s["h6"]["ratios"]}[(Q4, 32768)]
    assert h6["actual_saving_mib"] == {"value": 2744.0, "source": "measured"}
    assert h6["theoretical_saving_mib"] == {"value": 2944.0, "source": "computed"}
    judge = {j["kv"]: j for j in s["h6"]["judgement"]}[Q4]
    assert judge["actual_saving_mib"] == {"value": 5688.0, "source": "measured"}
    assert judge["source"] == "computed"


def test_memory_numbers_from_a_shared_point_are_marked(full_run, tmp_path):
    results, tasks_dir = full_run
    (results / "run1" / "memory" / "C1.jsonl").write_text("\n".join(mem_lines([
        mp(F16, 32768, 9096, 4096.0, shared=False), mp(F16, 65536, 13192, 8192.0, shared=True),
        mp(Q4, 32768, 6352, 1152.0, shared=False), mp(Q4, 65536, 7504, 2304.0, shared=False),
        mp(KONLY, 32768, 8000, 2624.0, shared=False), mp(KONLY, 65536, 11000, 5248.0)])) + "\n")
    s = analyze_run(results, "run1", tasks_dir, tmp_path / "out")
    fit = {(f["kv"], f["gpu_gib"], f["reserve_gib"]): f for f in s["fit_lengths"]}
    assert fit[(F16, 8, 1.0)]["shared_gpu"] is True        # one F16 point was shared
    assert fit[(Q4, 8, 1.0)]["shared_gpu"] is False
    assert fit[(KONLY, 8, 1.0)]["shared_gpu"] is None      # one point unknown, none shared
    h5 = {(r["kv"], r["scenario"], r["gpu_gib"], r["reserve_gib"]): r for r in s["h5"]}
    assert h5[(F16, "S1", 8, 1.0)]["shared_gpu"] is True and h5[(Q4, "S1", 8, 1.0)]["shared_gpu"] is False
    h6 = {(r["kv"], r["ctx"]): r for r in s["h6"]["ratios"]}
    assert h6[(Q4, 32768)]["shared_gpu"] is False          # f16 and q4 at 32768: alone
    assert h6[(Q4, 65536)]["shared_gpu"] is True           # f16 at 65536 was shared
    assert h6[(KONLY, 65536)]["shared_gpu"] is True
    judge = {j["kv"]: j for j in s["h6"]["judgement"]}
    assert judge[Q4]["ctx"] == 65536 and judge[Q4]["shared_gpu"] is True


def test_memory_reads_only_the_combo_files(full_run, tmp_path):
    results, tasks_dir = full_run
    mem = results / "run1" / "memory"
    # an aborted curve moved aside (runbook step 10) and stray files: none may be read
    (mem / "aborted-20261120T010000Z").mkdir()
    (mem / "aborted-20261120T010000Z" / "C1.jsonl").write_text(
        "\n".join(mem_lines([mp(Q8, 32768, 7000), mp(Q8, 65536, 9000)])) + "\n")
    (mem / "C1.partial.jsonl").write_text("\n".join(mem_lines([mp(Q8, 32768, 1), mp(Q8, 65536, 2)])) + "\n")
    (mem / "notes.jsonl").write_text("not json\nnot json either\n")
    (mem / "job_meta_C1.old.json").write_text("{broken")
    assert {p.kv for p in load_memory_points([results / "run1"])} == {F16, Q4}
    s = analyze_run(results, "run1", tasks_dir, tmp_path / "out")
    assert Q8 not in {f["kv"] for f in s["fit_lengths"]}
    assert not any("C1.old" in j["job"] for j in s["versions"]["jobs"])


def test_memory_kv_mismatch_condition_excluded_without_remeasure(full_run, tmp_path):
    results, tasks_dir = full_run
    # V only has ok points at two ctx sizes, but a kv_mismatch point in the same run
    assert {p.kv for p in load_memory_points([results / "run1"])} == {F16, Q4}
    s = analyze_run(results, "run1", tasks_dir, tmp_path / "out")
    assert VONLY not in {f["kv"] for f in s["fit_lengths"]}
    assert VONLY not in {r["kv"] for r in s["h6"]["ratios"]}
    assert s["memory"]["kv_mismatch"] == [{"combo": "C1", "kv": VONLY, "run_id": "run1",
                                           "evidence": ["memory point"], "replaced_by": None,
                                           "n_points_excluded": 3, "source": "measured"}]
    assert s["memory"]["ignored_remeasure"] == []


def test_memory_kv_mismatch_condition_replaced_by_remeasure_run(full_run, tmp_path):
    results, tasks_dir = full_run
    mem2 = results / "run2" / "memory"
    mem2.mkdir(parents=True)
    # the re-measure run measured V only again (and f16, which must be ignored)
    mem2.joinpath("C1.jsonl").write_text("\n".join(mem_lines([
        mp(VONLY, 32768, 6400, 2600.0), mp(VONLY, 65536, 8448, 5200.0),
        mp(F16, 32768, 1, 4096.0), mp(F16, 65536, 2, 8192.0)])) + "\n")
    pts = load_memory_points([results / "run1", results / "run2"])
    assert sorted((p.kv, p.ctx, p.peak_mib - p.idle_mib) for p in pts if p.kv == VONLY) == [
        (VONLY, 32768, 6400), (VONLY, 65536, 8448)]
    assert {(p.ctx, p.peak_mib - p.idle_mib) for p in pts
            if p.kv == F16 and p.status == "ok"} >= {(32768, 9096)}
    s = analyze_run(results, "run1", tasks_dir, tmp_path / "out", remeasure_run_ids=("run2",))
    fit = {(f["kv"], f["gpu_gib"], f["reserve_gib"]): f for f in s["fit_lengths"]}
    assert fit[(VONLY, 8, 1.0)]["slope_mib_per_token"] == pytest.approx(2048 / 32768)
    assert fit[(F16, 8, 1.0)]["ctx"] == 16384                  # f16 still from the primary run
    assert s["memory"]["kv_mismatch"][0]["replaced_by"] == "run2"
    assert s["memory"]["ignored_remeasure"] == [
        {"combo": "C1", "kv": F16, "run_id": "run2", "n_points": 2,
         "reason": "no kv_mismatch for it in the primary run", "source": "measured"}]


def test_memory_condition_known_only_from_a_status_line_is_replaced(full_run, tmp_path):
    results, tasks_dir = full_run
    files = json.loads((tasks_dir / MODEL / "manifest.json").read_text())
    # run1: K only got a kv_mismatch in phase 3; its memory curve has no K-only point at all
    with open(results / "run1" / "phase3" / "status.jsonl", "a") as f:
        f.write(json.dumps(status(KONLY, "kv_mismatch", phase=3)) + "\n")
    # run2 re-measured K only: phase 3 and its memory curve
    write_job(results / "run2", "phase3", grid(KONLY, BASIC), [status(KONLY, phase=3)],
              basic_files(files))
    mem2 = results / "run2" / "memory"
    mem2.mkdir(parents=True)
    mem2.joinpath("C1.jsonl").write_text("\n".join(mem_lines([
        mp(KONLY, 32768, 7000, 2624.0), mp(KONLY, 65536, 10072, 5248.0)])) + "\n")
    s = analyze_run(results, "run1", tasks_dir, tmp_path / "out", remeasure_run_ids=("run2",))
    fit = {(f["kv"], f["gpu_gib"], f["reserve_gib"]): f for f in s["fit_lengths"]}
    assert fit[(KONLY, 8, 1.0)]["slope_mib_per_token"] == pytest.approx(3072 / 32768)
    row = next(r for r in s["memory"]["kv_mismatch"] if r["kv"] == KONLY)
    assert (row["replaced_by"], row["n_points_excluded"], row["evidence"]) == (
        "run2", 0, ["status line"])
    assert s["memory"]["ignored_remeasure"] == []


def test_status_line_kv_mismatch_also_excludes_memory_points(full_run, tmp_path):
    results, tasks_dir = full_run
    run = results / "run1"
    with open(run / "memory" / "C1.jsonl", "a") as f:
        f.write("\n".join(mem_lines([mp(KONLY, 32768, 8000, 2624.0),
                                     mp(KONLY, 65536, 11000, 5248.0)])) + "\n")
    with open(run / "phase3" / "status.jsonl", "a") as f:
        f.write(json.dumps(status(KONLY, "kv_mismatch", phase=3)) + "\n")
    assert KONLY not in {p.kv for p in load_memory_points([run])}
    s = analyze_run(results, "run1", tasks_dir, tmp_path / "out")
    assert KONLY not in {f["kv"] for f in s["fit_lengths"]}
    row = next(r for r in s["memory"]["kv_mismatch"] if r["kv"] == KONLY)
    assert row["evidence"] == ["status line"] and row["n_points_excluded"] == 2


def test_analyze_run_reproducibility_failure_shapes_and_data(full_run, tmp_path):
    results, tasks_dir = full_run
    s = analyze_run(results, "run1", tasks_dir, tmp_path / "out")
    rep = s["reproducibility"]
    assert (rep["n"], rep["same"]) == (225, 224) and rep["rate"] == pytest.approx(224 / 225)
    assert [(c["kv"], c["n"], c["same"]) for c in rep["by_condition"]] == [(F16, 105, 105),
                                                                          (Q4, 120, 119)]
    assert s["split_invariance"] is None                  # no rerun_1gpu folder

    shapes = {(f["kv"], f["scenario"]): f for f in s["failure_shapes"]}
    k = shapes[(KONLY, "S3")]
    assert (k["n_fail"], k["n_partial"], k["partial_rate"]) == (100, 100, 1.0)
    assert k["char_rate"] == pytest.approx(31 / 32) and k["h4_description"] is True

    data = s["data"]
    assert {(c["kv"], c["n_valid"]) for c in data["conditions"]} >= {(F16, 700), (Q4, 800)}
    assert data["oom_cells"] == [{"combo": "C1", "kv": F16, "length": 129024, "shared_gpu": False,
                                  "source": "measured"}]
    assert s["versions"]["registered_commit"] == "c0ffee" and s["versions"]["flags"] == []


def test_split_invariance_rate(full_run, tmp_path):
    a = pd.DataFrame({"trial": ["t1", "t2", "t3", "t4"], "combo": ["C1"] * 4,
                      "kv": [Q4, Q4, F16, F16], "output": ["x", "y", "z", "w"]})
    b = pd.DataFrame({"trial": ["t1", "t2", "t3", "t9"], "combo": ["C1"] * 4,
                      "kv": [Q4, Q4, F16, F16], "output": ["x", "Y", "z", "w"]})
    si = split_invariance(a, b)
    assert (si["n"], si["same"]) == (3, 2) and si["rate"] == pytest.approx(2 / 3)
    assert [(r["kv"], r["n"], r["same"], r["rate"]) for r in si["by_condition"]] == [
        (F16, 1, 1, 1.0), (Q4, 2, 1, 0.5)]
    # design 12-C: q4_0-q4_0 of rep 0 again on one GPU (rerun_1gpu); two outputs differ from
    # the pair's (phase 1) outputs
    results, tasks_dir = full_run
    files = json.loads((tasks_dir / MODEL / "manifest.json").read_text())
    differ = {("S2", 2048, 1), ("S3", 98304, 4)}
    out = lambda sc, n, d, r: ("The value is unclear." if (sc, n, d) in differ
                               else WRONG[sc] if n >= 65536 else ANSWERS[sc])
    jd = write_job(results / "run1", "rerun_1gpu", grid(Q4, BASIC, reps=(0,), output=out),
                   [status(Q4, phase="rerun_1gpu")], basic_files(files))
    _set_gpus(jd, [0], [V100])
    s = analyze_run(results, "run1", tasks_dir, tmp_path / "out")
    split = s["split_invariance"]
    assert (split["n"], split["same"]) == (120, 118) and split["rate"] == pytest.approx(118 / 120)
    assert split["by_condition"] == [{"combo": "C1", "kv": Q4, "n": 120, "same": 118,
                                      "rate": pytest.approx(118 / 120), "source": "measured"}]
    assert (split["n_rerun_valid"], split["n_rerun_invalid"], split["n_rerun_reduced_ctx"]) == (
        120, 0, 0)
    assert split["exploratory"] is True and split["source"] == "measured"
    rep = s["reproducibility"]                     # the pair's own rerun only
    assert (rep["n"], rep["same"]) == (225, 224)
    assert s["versions"]["flags"] == []            # one GPU by design: not flagged
    assert "rerun_1gpu" in {j["job"] for j in s["versions"]["jobs"]}
    assert numbers_without_source(s) == []
    assert s["data"]["totals"]["n_valid"] == 700 + 800 + 800 + 1800    # phase data only


def test_h1_judged_on_s3_curves(full_run, tmp_path, capsys):
    results, tasks_dir = full_run
    s = analyze_run(results, "run1", tasks_dir, tmp_path / "out")
    assert "h1" not in s
    judged = s["h1_judged"]
    assert [(c["combo"], c["kv"], c["scenario"]) for c in judged["curves"]] == [
        ("C1", F16, "S3"), ("C1", Q4, "S3")]
    f16, q4 = judged["curves"]
    assert f16["measured"] and f16["cliff"] is False and f16["not_judged_pairs"] == [[98304, 129024]]
    assert q4["cliff"] is True
    assert (q4["from_length"], q4["to_length"], q4["length_ratio"]) == (32768, 65536, 2.0)
    assert (judged["n_curves"], judged["n_measured"], judged["n_with_cliff"]) == (2, 2, 1)
    assert judged["cliff_observed"] is True and judged["exploratory"] is False
    assert "grid" in judged["definition"]
    # the C1 curves of the core phases are counted: q4 S1, S2, S3, S3c and K only S3 of 14
    # (f16, q8, q4 x S1-S3c and K only / V only S3; the fixture's K only / V only S1, S2 and
    # K8V4 curves are not core)
    every = s["h1_all"]
    assert (every["n_curves"], every["n_with_cliff"]) == (14, 5)
    assert sorted(every["with_cliff"]) == ["C1 q4_0-f16 S3", "C1 q4_0-q4_0 S1", "C1 q4_0-q4_0 S2",
                                           "C1 q4_0-q4_0 S3", "C1 q4_0-q4_0 S3c"]
    assert every["exploratory"] is False and every["source"] == "measured"
    assert main(["analyze", "--run-id", "run1", "--results-dir", str(results),
                 "--tasks-dir", str(tasks_dir), "--out", str(tmp_path / "a")]) == 0
    printed = capsys.readouterr().out
    assert "H1 (judged on C1 S3 f16-f16 and q4_0-q4_0): cliff in 1 of 2 measured" in printed
    assert "q4_0-q4_0 32768 -> 65536" in printed
    assert "cliff in 5 of 14 C1 curves of the core phases" in printed
    sens = s["cliff_sensitivity"]
    registered = [b for b in sens["by_drop"] if b["registered"]]
    assert len(registered) == 1 and registered[0]["drop"] == 0.5
    assert (registered[0]["h1_judged_n_with_cliff"], registered[0]["h1_all_n_with_cliff"]) == (1, 5)
    assert list(s["parameters"]["cliff_sensitivity_drops"]) == [0.4, 0.5, 0.6]
    assert "cliff drop sensitivity (post hoc, descriptive; H1 is judged at 0.5)" in printed
    assert "0.5: judged 1 of 2, core 5 of 14" in printed


def test_h7_no_threshold_verdict(full_run, tmp_path):
    from memcliff import analysis

    results, tasks_dir = full_run
    assert not hasattr(analysis, "SILENT_FAILURE_LEVEL")
    s = analyze_run(results, "run1", tasks_dir, tmp_path / "out")
    assert "silent_failure_level" not in s["parameters"]
    assert all("silent_many" not in r for r in s["h7"] + s["failure_shapes"])
    [c1] = s["h7"]
    # C1 failures: q4 S1 refusals (75) and S3c refusals (50), q4 S2 and S3 other values (150),
    # K only S3 one character wrong (100)
    assert c1["n_fail"] == 375
    assert (c1["n_refusal"], c1["n_partial"], c1["n_wrong_value"]) == (125, 100, 150)
    assert c1["wrong_value_rate"] == pytest.approx(150 / 375)
    assert (c1["partial_ci_low"], c1["partial_ci_high"]) == pytest.approx(wilson(100, 375))
    assert c1["exploratory"] is True and c1["source"] == "measured"


def test_analyze_run_h3_sensitivity_and_8bit(full_run, tmp_path, capsys):
    results, tasks_dir = full_run
    s = analyze_run(results, "run1", tasks_dir, tmp_path / "out")
    sens = s["h3_sensitivity"]
    # f16 got S3 and S3c right wherever it ran (129024 out of memory): 175 quads, as H3
    assert (sens["n_quads_complete"], sens["n_quads"]) == (175, 175)
    assert (sens["b"], sens["c"]) == (0, 25)              # q4 S3 wrong, S3c right at 65536
    assert sens["direction_ok"] and sens["scale_dependent"] is False
    assert sens["registered"]["verdict"] == "supported"
    eight = s["eight_bit"]
    assert (eight["n_pairs"], eight["diff"], eight["verdict"]) == (525, 0.0, "equivalent_within_5pp")
    assert s["parameters"]["equivalence_margin"] == 0.05
    assert s["parameters"]["h6_support_below"] == 0.9
    assert numbers_without_source(s) == []
    assert main(["analyze", "--run-id", "run1", "--results-dir", str(results),
                 "--tasks-dir", str(tasks_dir), "--out", str(tmp_path / "a")]) == 0
    printed = capsys.readouterr().out
    assert "H3 sensitivity (exploratory" in printed and "scale dependent: no" in printed
    assert "8-bit (exploratory): f16-f16 - q8_0-q8_0" in printed and "equivalent_within_5pp" in printed


def test_analyze_run_every_number_has_a_source(full_run, tmp_path):
    results, tasks_dir = full_run
    s = analyze_run(results, "run1", tasks_dir, tmp_path / "out")
    assert numbers_without_source(s) == []
    on_disk = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert numbers_without_source(on_disk) == []
    assert on_disk["confirmatory"]["tests"][0]["hypothesis"] == "H2"


V100 = "Tesla V100-SXM2-16GB"


def _set_gpus(job_dir: Path, gpus, names) -> None:
    path = job_dir / "job_meta.json"
    meta = json.loads(path.read_text())
    meta.update(gpus=gpus, gpu_names=names)
    path.write_text(json.dumps(meta))


def test_versions_show_gpus_and_flag_another_gpu_setup(world):
    from memcliff.analysis import _RunSet

    results, tasks_dir, files = world
    run = results / "run1"
    # the two pairs of design 12-A, and a memory curve on one GPU (by design, not flagged)
    _set_gpus(write_job(run, "phase1", [], [], files), [0, 1], [V100, V100])
    _set_gpus(write_job(run, "phase3", [], [], basic_files(files)), [2, 3], [V100, V100])
    (run / "memory").mkdir()
    (run / "memory" / "job_meta_C1.json").write_text(json.dumps(
        {"repo": {"commit": "c0ffee", "dirty": False}, "llama_server_version": "version: b12342",
         "gpus": [0], "gpu_names": [V100]}))
    versions = _RunSet([run], tasks_dir).versions()
    jobs = {j["job"]: j for j in versions["jobs"]}
    assert (jobs["phase1"]["gpus"], jobs["phase3"]["gpus"], jobs["memory/C1"]["gpus"]) == (
        [0, 1], [2, 3], [0])
    assert jobs["phase3"]["gpu_names"] == [V100, V100]
    assert versions["flags"] == []
    assert numbers_without_source(versions) == []
    # a phase run on one GPU, or on another GPU model, is flagged (not an error)
    _set_gpus(write_job(run, "phase4", [], [], files), [0], [V100])
    _set_gpus(write_job(run, "phase5", [], [], basic_files(files)), [2, 3], ["Tesla P100", "Tesla P100"])
    [flag] = _RunSet([run], tasks_dir).versions()["flags"]
    assert "GPU" in flag and "run1/phase4" in flag and "run1/phase5" in flag and "P100" in flag
    assert "memory/C1" not in flag


def test_versions_show_the_commits_a_folder_was_written_with(world, tmp_path, capsys):
    # preregistration appendix A: a job folder resumed after a `git pull` keeps its first
    # commit in job_meta.json, and every answer record and status line carries the commit of
    # the code that wrote it (repo_commit); analysis lists them per folder and flags a folder
    # written by more than one (memory curves: their start and resumes in job_meta)
    results, tasks_dir, files = world
    run = results / "run1"
    p1 = [{**r, "repo_commit": "c0ffee0" if r["length"] < 65536 else "9c0ffee"}
          for r in grid(F16, ["S1"])]
    write_job(run, "phase1", p1, [{**status(F16), "repo_commit": "c0ffee0"},
                                  {**status(F16), "repo_commit": "9c0ffee-dirty"}], files)
    write_job(run, "phase3", [{**r, "repo_commit": "c0ffee0"} for r in grid(KONLY, ["S3"])],
              [{**status(KONLY, phase=3), "repo_commit": "c0ffee0"}], basic_files(files))
    write_job(run, "rerun", grid(F16, ["S2"], reps=(0,)), [status(F16, phase="rerun")],
              basic_files(files))                 # written before repo_commit existed
    (run / "memory").mkdir()
    (run / "memory" / "job_meta_C1.json").write_text(json.dumps(
        {"repo": {"commit": "c0ffee0" + "0" * 33, "dirty": False},
         "llama_server_version": "version: b12342", "gpus": [0], "gpu_names": [V100],
         "resumes": [{"repo": {"commit": "9c0ffee" + "0" * 33, "dirty": True}}]}))
    s = analyze_run(results, "run1", tasks_dir, tmp_path / "out")
    jobs = {j["job"]: j for j in s["versions"]["jobs"]}
    assert jobs["phase1"]["repo_commits"] == ["9c0ffee", "9c0ffee-dirty", "c0ffee0"]
    assert jobs["phase3"]["repo_commits"] == ["c0ffee0"]
    assert jobs["rerun"]["repo_commits"] == []
    assert jobs["memory/C1"]["repo_commits"] == ["9c0ffee-dirty", "c0ffee0"]
    flags = [f for f in s["versions"]["flags"] if "repo_commit" in f]
    assert len(flags) == 2
    assert "run1/phase1" in flags[0] and "9c0ffee, 9c0ffee-dirty, c0ffee0" in flags[0]
    assert "run1/memory/C1" in flags[1]
    assert numbers_without_source(s["versions"]) == []
    # analyze prints each flag as one warning line
    assert main(["analyze", "--run-id", "run1", "--results-dir", str(results),
                 "--tasks-dir", str(tasks_dir), "--out", str(tmp_path / "a")]) == 0
    err = capsys.readouterr().err.splitlines()
    assert len([x for x in err if x.startswith("warning: ") and "repo_commit" in x]) == 2


def _write_placement(run_dir: Path, gpus: str, kv: str, st: str, records) -> Path:
    """A placement-check folder (cli placement-check, design 12-B) with what that command
    writes; built so that reading it would change the analysis: other task files, a
    kv_mismatch line or another answer for a condition of the phases."""
    jd = run_dir / f"placement_C1_gpus{gpus}"
    jd.mkdir(parents=True)
    (jd / "job_meta.json").write_text(json.dumps(
        {"repo": {"commit": "elsewhere", "dirty": True}, "gpus": [0, 1], "gpu_names": ["x", "x"],
         "tasks": {"model_id": MODEL, "files": {"S1.jsonl": "0" * 64}}}))
    (jd / "status.jsonl").write_text(json.dumps(status(kv, st, phase="placement")) + "\n")
    with open(jd / f"answers_C1_{kv}.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    (jd / "placement.json").write_text('{"ok": false}\n')
    (jd / ".lock").write_text("")
    return jd


def _summary_without_time(s: dict) -> dict:
    return {k: v for k, v in s.items() if k != "created"}


def test_analysis_ignores_placement_folder(full_run, tmp_path):
    results, tasks_dir = full_run
    before = analyze_run(results, "run1", tasks_dir, tmp_path / "a")
    _write_placement(results / "run1", "0-1", F16, "kv_mismatch",
                     [rec(F16, "S1", 129024, 2, 0, WRONG["S1"])])
    _write_placement(results / "run1", "2-3", Q4, "ok", grid(Q4, BASIC))
    after = analyze_run(results, "run1", tasks_dir, tmp_path / "b")
    assert _summary_without_time(after) == _summary_without_time(before)
    assert all(not j["job"].startswith("placement") for j in after["versions"]["jobs"])
    # nor is a placement folder a re-measure of a kv_mismatch (combo, kv, job folder) unit
    with open(results / "run1" / "phase1" / "status.jsonl", "a") as f:
        f.write(json.dumps(status(Q8, "kv_mismatch")) + "\n")
    _write_placement(results / "run2", "0-1", Q8, "ok", grid(Q8, BASIC + ("S3c",)))
    s = analyze_run(results, "run1", tasks_dir, tmp_path / "c", remeasure_run_ids=("run2",))
    [row] = s["data"]["kv_mismatch"]
    assert (row["kv"], row["job"], row["replaced_by"]) == (Q8, "phase1", None)
    assert s["data"]["ignored_remeasure"] == []


def test_analysis_skips_a_job_folder_holding_only_its_lock(full_run, tmp_path):
    # cli takes <job>/.lock before anything else; a command refused or stopped before the
    # folder's first start (e.g. task files missing) leaves the folder with only that file
    results, tasks_dir = full_run
    before = analyze_run(results, "run1", tasks_dir, tmp_path / "a")
    (results / "run1" / "phase1" / ".lock").write_text("")
    (results / "run1" / "phase5").mkdir()
    (results / "run1" / "phase5" / ".lock").write_text("")
    after = analyze_run(results, "run1", tasks_dir, tmp_path / "b")
    assert _summary_without_time(after) == _summary_without_time(before)
    # a folder with results but without job_meta.json is still an error
    (results / "run1" / "phase5" / "status.jsonl").write_text(json.dumps(status(F16, phase=5)) + "\n")
    with pytest.raises(AnalysisError, match="job_meta.json"):
        analyze_run(results, "run1", tasks_dir, tmp_path / "c")


def test_analyze_run_writes_tables(full_run, tmp_path):
    results, tasks_dir = full_run
    analyze_run(results, "run1", tasks_dir, tmp_path / "out")
    with open(tmp_path / "out" / "success_by_length.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    oom_rows = [r for r in rows if r["oom"] == "True"]
    assert {(r["kv"], r["scenario"], r["length"]) for r in oom_rows} == {
        (F16, sc, "129024") for sc in BASIC + ("S3c",)}
    q4 = next(r for r in rows if (r["kv"], r["scenario"], r["length"]) == (Q4, "S1", "65536"))
    assert (q4["k"], q4["n"]) == ("0", "25")
    f16 = next(r for r in rows if (r["kv"], r["scenario"], r["length"]) == (F16, "S1", "2048"))
    assert f16["n_reduced_ctx"] == "0"
    # descriptive worst depth per length (no registered threshold: read with the depth map)
    assert (f16["worst_depth_idx"], f16["worst_depth_rate"]) == ("0", "1.0")
    assert all(r["worst_depth_idx"] == "" for r in oom_rows)
    with open(tmp_path / "out" / "success_by_depth.csv", newline="") as f:
        depth_rows = list(csv.DictReader(f))
    assert all(r["n"] == "5" for r in depth_rows)
    assert (tmp_path / "out" / "failure_shapes.csv").exists()
    assert (tmp_path / "out" / "answer_confidence.csv").exists()


def test_analyze_run_with_remeasure_run(full_run, tmp_path):
    results, tasks_dir = full_run
    files = json.loads((tasks_dir / MODEL / "manifest.json").read_text())
    # mark K only as a kv_mismatch in run1 and re-measure it (all correct) in run2
    with open(results / "run1" / "phase3" / "status.jsonl", "a") as f:
        f.write(json.dumps(status(KONLY, "kv_mismatch", phase=3)) + "\n")
    write_job(results / "run2", "phase3", grid(KONLY, BASIC), [status(KONLY, phase=3)],
              basic_files(files))
    s = analyze_run(results, "run1", tasks_dir, tmp_path / "out", remeasure_run_ids=("run2",))
    h4 = next(t for t in s["confirmatory"]["tests"] if t["hypothesis"] == "H4")
    assert (h4["b"], h4["c"]) == (0, 0) and not h4["supported"]
    assert s["data"]["kv_mismatch"][0]["replaced_by"] == "run2"
    assert s["remeasure_run_ids"] == ["run2"]
    assert numbers_without_source(s) == []           # also covers the kv_mismatch rows


def test_cli_analyze_writes_to_default_folder(full_run, monkeypatch, capsys):
    results, tasks_dir = full_run
    monkeypatch.chdir(results.parent)
    assert main(["analyze", "--run-id", "run1", "--results-dir", str(results),
                 "--tasks-dir", str(tasks_dir)]) == 0
    out = results.parent / "analysis" / "run1"
    assert (out / "summary.json").exists() and (out / "success_by_length.csv").exists()
    printed = capsys.readouterr().out
    assert "H2" in printed and "supported" in printed


def test_cli_analyze_reports_inconsistent_tasks(world, monkeypatch, capsys, tmp_path):
    results, tasks_dir, files = world
    write_job(results / "run1", "phase1", grid(F16, ["S1"]), [status(F16)],
              {**files, "S1.jsonl": "0" * 64})
    assert main(["analyze", "--run-id", "run1", "--results-dir", str(results),
                 "--tasks-dir", str(tasks_dir), "--out", str(tmp_path / "a")]) == 2
    assert "S1.jsonl" in capsys.readouterr().err


def test_cli_analyze_missing_run(tmp_path, capsys):
    assert main(["analyze", "--run-id", "nope", "--results-dir", str(tmp_path),
                 "--tasks-dir", str(tmp_path), "--out", str(tmp_path / "a")]) == 2
    assert "nope" in capsys.readouterr().err
