from memcliff.config import (
    CORE_PHASES,
    CTX_SIZE,
    DEPTHS,
    LENGTHS,
    PHASES,
    REPS,
    Scenario,
    ctx_ladder,
    lengths_for_ctx,
    trial_key,
)

S1, S2, S3, S3C, S6 = Scenario.S1, Scenario.S2, Scenario.S3, Scenario.S3C, Scenario.S6


def _rows():
    return [(p.number, p.combo_id, [kv.label for kv in p.kvs], p.scenarios) for p in PHASES]


def test_phases_follow_12d_priority():
    # design 12-D (user decision 2026-11-17): the core phases 1-3 first, split over the two
    # pairs (A: 1, the confirmatory f16-f16 and q4_0-q4_0; B: 2, then 3), then the optional
    # tiers 4-9 in this fixed order as time allows
    assert _rows() == [
        (1, "C1", ["f16-f16", "q4_0-q4_0"], (S1, S2, S3, S3C)),
        (2, "C1", ["q8_0-q8_0"], (S1, S2, S3, S3C)),
        (3, "C1", ["q4_0-f16", "f16-q4_0"], (S3,)),
        (4, "C3", ["f16-f16", "q4_0-q4_0"], (S3,)),
        (5, "C1", ["f16-f16", "q4_0-q4_0"], (S6,)),
        (6, "C2", ["f16-f16", "q4_0-q4_0"], (S3,)),
        (7, "C1", ["q8_0-q4_0"], (S3,)),
        (8, "C1", ["q4_0-f16", "f16-q4_0"], (S1, S2)),
        (9, "C3", ["f16-f16", "q4_0-q4_0"], (S1, S2)),
    ]
    # 12-D does not run: S4 (12-C), 8-bit KV of C2 and C3, S1/S2 of C2
    assert all(Scenario.S4 not in p.scenarios for p in PHASES)
    assert all(kv.label != "q8_0-q8_0" for p in PHASES if p.combo_id != "C1" for kv in p.kvs)
    assert {sc for p in PHASES if p.combo_id == "C2" for sc in p.scenarios} == {S3}


def test_core_phases():
    # the confirmatory tests (H2, H3: phase 1; H4: phase 3), H1 and the 8-bit rule (phase 1
    # against phase 2) use only these
    assert CORE_PHASES == (1, 2, 3)
    core = {(p.combo_id, kv.label, sc) for p in PHASES if p.number in CORE_PHASES
            for kv in p.kvs for sc in p.scenarios}
    for kv in ("f16-f16", "q4_0-q4_0", "q8_0-q8_0"):
        assert {("C1", kv, sc) for sc in (S1, S2, S3, S3C)} <= core      # H1, H2, 8-bit
    assert {("C1", kv, sc) for kv in ("f16-f16", "q4_0-q4_0") for sc in (S3, S3C)} <= core  # H3
    assert {("C1", "q4_0-f16", S3), ("C1", "f16-q4_0", S3)} <= core     # H4
    # H2 and H3 pair trials of one phase (one pair of GPUs)
    assert {kv.label for kv in PHASES[0].kvs} == {"f16-f16", "q4_0-q4_0"}


def test_trial_counts():
    def trials(p):
        return len(p.kvs) * len(p.scenarios) * len(LENGTHS) * len(DEPTHS) * REPS
    assert [trials(p) for p in PHASES] == [1600, 800, 400, 400, 400, 400, 200, 800, 800]
    assert sum(trials(p) for p in PHASES if p.number in CORE_PHASES) == 2800
    assert sum(trials(p) for p in PHASES) == 5800


def test_grid_constants():
    assert LENGTHS == (2048, 4096, 8192, 16384, 32768, 65536, 98304, 129024)
    assert DEPTHS == (0.0, 0.25, 0.5, 0.75, 1.0) and REPS == 5 and CTX_SIZE == 131072


def test_trial_key_is_stable():
    assert trial_key("C1", "q4_0-f16", Scenario.S3, 8192, 2, 4) == "C1|q4_0-f16|S3|8192|2|4"


def test_ctx_ladder():
    assert ctx_ladder()[:3] == (131072, 100352, 67584)
    assert lengths_for_ctx(100352)[-1] == 98304 and 129024 not in lengths_for_ctx(100352)
