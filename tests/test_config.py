from memcliff.config import (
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


def test_phase_order_matches_design():
    assert [(p.number, p.combo_id) for p in PHASES] == [(1,"C1"),(2,"C1"),(3,"C1"),(4,"C3"),(5,"C2")]
    assert PHASES[0].scenarios == (Scenario.S1, Scenario.S2, Scenario.S3, Scenario.S3C)
    assert [kv.label for kv in PHASES[1].kvs] == ["q4_0-f16", "f16-q4_0", "q8_0-q4_0"]
    assert PHASES[2].scenarios == (Scenario.S6,)


def test_phase_6_removed():
    # design 12-C: S4 (look-alikes) is no longer run; its task code stays
    assert [p.number for p in PHASES] == [1, 2, 3, 4, 5]
    assert all(Scenario.S4 not in p.scenarios for p in PHASES)


def test_grid_constants():
    assert LENGTHS == (2048, 4096, 8192, 16384, 32768, 65536, 98304, 129024)
    assert DEPTHS == (0.0, 0.25, 0.5, 0.75, 1.0) and REPS == 5 and CTX_SIZE == 131072


def test_trial_count_phase1():
    p = PHASES[0]
    assert len(p.kvs) * len(p.scenarios) * len(LENGTHS) * len(DEPTHS) * REPS == 2400


def test_trial_key_is_stable():
    assert trial_key("C1", "q4_0-f16", Scenario.S3, 8192, 2, 4) == "C1|q4_0-f16|S3|8192|2|4"


def test_ctx_ladder():
    assert ctx_ladder()[:3] == (131072, 100352, 67584)
    assert lengths_for_ctx(100352)[-1] == 98304 and 129024 not in lengths_for_ctx(100352)
