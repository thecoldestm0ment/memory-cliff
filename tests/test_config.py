from memcliff.config import (
    CORE_PHASES,
    CTX_SIZE,
    DEFAULT_TASKS_DIR,
    DEPTHS,
    LENGTHS,
    PHASES,
    POSTHOC_PHASES,
    REGISTERED_PHASES,
    REGISTERED_RUN_ID,
    REPLICATION_DOC_SHIFT,
    REPLICATION_PHASES,
    REPLICATION_SEED,
    REPLICATION_TASKS_DIR,
    REPS,
    ROTATION_OFF_PHASES,
    ROTATION_OFF_VAR,
    SEED,
    Scenario,
    ctx_ladder,
    lengths_for_ctx,
    trial_key,
)

S1, S2, S3, S3C, S6 = Scenario.S1, Scenario.S2, Scenario.S3, Scenario.S3C, Scenario.S6
S7 = Scenario.S7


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
        # post-hoc exploration after run1 (docs/posthoc_plan.md)
        (10, "C3", ["q8_0-q8_0"], (S1,)),
        (11, "C3", ["q4_0-f16", "f16-q4_0"], (S1,)),
        (12, "C3", ["f16-f16", "q4_0-q4_0"], (S1,)),
        (13, "C1", ["q4_0-q4_0"], (S1, S2, S3, S3C)),
        (14, "C3", ["q4_0-q4_0"], (S1,)),
        (15, "C1", ["f16-f16", "q4_0-q4_0"], (S7,)),
        (16, "C3", ["f16-f16", "q4_0-q4_0"], (S7,)),
    ]
    # 12-D does not run: S4 (12-C), 8-bit KV of C2 and C3, S1/S2 of C2
    assert all(Scenario.S4 not in p.scenarios for p in PHASES)
    # q8_0-q8_0 outside C1 only in post-hoc phases
    assert all(kv.label != "q8_0-q8_0" for p in PHASES if p.combo_id != "C1"
               and p.number not in POSTHOC_PHASES for kv in p.kvs)
    assert {sc for p in PHASES if p.combo_id == "C2" for sc in p.scenarios} == {S3}
    # S7 (multi-key) is post-hoc only: phases 15 and 16
    assert [p.number for p in PHASES if S7 in p.scenarios] == [15, 16]
    assert all(S7 not in p.scenarios for p in PHASES if p.number in REGISTERED_PHASES)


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
    registered = [p for p in PHASES if p.number in REGISTERED_PHASES]
    posthoc = [p for p in PHASES if p.number in POSTHOC_PHASES]
    assert [trials(p) for p in registered] == [1600, 800, 400, 400, 400, 400, 200, 800, 800]
    assert sum(trials(p) for p in PHASES if p.number in CORE_PHASES) == 2800
    assert sum(trials(p) for p in registered) == 5800
    assert [trials(p) for p in posthoc] == [200, 400, 400, 800, 200, 400, 400]
    assert sum(trials(p) for p in posthoc) == 2800
    # S7: 8 lengths x 5 depths x 5 reps = 200 tasks per model, under 2 KV conditions
    assert {p.number: trials(p) // len(p.kvs) for p in posthoc if S7 in p.scenarios} == {
        15: 200, 16: 200}


def test_registered_and_posthoc_phases_split_the_table():
    numbers = [p.number for p in PHASES]
    assert REGISTERED_PHASES == tuple(range(1, 10)) and POSTHOC_PHASES == tuple(range(10, 17))
    assert not set(REGISTERED_PHASES) & set(POSTHOC_PHASES)
    assert sorted(REGISTERED_PHASES + POSTHOC_PHASES) == sorted(numbers)
    assert set(ROTATION_OFF_PHASES) <= set(POSTHOC_PHASES) and ROTATION_OFF_PHASES == (13, 14)
    assert REGISTERED_RUN_ID == "run1" and ROTATION_OFF_VAR == "LLAMA_ATTN_ROT_DISABLE"
    # the replication task set (docs/posthoc_plan.md): post-hoc phase 12 only
    assert REPLICATION_PHASES == (12,) and set(REPLICATION_PHASES) <= set(POSTHOC_PHASES)
    assert (REPLICATION_SEED, REPLICATION_DOC_SHIFT) == (20261209, 1) and REPLICATION_SEED != SEED
    assert (DEFAULT_TASKS_DIR, REPLICATION_TASKS_DIR) == ("tasks", "tasks_rep2")


def test_grid_constants():
    assert LENGTHS == (2048, 4096, 8192, 16384, 32768, 65536, 98304, 129024)
    assert DEPTHS == (0.0, 0.25, 0.5, 0.75, 1.0) and REPS == 5 and CTX_SIZE == 131072


def test_trial_key_is_stable():
    assert trial_key("C1", "q4_0-f16", Scenario.S3, 8192, 2, 4) == "C1|q4_0-f16|S3|8192|2|4"


def test_ctx_ladder():
    assert ctx_ladder()[:3] == (131072, 100352, 67584)
    assert lengths_for_ctx(100352)[-1] == 98304 and 129024 not in lengths_for_ctx(100352)
