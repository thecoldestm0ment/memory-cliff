import re
from pathlib import Path

from memcliff.config import (
    COMBOS,
    CORE_PHASES,
    CTX_HEADROOM,
    CTX_SIZE,
    DEFAULT_TASKS_DIR,
    DEPTHS,
    F16_Q4_KVS,
    K8V4_KVS,
    LENGTHS,
    N_PREDICT,
    PHASES,
    POSTHOC_BATCH12_PHASES,
    POSTHOC_PHASES,
    QWEN_CTX,
    QWEN_LENGTHS,
    REGISTERED_PHASES,
    REGISTERED_RUN_ID,
    REPLICATION_DOC_SHIFT,
    REPLICATION_PHASES,
    REPLICATION_SEED,
    REPLICATION_SETS,
    REPLICATION_TASKS_DIR,
    REPS,
    ROTATION_OFF_PHASES,
    ROTATION_OFF_VAR,
    S8_N_PREDICT,
    SEED,
    Phase,
    Scenario,
    ctx_ladder,
    lengths_for_ctx,
    n_predict_for,
    trial_key,
)

S1, S2, S3, S3C, S6 = Scenario.S1, Scenario.S2, Scenario.S3, Scenario.S3C, Scenario.S6
S7, S7H, S8 = Scenario.S7, Scenario.S7H, Scenario.S8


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
        # post-hoc batch 3 (docs/posthoc_plan.md, 3차 사후 탐색): new models C4 and C5
        # (run_post3), Gemma 12B S1 on two more replication task sets (run_rep3, run_rep4)
        (17, "C4", ["f16-f16", "q4_0-q4_0"], (S1, S7)),
        (18, "C5", ["f16-f16", "q4_0-q4_0"], (S1, S7)),
        (19, "C3", ["f16-f16", "q4_0-q4_0"], (S1,)),
        (20, "C3", ["f16-f16", "q4_0-q4_0"], (S1,)),
        # post-hoc batch 4 (docs/posthoc_plan.md, 4차 사후 탐색): S7h on Gemma 12B and
        # Llama 3.2 3B (run_post4)
        (21, "C3", ["f16-f16", "q4_0-q4_0"], (S7H,)),
        (22, "C5", ["f16-f16", "q4_0-q4_0"], (S7H,)),
        # and the positive control Qwen2.5-7B (C6) on S2 and S7 at QWEN_LENGTHS: rotation on
        # with K only and V only (run_post4), q4_0-q4_0 with rotation off (run_rot4)
        (23, "C6", ["f16-f16", "q4_0-q4_0", "q4_0-f16", "f16-q4_0"], (S2, S7)),
        (24, "C6", ["q4_0-q4_0"], (S2, S7)),
        # post-hoc batch 5 (docs/posthoc_plan.md, 5차 사후 탐색, run_post5, rotation on): the
        # real OpenSSH log S6 on Gemma 12B, the real Sysmon log S8 on Gemma 12B and Llama 8B
        (25, "C3", ["f16-f16", "q4_0-q4_0"], (S6,)),
        (26, "C3", ["f16-f16", "q4_0-q4_0"], (S8,)),
        (27, "C1", ["f16-f16", "q4_0-q4_0"], (S8,)),
        # post-hoc batch 6 (docs/posthoc_plan.md, 6차 사후 탐색, run_post6, rotation on): K8V4
        # on Gemma 12B for batch 5's S8 and S6 (their f16-f16 and q4_0-q4_0 are batch 5's)
        (28, "C3", ["q8_0-q4_0"], (S8,)),
        (29, "C3", ["q8_0-q4_0"], (S6,)),
    ]
    # 12-D does not run: S4 (12-C), 8-bit KV of C2 and C3, S1/S2 of C2
    assert all(Scenario.S4 not in p.scenarios for p in PHASES)
    # q8_0-q8_0 outside C1 only in post-hoc phases
    assert all(kv.label != "q8_0-q8_0" for p in PHASES if p.combo_id != "C1"
               and p.number not in POSTHOC_PHASES for kv in p.kvs)
    assert {sc for p in PHASES if p.combo_id == "C2" for sc in p.scenarios} == {S3}
    # S7 (multi-key) is post-hoc only: phases 15 and 16, 17 and 18 of batch 3, 23 and 24 of
    # batch 4; S7h (its hash-value form) phases 21 and 22 of batch 4
    assert [p.number for p in PHASES if S7 in p.scenarios] == [15, 16, 17, 18, 23, 24]
    assert [p.number for p in PHASES if S7H in p.scenarios] == [21, 22]
    assert all(not {S7, S7H} & set(p.scenarios) for p in PHASES
               if p.number in REGISTERED_PHASES)
    assert Scenario.S7H.value == "S7h"
    # S8 (real Sysmon log hash) is batches 5 and 6 only: 26 on C3, 27 on C1, 28 on C3 (K8V4);
    # S6 on Gemma 12B: 25 and 29 (K8V4)
    assert [p.number for p in PHASES if S8 in p.scenarios] == [26, 27, 28]
    assert [p.number for p in PHASES if S6 in p.scenarios] == [5, 25, 29]
    for n in (25, 26, 27, 28, 29):
        assert n in POSTHOC_PHASES and n not in ROTATION_OFF_PHASES
    # C4 and C5 have post-hoc phases only (batch 3, and C5's S7h of batch 4), with the KV
    # conditions of phase 1
    for combo, numbers in (("C4", [17]), ("C5", [18, 22])):
        mine = [p for p in PHASES if p.combo_id == combo]
        assert [p.number for p in mine] == numbers
        assert all(p.number in POSTHOC_PHASES and p.kvs == F16_Q4_KVS for p in mine)
    # C6 (batch 4) post-hoc only: 23 with rotation on, 24 with rotation off
    assert [p.number for p in PHASES if p.combo_id == "C6"] == [23, 24]
    assert 23 not in ROTATION_OFF_PHASES and 24 in ROTATION_OFF_PHASES


def test_phase_lengths():
    # Phase.lengths: the document lengths of a phase's grid, LENGTHS unless given. Qwen2.5-7B's
    # default context is 32,768 tokens, so C6's phases 23 and 24 run 2K-16K only
    # (docs/posthoc_plan.md, 4차 사후 탐색: 새 모델); every other phase all eight lengths
    assert Phase(99, "C1", F16_Q4_KVS, (S1,)).lengths == LENGTHS
    assert QWEN_LENGTHS == (2048, 4096, 8192, 16384) and set(QWEN_LENGTHS) < set(LENGTHS)
    assert {p.number: p.lengths for p in PHASES if p.lengths != LENGTHS} == {
        23: QWEN_LENGTHS, 24: QWEN_LENGTHS}


def test_phases_fit_their_combos_server_ctx():
    # Combo.ctx: the server ctx of a combo's conditions. CTX_SIZE but for C6, which runs at
    # Qwen2.5-7B's training context (llama.cpp caps a larger server ctx to it)
    assert QWEN_CTX == 32768
    assert {c: v.ctx for c, v in COMBOS.items()} == {
        "C1": CTX_SIZE, "C2": CTX_SIZE, "C3": CTX_SIZE, "C4": CTX_SIZE, "C5": CTX_SIZE,
        "C6": QWEN_CTX}
    # every phase's longest document and the headroom fit its combo's server ctx
    for p in PHASES:
        assert max(p.lengths) + CTX_HEADROOM <= COMBOS[p.combo_id].ctx, p.number
    # 16K documents fit Qwen's ctx, 32K ones would not
    assert 16384 + CTX_HEADROOM <= QWEN_CTX < 32768 + CTX_HEADROOM
    # as docs/posthoc_plan.md says (4차 사후 탐색, 새 모델: changed before the runs)
    plan = Path(__file__).resolve().parent.parent / "docs" / "posthoc_plan.md"
    assert (f"서버 최대 길이는 학습 문맥과 같은 {QWEN_CTX:,}이다 (실행 전 수정, 2026-11-23"
            in plan.read_text(encoding="utf-8"))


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
        return len(p.kvs) * len(p.scenarios) * len(p.lengths) * len(DEPTHS) * REPS
    registered = [p for p in PHASES if p.number in REGISTERED_PHASES]
    posthoc = [p for p in PHASES if p.number in POSTHOC_PHASES]
    assert [trials(p) for p in registered] == [1600, 800, 400, 400, 400, 400, 200, 800, 800]
    assert sum(trials(p) for p in PHASES if p.number in CORE_PHASES) == 2800
    assert sum(trials(p) for p in registered) == 5800
    assert [trials(p) for p in posthoc] == [200, 400, 400, 800, 200, 400, 400,
                                            800, 800, 400, 400, 400, 400, 800, 200,
                                            400, 400, 400, 200, 200]
    assert sum(trials(p) for p in posthoc if p.number in POSTHOC_BATCH12_PHASES) == 2800
    assert {p.number: trials(p) for p in posthoc if p.number not in POSTHOC_BATCH12_PHASES} == {
        17: 800, 18: 800, 19: 400, 20: 400, 21: 400, 22: 400, 23: 800, 24: 200,
        25: 400, 26: 400, 27: 400, 28: 200, 29: 200}
    assert sum(trials(p) for p in posthoc) == 8600
    # batch 5: 8 lengths x 5 depths x 5 reps = 200 tasks of one scenario, under 2 KV conditions
    assert {p.number: (len(p.kvs), trials(p) // len(p.kvs) // len(p.scenarios))
            for p in posthoc if p.number in (25, 26, 27)} == {
        25: (2, 200), 26: (2, 200), 27: (2, 200)}
    # batch 6 (6차 실험: 시도 수는 단계마다 200개): the same 200 tasks under 1 KV condition
    assert {p.number: (len(p.kvs), trials(p) // len(p.kvs) // len(p.scenarios))
            for p in posthoc if p.number >= 28} == {28: (1, 200), 29: (1, 200)}
    # S7 and S7h: 8 lengths x 5 depths x 5 reps = 200 tasks per model, under 2 KV conditions
    # (17, 18: and as many S1 tasks); C6 (23, 24): 4 lengths x 5 x 5 = 100 S7 tasks and as
    # many S2 tasks, 200 per KV condition
    assert {p.number: trials(p) // len(p.kvs) // len(p.scenarios) for p in posthoc
            if {S7, S7H} & set(p.scenarios)} == {15: 200, 16: 200, 17: 200, 18: 200,
                                                  21: 200, 22: 200, 23: 100, 24: 100}


def test_registered_and_posthoc_phases_split_the_table():
    numbers = [p.number for p in PHASES]
    assert REGISTERED_PHASES == tuple(range(1, 10)) and POSTHOC_PHASES == tuple(range(10, 30))
    # batches 1-2 (the verifier's test data) apart from batch 3 (17-20), batch 4 (21-24),
    # batch 5 (25-27) and batch 6 (28-29)
    assert POSTHOC_BATCH12_PHASES == tuple(range(10, 17))
    assert POSTHOC_PHASES == POSTHOC_BATCH12_PHASES + (17, 18, 19, 20, 21, 22, 23, 24,
                                                       25, 26, 27, 28, 29)
    assert not set(REGISTERED_PHASES) & set(POSTHOC_PHASES)
    assert sorted(REGISTERED_PHASES + POSTHOC_PHASES) == sorted(numbers)
    # rotation off: 13, 14 (post-hoc 3, run_rot) and 24 (batch 4, run_rot4)
    assert set(ROTATION_OFF_PHASES) <= set(POSTHOC_PHASES) and ROTATION_OFF_PHASES == (13, 14, 24)
    assert REGISTERED_RUN_ID == "run1" and ROTATION_OFF_VAR == "LLAMA_ATTN_ROT_DISABLE"
    # the first replication task set (docs/posthoc_plan.md, post-hoc 4): phase 12 only
    assert REPLICATION_PHASES == (12,) and set(REPLICATION_PHASES) <= set(POSTHOC_PHASES)
    assert (REPLICATION_SEED, REPLICATION_DOC_SHIFT) == (20261209, 1) and REPLICATION_SEED != SEED
    assert (DEFAULT_TASKS_DIR, REPLICATION_TASKS_DIR) == ("tasks", "tasks_rep2")


def test_replication_sets():
    # phase -> (task folder, seed, doc_shift): tasks_rep2 of post-hoc 4 and the two sets of
    # batch 3 (docs/posthoc_plan.md, 3차 사후 탐색)
    assert REPLICATION_SETS == {12: ("tasks_rep2", 20261209, 1),
                                19: ("tasks_rep3", 20261210, 2),
                                20: ("tasks_rep4", 20261211, 3)}
    # the names of the first set are its entry
    assert {n: REPLICATION_SETS[n] for n in REPLICATION_PHASES} == {
        12: (REPLICATION_TASKS_DIR, REPLICATION_SEED, REPLICATION_DOC_SHIFT)}
    # each a different set, none the default one (SEED, doc_shift 0, DEFAULT_TASKS_DIR)
    for i in range(3):
        values = [s[i] for s in REPLICATION_SETS.values()]
        assert len(set(values)) == 3
        assert (DEFAULT_TASKS_DIR, SEED, 0)[i] not in values
    # all post-hoc phases of Gemma 12B (C3) x f16-f16, q4_0-q4_0 x S1, rotation on
    phases = {p.number: p for p in PHASES}
    for n in REPLICATION_SETS:
        assert n in POSTHOC_PHASES and n not in ROTATION_OFF_PHASES
        assert (phases[n].combo_id, phases[n].kvs, phases[n].scenarios) == (
            "C3", F16_Q4_KVS, (S1,))


def test_combos():
    assert {c: (v.id, v.model.id, v.model.gguf_file, v.model.family)
            for c, v in COMBOS.items()} == {
        "C1": ("C1", "llama31-8b-q4km", "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf", "llama"),
        "C2": ("C2", "llama31-8b-q8", "Meta-Llama-3.1-8B-Instruct-Q8_0.gguf", "llama"),
        "C3": ("C3", "gemma3-12b-q4km", "gemma-3-12b-it-Q4_K_M.gguf", "gemma"),
        # post-hoc batch 3: Gemma 3 4B IT, Llama 3.2 3B Instruct (both Q4_K_M)
        "C4": ("C4", "gemma3-4b-q4km", "gemma-3-4b-it-Q4_K_M.gguf", "gemma"),
        "C5": ("C5", "llama32-3b-q4km", "Llama-3.2-3B-Instruct-Q4_K_M.gguf", "llama"),
        # post-hoc batch 4: Qwen2.5-7B-Instruct Q4_K_M, the positive control
        "C6": ("C6", "qwen25-7b-q4km", "Qwen2.5-7B-Instruct-Q4_K_M.gguf", "qwen"),
    }
    # C4, C5 and C6 run in no registered phase
    assert not {p.combo_id for p in PHASES if p.number in REGISTERED_PHASES} & {"C4", "C5", "C6"}


def test_grid_constants():
    assert LENGTHS == (2048, 4096, 8192, 16384, 32768, 65536, 98304, 129024)
    assert DEPTHS == (0.0, 0.25, 0.5, 0.75, 1.0) and REPS == 5 and CTX_SIZE == 131072


def test_n_predict_per_scenario():
    # docs/posthoc_plan.md (5차, 답 길이): S8 alone gets 160 tokens for its 64-digit SHA256;
    # every other scenario (S6 of phase 25 included) keeps N_PREDICT 64
    assert (N_PREDICT, S8_N_PREDICT) == (64, 160)
    assert {sc: n_predict_for(sc) for sc in Scenario} == {
        sc: (160 if sc == S8 else 64) for sc in Scenario}
    assert n_predict_for("S8") == 160 and n_predict_for("S6") == n_predict_for("S7h") == 64
    # the longest prompt plus the S8 answer fits the server ctx
    assert max(LENGTHS) + S8_N_PREDICT < CTX_SIZE
    assert S8_N_PREDICT <= CTX_HEADROOM


def test_batch_6_phases_are_the_plan_table():
    # docs/posthoc_plan.md, 6차 사후 탐색 (2026-11-26), "실험": K8V4 (q8_0-q4_0) on Gemma 12B
    # for batch 5's two real-log tasks, all eight lengths, run_post6, rotation on
    plan = (Path(__file__).resolve().parent.parent / "docs" / "posthoc_plan.md").read_text(
        encoding="utf-8")
    section = plan.split("\n## 6차 사후 탐색 (2026-11-26)", 1)[1].split("\n## ", 1)[0]
    table = section.split("\n### 실험", 1)[1].split("\n### ", 1)[0]
    rows = [[c.strip() for c in line.strip("|").split("|")]
            for line in table.splitlines() if re.match(r"\| \d", line)]
    expected = [(int(n), re.search(r"\((C\d)\)", model).group(1), kv, sc, run_id.strip("`"))
                for n, model, kv, sc, _, run_id in rows]
    assert expected == [(28, "C3", "q8_0-q4_0", "S8", "run_post6"),
                        (29, "C3", "q8_0-q4_0", "S6", "run_post6")]
    phases = {p.number: p for p in PHASES}
    for n, combo, kv, sc, _ in expected:
        p = phases[n]
        assert (p.combo_id, [k.label for k in p.kvs], [s.value for s in p.scenarios]) == (
            combo, [kv], [sc])
        assert p.kvs == K8V4_KVS and p.lengths == LENGTHS
        # rotation on, the default task set (batch 5's task files)
        assert n in POSTHOC_PHASES and n not in ROTATION_OFF_PHASES and n not in REPLICATION_SETS
    assert "2K~129K (8)" in table and "회전 켬. 시도 수는 단계마다 200개" in section
    # K8V4 was phase 7's (C1, S3) and now 28-29's only
    assert [p.number for p in PHASES if p.kvs == K8V4_KVS] == [7, 28, 29]
    # the generation caps of batch 5 (6차 실험: S8 160, S6 64)
    assert "생성 상한도 5차와 같다(S8 160, S6 64)" in section
    assert [n_predict_for(phases[n].scenarios[0]) for n in (28, 29)] == [S8_N_PREDICT, N_PREDICT]


def test_trial_key_is_stable():
    assert trial_key("C1", "q4_0-f16", Scenario.S3, 8192, 2, 4) == "C1|q4_0-f16|S3|8192|2|4"


def test_ctx_ladder():
    assert ctx_ladder()[:3] == (131072, 100352, 67584)
    assert lengths_for_ctx(100352)[-1] == 98304 and 129024 not in lengths_for_ctx(100352)
