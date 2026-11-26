"""Condition matrix, experiment constants and run phases."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Scenario(str, Enum):
    S1 = "S1"    # sentence
    S2 = "S2"    # 7-digit number
    S3 = "S3"    # 32-char lowercase hex hash
    S3C = "S3c"  # length-matched phrase (control for S3)
    S4 = "S4"    # look-alike distractors (no phase runs it since design 12-C; tasks code kept)
    S6 = "S6"    # log document
    S7 = "S7"    # multi-key: the S2 needle among 7 distractors of its format (post-hoc 5)
    S7H = "S7h"  # S7 with 32-char lowercase hex values (post-hoc batch 4)
    S8 = "S8"    # the SHA256 of a process record in a real Sysmon log (post-hoc batch 5)


@dataclass(frozen=True)
class KVSpec:
    k: str
    v: str

    @property
    def label(self) -> str:
        return f"{self.k}-{self.v}"


@dataclass(frozen=True)
class ModelSpec:
    id: str
    gguf_file: str
    family: str


# Grid
LENGTHS = (2048, 4096, 8192, 16384, 32768, 65536, 98304, 129024)
DEPTHS = (0.0, 0.25, 0.5, 0.75, 1.0)
REPS = 5
CTX_SIZE = 131072
CTX_HEADROOM = 2048  # server ctx must exceed document length by this much
# Qwen2.5-7B (C6, post-hoc batch 4): its training context is 32,768 tokens, and llama.cpp caps
# a larger server ctx to it, so C6 runs at server ctx QWEN_CTX and its phases these lengths only
# (docs/posthoc_plan.md, 4차 사후 탐색: 새 모델)
QWEN_CTX = 32768
QWEN_LENGTHS = (2048, 4096, 8192, 16384)


@dataclass(frozen=True)
class Combo:
    id: str
    model: ModelSpec
    ctx: int = CTX_SIZE   # server ctx of its conditions (C6: QWEN_CTX)


@dataclass(frozen=True)
class Phase:
    number: int
    combo_id: str
    kvs: tuple[KVSpec, ...]
    scenarios: tuple[Scenario, ...]
    lengths: tuple[int, ...] = LENGTHS   # document lengths of its grid (23, 24: QWEN_LENGTHS)


# Generation: the cap on generated tokens of a request (runner.build_payload), N_PREDICT for
# every scenario but S8, whose 64-digit SHA256 answer may need more (docs/posthoc_plan.md, 5차
# 사후 탐색: 답 길이); each record holds the cap of its request
N_PREDICT = 64
S8_N_PREDICT = 160
N_PROBS = 2
SEED = 20261208

# Memory (the memory curve's ctx sizes, MEMORY_CURVE_CTXS, follow ctx_ladder below)
RESERVE_GIB = 1.0
RESERVE_RANGE_GIB = (0.5, 1.5)
GPU_SIZES_GIB = (8, 12, 16)   # design 12-C: inside the range a 16 GB card measures

# KV conditions (K type first, then V type)
F16_Q4_KVS: tuple[KVSpec, ...] = (KVSpec("f16", "f16"), KVSpec("q4_0", "q4_0"))  # H2, H3
Q8_KVS: tuple[KVSpec, ...] = (KVSpec("q8_0", "q8_0"),)
K_V_ONLY_KVS: tuple[KVSpec, ...] = (KVSpec("q4_0", "f16"), KVSpec("f16", "q4_0"))   # H4
K8V4_KVS: tuple[KVSpec, ...] = (KVSpec("q8_0", "q4_0"),)
Q4_KVS: tuple[KVSpec, ...] = (KVSpec("q4_0", "q4_0"),)

# Model/combo table (GGUF file names may be adjusted once models are downloaded)
COMBOS: dict[str, Combo] = {
    "C1": Combo("C1", ModelSpec("llama31-8b-q4km", "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf", "llama")),
    "C2": Combo("C2", ModelSpec("llama31-8b-q8", "Meta-Llama-3.1-8B-Instruct-Q8_0.gguf", "llama")),
    "C3": Combo("C3", ModelSpec("gemma3-12b-q4km", "gemma-3-12b-it-Q4_K_M.gguf", "gemma")),
    # post-hoc batch 3 only (no registered phase): Gemma 3 4B IT, Llama 3.2 3B Instruct
    "C4": Combo("C4", ModelSpec("gemma3-4b-q4km", "gemma-3-4b-it-Q4_K_M.gguf", "gemma")),
    "C5": Combo("C5", ModelSpec("llama32-3b-q4km", "Llama-3.2-3B-Instruct-Q4_K_M.gguf", "llama")),
    # post-hoc batch 4 only (no registered phase): Qwen2.5-7B-Instruct, the positive control,
    # at server ctx QWEN_CTX (its training context)
    "C6": Combo("C6", ModelSpec("qwen25-7b-q4km", "Qwen2.5-7B-Instruct-Q4_K_M.gguf", "qwen"),
                QWEN_CTX),
}

_S1_S2 = (Scenario.S1, Scenario.S2)
_S1_S3C = _S1_S2 + (Scenario.S3, Scenario.S3C)

# Phases of design 12-D (GPU time capped at 80 hours, planned within about 72), in priority
# order. The core phases run first, split over the two pairs (A: 1; B: 2, then 3), and the
# confirmatory tests use only their data: 1 = H1, H2, H3 (f16-f16 and q4_0-q4_0 on one pair),
# 2 = the 8-bit rule (q8_0-q8_0, paired with phase 1's f16-f16 across the pairs), 3 = H4.
# Optional tiers 4-9 run afterwards as a separate run, in this fixed order as far as the
# remaining time allows (never chosen by results, preregistration 1-3); `run --phases` runs a
# pair's list. Not run at all: S4 (12-C), 8-bit KV of C2 and C3, S1/S2 of C2. The memory
# curve and the reproducibility check are not phases.
PHASES: tuple[Phase, ...] = (
    Phase(1, "C1", F16_Q4_KVS, _S1_S3C),               # core, pair A
    Phase(2, "C1", Q8_KVS, _S1_S3C),                   # core, pair B first
    Phase(3, "C1", K_V_ONLY_KVS, (Scenario.S3,)),      # core, pair B second
    Phase(4, "C3", F16_Q4_KVS, (Scenario.S3,)),        # tier 1: H8 (another model)
    Phase(5, "C1", F16_Q4_KVS, (Scenario.S6,)),        # tier 2: real logs
    Phase(6, "C2", F16_Q4_KVS, (Scenario.S3,)),        # tier 3: 8-bit weights
    Phase(7, "C1", K8V4_KVS, (Scenario.S3,)),          # tier 4: K 8-bit, V 4-bit
    Phase(8, "C1", K_V_ONLY_KVS, _S1_S2),              # tier 5: H4 on other scenarios
    Phase(9, "C3", F16_Q4_KVS, _S1_S2),                # tier 6
    # Post-hoc exploration (docs/posthoc_plan.md), added after the registered run1 finished;
    # each runs under its own --run-id, never run1 (post-hoc number, run-id)
    Phase(10, "C3", Q8_KVS, (Scenario.S1,)),           # post-hoc 1, run_post
    Phase(11, "C3", K_V_ONLY_KVS, (Scenario.S1,)),     # post-hoc 2, run_post
    Phase(12, "C3", F16_Q4_KVS, (Scenario.S1,)),       # post-hoc 4, run_rep2 (tasks_rep2)
    Phase(13, "C1", Q4_KVS, _S1_S3C),                  # post-hoc 3, run_rot (rotation off)
    Phase(14, "C3", Q4_KVS, (Scenario.S1,)),           # post-hoc 3, run_rot (rotation off)
    Phase(15, "C1", F16_Q4_KVS, (Scenario.S7,)),       # post-hoc 5, run_post
    Phase(16, "C3", F16_Q4_KVS, (Scenario.S7,)),       # post-hoc 5, run_post
    # Post-hoc batch 3 (docs/posthoc_plan.md, 3차 사후 탐색), rotation on
    Phase(17, "C4", F16_Q4_KVS, (Scenario.S1, Scenario.S7)),   # batch 3, run_post3
    Phase(18, "C5", F16_Q4_KVS, (Scenario.S1, Scenario.S7)),   # batch 3, run_post3
    Phase(19, "C3", F16_Q4_KVS, (Scenario.S1,)),       # batch 3 replication, run_rep3 (tasks_rep3)
    Phase(20, "C3", F16_Q4_KVS, (Scenario.S1,)),       # batch 3 replication, run_rep4 (tasks_rep4)
    # Post-hoc batch 4 (docs/posthoc_plan.md, 4차 사후 탐색), rotation on
    Phase(21, "C3", F16_Q4_KVS, (Scenario.S7H,)),      # batch 4, run_post4
    Phase(22, "C5", F16_Q4_KVS, (Scenario.S7H,)),      # batch 4, run_post4
    # the positive control Qwen2.5-7B (C6) at QWEN_LENGTHS only: 23 rotation on, 24 off
    Phase(23, "C6", F16_Q4_KVS + K_V_ONLY_KVS, (Scenario.S2, Scenario.S7),
          QWEN_LENGTHS),                               # batch 4, run_post4
    Phase(24, "C6", Q4_KVS, (Scenario.S2, Scenario.S7),
          QWEN_LENGTHS),                               # batch 4, run_rot4 (rotation off)
    # Post-hoc batch 5 (docs/posthoc_plan.md, 5차 사후 탐색), rotation on: the real OpenSSH log
    # (S6) on Gemma 12B, the real Sysmon log hash (S8) on Gemma 12B and Llama 8B
    Phase(25, "C3", F16_Q4_KVS, (Scenario.S6,)),       # batch 5, run_post5
    Phase(26, "C3", F16_Q4_KVS, (Scenario.S8,)),       # batch 5, run_post5
    Phase(27, "C1", F16_Q4_KVS, (Scenario.S8,)),       # batch 5, run_post5
    # Post-hoc batch 6 (docs/posthoc_plan.md, 6차 사후 탐색), rotation on: K 8-bit, V 4-bit
    # (K8V4) on Gemma 12B for the two real-log tasks of batch 5, on batch 5's task files; its
    # f16-f16 and q4_0-q4_0 sides are batch 5's (run_post5 phases 26 and 25)
    Phase(28, "C3", K8V4_KVS, (Scenario.S8,)),         # batch 6, run_post6
    Phase(29, "C3", K8V4_KVS, (Scenario.S6,)),         # batch 6, run_post6
)
CORE_PHASES: tuple[int, ...] = (1, 2, 3)
REGISTERED_PHASES: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 9)
# post-hoc batches 1-2 (run_post, run_rot, run_rep2): the verifier's test data
# (verify.PLANNED_JOBS, docs/verifier_plan.md) comes from these only
POSTHOC_BATCH12_PHASES: tuple[int, ...] = (10, 11, 12, 13, 14, 15, 16)
POSTHOC_PHASES: tuple[int, ...] = POSTHOC_BATCH12_PHASES + (17, 18, 19, 20, 21, 22, 23, 24,
                                                          25, 26, 27, 28, 29)
# rotation off (ROTATION_OFF_VAR=1): post-hoc 3 (13, 14, run_rot) and batch 4's 24 (run_rot4)
ROTATION_OFF_PHASES: tuple[int, ...] = (13, 14, 24)
REGISTERED_RUN_ID = "run1"
ROTATION_OFF_VAR = "LLAMA_ATTN_ROT_DISABLE"
# Task folders (--tasks-dir): the default task set (SEED, doc_shift 0) in DEFAULT_TASKS_DIR;
# a replication task set (docs/posthoc_plan.md: gen-tasks --seed S --doc-shift M --tasks-dir
# F) per phase of REPLICATION_SETS, phase -> (F, S, M). Those phases run only on their own
# set, every other phase only on the default task set
DEFAULT_TASKS_DIR = "tasks"
REPLICATION_SETS: dict[int, tuple[str, int, int]] = {
    12: ("tasks_rep2", 20261209, 1),    # post-hoc 4 (batch 1)
    19: ("tasks_rep3", 20261210, 2),    # batch 3
    20: ("tasks_rep4", 20261211, 3),    # batch 3
}
# The first replication set alone (post-hoc 4, phase 12, tasks_rep2), as verify.py, posthoc.py
# and the batch 1-2 comparisons name it; the same values as REPLICATION_SETS[12]
REPLICATION_SEED = 20261209
REPLICATION_DOC_SHIFT = 1
REPLICATION_PHASES: tuple[int, ...] = (12,)
REPLICATION_TASKS_DIR = "tasks_rep2"


def trial_key(combo_id: str, kv_label: str, scenario: Scenario, length: int,
              depth_idx: int, rep: int) -> str:
    return f"{combo_id}|{kv_label}|{Scenario(scenario).value}|{length}|{depth_idx}|{rep}"


def n_predict_for(scenario: Scenario | str) -> int:
    """The generation cap of a request of `scenario`: S8_N_PREDICT for S8, else N_PREDICT."""
    return S8_N_PREDICT if Scenario(scenario) == Scenario.S8 else N_PREDICT


def ctx_ladder() -> tuple[int, ...]:
    """Server ctx sizes, largest (CTX_SIZE) first: the memory curve's points, and the steps
    down on OOM of a condition run with --allow-reduced-ctx (without it only the combo's ctx,
    Combo.ctx: CTX_SIZE, C6 QWEN_CTX; a combo with a smaller Combo.ctx starts the steps there,
    cli._combo_ladder)."""
    return tuple(sorted({n + CTX_HEADROOM for n in LENGTHS}, reverse=True))


def lengths_for_ctx(ctx: int) -> tuple[int, ...]:
    """Document lengths that fit in a server started with `ctx`."""
    return tuple(n for n in LENGTHS if n + CTX_HEADROOM <= ctx)


# Memory curve (design 6-4, 12-B): one point per server ctx of the experiment (document
# length + CTX_HEADROOM), and at each point one real long request, the task of
# (MEMORY_LONG_SCENARIO, ctx - CTX_HEADROOM, MEMORY_LONG_DEPTH_IDX, MEMORY_LONG_REP), during
# which GPU memory is sampled every PEAK_SAMPLE_MS for its peak
MEMORY_CURVE_CTXS = tuple(sorted(ctx_ladder()))
MEMORY_LONG_SCENARIO = Scenario.S1
MEMORY_LONG_DEPTH_IDX = 2      # DEPTHS[2] == 0.5
MEMORY_LONG_REP = 0
MEMORY_LONG_N_PREDICT = 8
PEAK_SAMPLE_MS = 200
