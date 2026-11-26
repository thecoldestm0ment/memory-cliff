"""Command line: ``python -m memcliff <command>``, run from the repository root.

Commands, in the order docs/runbook.md uses them:

  check         record the environment in results/<run_id>/env-<UTC time>.json (env.json is
                a copy of the latest). Fails on a missing binary/model/essays, git not on
                PATH (the server's conda env is not activated), a CUDA build without the
                needed FlashAttention K/V combinations, with GGML_CUDA_FA off or without
                nvidia-smi, a llama.cpp checkout other than LLAMA_CPP_VERSION, or other
                processes on the selected GPUs (unless --allow-shared)
  gen-tasks     tasks/<model_id>/<scenario>.jsonl + manifest.json (file -> sha256, and
                "generator": tasks.TASKS_GENERATOR), built with the model's own tokenizer
                through a short-lived llama-server: the scenarios of the model's phases and
                S1, the memory curve's long request (C1: S1 S2 S3 S3c S6 S7 S8, C2: S1 S3,
                C3: S1 S2 S3 S6 S7 S7h S8, C4: S1 S7, C5: S1 S7 S7h, C6: S1 S2 S7; S7 for
                post-hoc phases 15-18 and 23-24, S7h for 21-22, C3's S6 for 25 and 29, S8 for
                26-28 (S6 needs --logs, S8 --sysmon; batch 6's 28-29 run on batch 5's C3
                files, nothing to build); existing files are kept, so
                --scenarios S7 adds S7.jsonl and its manifest entry only, --scenarios S7h
                likewise S7h.jsonl). C6's phases 23-24 need only S2 and S7 at --lengths
                2048,4096,8192,16384 (docs/posthoc_plan.md, 4차 사후 탐색). --scenarios
                S8 (post-hoc batch 5) adds S8.jsonl from the pinned Sysmon CSV --sysmon
                (default data/sysmon/evtx_data.csv, scripts/fetch_data.sh sysmon; a file of
                another sha256 is refused). Every
                command that reads task files refuses those of an older generator; gen-tasks
                rebuilds them with --force (and will not keep them under a new manifest
                without it).
                --seed N --doc-shift M build a replication task set (other needles, essays
                started M sources later) in its own --tasks-dir; the manifest then records
                "seed" and "doc_shift", and gen-tasks refuses to mix them with files built
                otherwise (even with --force)
  dry-run       --combo C1 (default) | C2 | C3: that combo's model and phase KV conditions,
                the model's tasks among S1-S3 (C2: S1, S3), lengths 2048/8192, depth 0.5,
                rep 0 (C1: 36 trials, C3: 12, C2: 8) into dry_run (C1) or dry_run_<combo>;
                --combo C4 | C5 | C6 (no registered phase): the KV conditions of its post-hoc
                phases and the scenarios of its first one (C4, C5: f16-f16, q4_0-q4_0 x S1,
                S7: 8 trials; C6: f16-f16, q4_0-q4_0, q4_0-f16, f16-q4_0 x S2, S7: 16 trials;
                phase 24's rotation off is not tried);
                --capture-fallback adds q5_1-q5_1 to capture the FlashAttention fallback
                warning of the build
  copy-check    design 6-5: C1 f16-f16, 2048 tokens, S1/S2/S3/S3c x 5 depths x 5 reps;
                passes if every scenario has >= 24 of 25 correct
  run           --phase N: one phase of config.PHASES (design 12-D: core 1-3, then the
                optional tiers 4-9); --phases 2,3: those phases in that order, each as with
                --phase N, a phase with every trial recorded skipped as "already complete",
                one that ends not ok or cannot start followed by the next (Ctrl-C / SIGTERM
                stop the list), one summary line per phase at the end. Refuses unless
                docs/preregistration.md is committed and unchanged. Post-hoc phases 10-29
                (docs/posthoc_plan.md) never run under run1; 13, 14 and 24 need
                LLAMA_ATTN_ROT_DISABLE=1, every other phase needs it unset (or 0); 12, 19
                and 20 run only on their replication task set (config.REPLICATION_SETS:
                --tasks-dir tasks_rep2 with manifest seed 20261209, doc_shift 1; tasks_rep3
                20261210, 2; tasks_rep4 20261211, 3), every other phase only on the default
                one. A phase runs the lengths of its Phase.lengths: all eight, but 2048-16384
                only for C6's 23 and 24 (config.QWEN_LENGTHS, at C6's server ctx 32768)
  rerun-subset  design 6-5 reproducibility: C1 x S1-S3 x rep 0, 120 trials per KV condition
                (--kvs, those of phases 1-2; default f16-f16,q4_0-q4_0: 240) into rerun; on one
                GPU (--gpus 0) into rerun_1gpu instead (design 12-C: does one GPU give the
                pair's outputs?)
  placement-check  design 12-B, on each pair before the phases: --combo C2 --kv f16-f16
                --length 129024 (the defaults: the longest condition) x the model's tasks
                among S1-S3 (C2: S1, S3), depth 0.5, rep 0 into placement_<combo>_gpus<N-M>
                with GPU memory every 200 ms; writes placement.json (memory per GPU, speed
                per trial, out-of-memory lengths, unreadable sampler rows as bad_rows).
                Passes (exit 0) only if the condition's status is "ok", all its trials are
                valid, and every GPU has memory readings and kept at least
                PLACEMENT_MIN_HEADROOM_MIB (1024) free at its peak (-ts 1,1 splits the layers
                evenly, not the memory); else exit 1
  memory-curve  design 6-4 memory curve for one combo on one GPU (needs nvidia-smi): the KV
                conditions of the combo's phases (C1: 6, C2-C5: f16-f16, q4_0-q4_0; refused
                for C6, whose server ctx 32768 is below the curve's largest point:
                docs/posthoc_plan.md plans no C6 curve) at the experiment's server sizes
                (config.MEMORY_CURVE_CTXS = ctx_ladder); at each point that starts, one real
                S1 task of ctx - 2048 tokens (depth 0.5, rep 0, from --tasks-dir: gen-tasks
                first) is processed with GPU memory sampled every
                200 ms for its peak (design 12-B). Exit 1 if a point or a long request ends
                in "error" or "kv_mismatch" (out of memory is a result). The same command
                again resumes the curve: settled points ("ok", "oom" or "kv_mismatch", long
                request not "error") are kept, the others measured again
                (memory.measure_memory_curve); job_meta_<combo>.json is compared like a
                job folder's and records each resume under "resumes"
  bundle        memcliff_<run_id>.tar.gz of results/<run_id> and tasks/*/manifest.json
  analyze       at home: score results/<run_id> (+ --remeasure-run-id runs) against tasks/ and
                write summary.json and CSV tables to analysis/<run_id>/ (memcliff/analysis.py)
  analyze-posthoc  at home: the post-hoc comparisons of docs/posthoc_plan.md across run1,
                run_post, run_rot and run_rep2, then batch 3 (its own Holm family: run_rep2-4
                pooled, run_post3), the fit lengths of the post-hoc memory curves, batch 4
                (its own Holm family: run_post4, run_rot4; C6 over 2048-16384), batch 5
                (its own Holm family: run_post5; S8 answers by kind, a reference table) and
                batch 6 (its own Holm family: run_post6 K8V4 against run_post5's f16-f16 and
                q4_0-q4_0; S8 answers by kind)
                (memcliff/posthoc.py) into analysis/posthoc/; one line per comparison; exit 1
                if a comparison or the f16 rotation check has status "error" ("not run" is
                none) or a post-hoc memory curve cannot be read
  analyze-verify  at home: the answer checks of docs/verifier_plan.md (memcliff/verify.py) on
                the valid trials of --run RUN=TASKS (default run_post=tasks run_rot=tasks
                run_rep2=tasks_rep2) and, reported apart as the data the rules were set on,
                --reference RUN=TASKS (default run1=tasks) into analysis/verify/; exit 1 if a
                run cannot be read ("not run" is no error)
  ask           one question about one document (memcliff/ask.py, 확인 도우미): --doc FILE
                --question TEXT --kind number|hash|ip|text, asked as the experiment asks a
                task (same prompt and payload); prints the answer, the extracted value, the
                confidence, the three checks of memcliff/verify.py, evidence lines and, after a
                warning, what to do in order. --url URL uses a llama-server already running
                (nothing started; --model-id and --kv then only name its setting for the
                length check; a host other than this machine gets a notice that the whole
                document is sent there); else --model-id ID --kv K-V start one as a condition
                does (server_command at the combo's server ctx, 131072 but C6 32768, --gpus,
                --port, slot ctx and K/V types checked) and stop it at the end. --split asks
                again on pieces of at most 30,720 tokens cut at line boundaries, overlapping
                by at least 512; --json prints JSON
  export-demo   at home: demo/data.js, the data of the offline demo page demo/index.html
                (memcliff/demo_export.py) from --run RUN=TASKS (default run1=tasks): per
                model, KV condition and scenario every wrong answer and 2 correct ones per
                length with the three checks, evidence lines, a document excerpt and what to do
                after a warning; the two lengths (run1 fit length at 12 GiB from --summary,
                reliable length); the warning metrics of --verify-summary (default
                analysis/verify/summary.json when it exists, else computed by the same
                functions). Exit 2 if an input is missing or the file would pass 10 MB

GPUs (design 12-A): check, gen-tasks, dry-run, copy-check, run, rerun-subset and
placement-check (required there) take --gpus 0,1 (GPU numbers as nvidia-smi shows them).
llama-server then sees only these GPUs (CUDA_DEVICE_ORDER=PCI_BUS_ID, CUDA_VISIBLE_DEVICES
= their uuids from nvidia-smi, design 12-B) and splits the layers evenly over two or more
(-sm layer -ts 1,1 --main-gpu 0); GPU memory sampling and the check for other processes
cover only them. Two commands on two pairs (with different --port) can so run side by
side in one --run-id: each writes only its own job folder. memory-curve measures on one
GPU, --gpu N (default 0). Without the option the only visible GPU is used; with several
visible GPUs the command refuses to start; without nvidia-smi (CPU at home) no GPU is
selected. With GPUs selected, a CUDA_VISIBLE_DEVICES set in the shell is refused (exit 2):
the option selects the GPUs.

One writer per job folder: dry-run, copy-check, run, rerun-subset and placement-check first
check that --port is free (exit 2 before anything is written), then hold an exclusive lock
on <job>/.lock (flock) until they end, however they end; a second command for the same
folder (e.g. the same phase on both pairs) exits 2 before starting any server (run --phases
goes on with its next phase). A file
system that cannot lock at all (flock fails with another error than "held", e.g. ENOLCK
on NFS) gets a one-line warning and the command runs without the lock.

One condition (dry-run, copy-check, run, rerun-subset, placement-check): note other
processes on its GPUs -> sample GPU memory (when nvidia-smi exists) -> start llama-server
at the combo's server ctx (config.Combo.ctx: CTX_SIZE; for C6 config.QWEN_CTX, 32768, the
training context of Qwen2.5-7B, to which llama.cpp would cap a larger one) -> check that its
slot context is the requested ctx (else status "error", detail "n_ctx mismatch ...") and
the K/V types in its log -> run the pending
trials, each request with --request-timeout seconds (default runner.REQUEST_TIMEOUT_S),
re-checking the log after the first answer (llama.cpp prints the CUDA K/V fallback
warning only at the first kernel call) and at the end -> stop -> append one line to
<job>/status.jsonl:

  {"phase", "combo", "kv", "status": "ok"|"oom"|"kv_mismatch"|"error", "ctx_used",
   "oom_lengths": [...], "shared_gpu", "gpus": [...], "log", "repo_commit", "ts"}
   (+ "detail" when not ok)

Out of memory (llama-server does not start at the combo's ctx, CTX_SIZE but for C6, or dies
out of memory during the run): the condition ends with status "oom" and nothing is run at a
smaller ctx, so every trial is measured at the combo's ctx (a reduced-ctx trial pairs with
nothing measured at that ctx: analysis drops such pairs); the trials answered before stay
recorded, and the next condition runs. "oom_lengths" are the document lengths left
unmeasured; "ctx_used" is the size of the last server (None if none started). Re-running
the command tries the condition again: without --allow-reduced-ctx an "oom" is never final.

--allow-reduced-ctx (the runbook does not use it) keeps the old ladder: start llama-server
down config.ctx_ladder() from the combo's ctx (_combo_ladder) while it is out of memory and
run the pending trials that fit;
after an out-of-memory death mid-run, restart one ladder step smaller for the trials that
still fit. "ok" then means the trials that fit a server were run, "oom" that no server
could start at any size, and the lengths in a condition's most recent "ok" line's
"oom_lengths" are not tried again on resume unless --retry-oom is given (which needs
--allow-reduced-ctx). Every answer record carries the "ctx" of the server that produced
it and the "repo_commit" of the code that ran it.

Re-running a command resumes it: recorded trials are skipped and request failures are
retried. A condition with nothing left to run is reported complete without a new line. A
condition with a kv_mismatch line in a job folder is not run again in that folder
(re-measure it in a new --run-id); a kv_mismatch line for it in another job folder of the
run only prints a warning before it runs (analysis excludes per job folder).

Every job folder gets job_meta.json at its first start (task file sha256s, repo commit
and dirty flag, `llama-server --version`, build options, model file, the names and
values of all LLAMA_*, GGML_* and CUDA_* environment variables, the selected GPUs:
"gpus" numbers and "gpu_names", and "request_timeout_s"); resuming with a different task
file, llama-server, build, model, environment variable or GPU is refused, so one folder
never mixes versions. Only the GPU numbers may differ while their count and names stay
the same: a phase started on GPUs 0,1 may resume on 2,3. The repo commit is not compared
(a `git pull` mid-phase is the only repair on the server): a different one prints one
warning line, and every status line and answer record carries "repo_commit" (short sha,
"-dirty" when tracked files differ from it). job_meta also records the "gpu_uuids" it was
started with, and request_timeout_s, which a resume does not compare. llama-server itself
runs without any LLAMA_ARG_* variable. Every HTTP call to it goes to 127.0.0.1 without the
environment's proxy (server.LOCAL_HTTP). check, run, dry-run, copy-check, rerun-subset,
placement-check and memory-curve refuse to start while GGML_CUDA_ENABLE_UNIFIED_MEMORY
is set to anything but "" or "0". "shared_gpu" is true, false, or null when the GPU state
is unknown (no nvidia-smi, or it failed); a process on a GPU the command does not use does
not count.

SIGTERM and SIGHUP (unless already ignored, as under nohup) stop a command like Ctrl-C:
llama-server and the GPU sampler are stopped and the same command resumes (`kill -INT
<pid>` for a background run, docs/runbook.md). An unreadable file or bad input ends with
a one-paragraph message and exit code 2 instead of a traceback.

Results layout, results/<run_id>/: env-*.json, env.json; <job>/job_meta.json,
<job>/answers_<combo>_<kv>.jsonl, <job>/status.jsonl, <job>/server_logs/,
<job>/gpu/<combo>_<kv>.csv, <job>/.lock for <job> = phase<N> | dry_run | dry_run_<combo> |
copy_check | rerun | rerun_1gpu | placement_<combo>_gpus<N-M> (+ placement.json);
memory/<combo>.jsonl, memory/job_meta_<combo>.json and memory/logs/. Analysis reads only
phase<N>, rerun, rerun_1gpu and memory/.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import ipaddress
import json
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Iterator, Sequence
from urllib.parse import urlsplit

import requests

from memcliff import memory
from memcliff.config import (
    COMBOS, CTX_HEADROOM, CTX_SIZE, DEFAULT_TASKS_DIR, DEPTHS, LENGTHS, MEMORY_CURVE_CTXS,
    MEMORY_LONG_DEPTH_IDX, MEMORY_LONG_REP, MEMORY_LONG_SCENARIO, PHASES, POSTHOC_PHASES,
    QWEN_CTX, REGISTERED_PHASES, REGISTERED_RUN_ID, REPLICATION_SETS, REPS, RESERVE_GIB,
    ROTATION_OFF_PHASES, ROTATION_OFF_VAR, SEED, Combo, KVSpec, Phase, Scenario, ctx_ladder,
    lengths_for_ctx, trial_key,
)
from memcliff.haystack import load_corpus
from memcliff.memory import GpuSample, GpuSampler, measure_memory_curve
from memcliff.runner import (
    REQUEST_TIMEOUT_S, RunAborted, completed_keys, record_line, run_condition,
)
from memcliff.scoring import score
from memcliff.server import (
    FALLBACK_RE, LOCAL_HTTP, CtxMismatch, KVMismatch, LlamaServer, LogParseError, ServerFeatures,
    ServerOOM, ServerStartError, _is_oom, check_ctx, check_kv, parse_server_log, probe_features,
    server_command, server_env,
)
from memcliff.sysmon import SYSMON_PATH, load_sysmon
from memcliff.tasks import TASKS_GENERATOR, Task, build_tasks, read_tasks, write_tasks
from memcliff.tokenizer import ServerTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
PREREG = "docs/preregistration.md"
LLAMA_CPP_VERSION_FILE = Path(__file__).resolve().parent / "LLAMA_CPP_VERSION"
DEFAULT_BINARY = "~/llama.cpp/build/bin/llama-server"
DEFAULT_MODELS = "~/models"
DEFAULT_PORT = 8090
MANIFEST = "manifest.json"
MANIFEST_GENERATOR = "generator"   # manifest key: tasks.TASKS_GENERATOR of the files' builder
MANIFEST_SEED = "seed"             # manifest keys of a replication task set (gen-tasks --seed,
MANIFEST_DOC_SHIFT = "doc_shift"   # --doc-shift); absent: SEED and 0
JOB_META = "job_meta.json"
LOCK_FILE = ".lock"     # <job>/.lock: one command writes a job folder at a time
# job_meta.json entries that must not change while a job folder is resumed. Recorded but not
# compared: "repo" (a different commit is warned about, _repo_warning: a git pull is the only
# repair on the server), "gpu_uuids" (a phase may resume on another pair), "request_timeout_s"
JOB_META_KEYS = ("llama_server_version", "build_options", "model", "tasks", "env_vars",
                 "gpus", "gpu_names")
# entries of which only a part must not change (default: all of it): "gpus" by its count,
# so a phase can resume on another pair of the same GPU model ("gpu_names")
JOB_META_COMPARED: dict[str, Callable] = {
    "gpus": lambda value: len(value) if isinstance(value, list) else value,
}
# environment variables recorded in env-*.json and every job_meta.json (names and values)
ENV_VAR_PREFIXES = ("LLAMA_", "GGML_", "CUDA_")
UNIFIED_MEMORY_VAR = "GGML_CUDA_ENABLE_UNIFIED_MEMORY"
# commands that refuse to start while UNIFIED_MEMORY_VAR is on
GPU_COMMANDS = frozenset({"check", "run", "dry-run", "copy-check", "rerun-subset",
                          "placement-check", "memory-curve"})
RETRY_OOM_ALONE = (f"--retry-oom goes only with --allow-reduced-ctx: without it nothing is left "
                   f"out as out of memory (every trial not yet recorded is tried again at the "
                   f"combo's server ctx, {CTX_SIZE} but C6 {QWEN_CTX}), so leave --retry-oom out")

# FlashAttention K/V combinations the CUDA build must contain (design 6-5)
REQUIRED_FA_QUANTS = ("f16-f16", "q8_0-q8_0", "q4_0-q4_0", "q4_0-f16", "f16-q4_0", "q8_0-q4_0")
KV_TYPES = frozenset({"f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1"})
F16 = KVSpec("f16", "f16")
Q4 = KVSpec("q4_0", "q4_0")
CAPTURE_KV = KVSpec("q5_1", "q5_1")   # not in the build's FA list: provokes the fallback warning

BASIC = (Scenario.S1, Scenario.S2, Scenario.S3)
DRY_RUN_LENGTHS = (2048, 8192)
DRY_RUN_DEPTH_IDX = 2                  # DEPTHS[2] == 0.5
COPY_CHECK_SCENARIOS = (Scenario.S1, Scenario.S2, Scenario.S3, Scenario.S3C)
COPY_CHECK_LENGTH = 2048
COPY_CHECK_MIN_CORRECT = 24            # of 25 trials per scenario
PLACEMENT_COMBO = "C2"                 # design 12-B: the largest condition, C2 f16-f16 ...
PLACEMENT_LENGTH = LENGTHS[-1]         # ... at 129024 tokens
PLACEMENT_SAMPLE_MS = 200              # GPU memory every 200 ms (1000 in the other commands)
PLACEMENT_MIN_HEADROOM_MIB = 1024      # free memory every GPU must keep at its peak
PLACEMENT_FILE = "placement.json"
RERUN_KVS = (F16, Q4)                  # rerun-subset without --kvs
RERUN_FOLDER, RERUN_1GPU_FOLDER = "rerun", "rerun_1gpu"
PHASE_COMPLETE = "already complete"    # run --phases: a phase with every trial recorded
GEN_TASKS_CTX = 4096                   # gen-tasks only tokenizes; ctx does not limit /tokenize
DEFAULT_LOG_LINES = 20_000             # S6 rep r: consecutive lines from line r * 20000 // 5
PROGRESS_EVERY = 10
ASK_KINDS = ("number", "hash", "ip", "text")   # ask --kind: the keys of ask.KIND_SCENARIOS
PACKAGES = ("requests", "numpy", "pandas", "scipy", "matplotlib", "pytest", "requests-mock")
BUILD_OPTIONS = ("GGML_CUDA", "GGML_CUDA_FA", "GGML_CUDA_FA_ALL_QUANTS", "GGML_CUDA_FA_QUANTS",
                 "CMAKE_BUILD_TYPE", "CMAKE_CUDA_ARCHITECTURES", "CMAKE_CUDA_COMPILER",
                 "LLAMA_CURL")

Cell = tuple  # (Scenario, length, depth_idx, rep)
# job folder names under results/<run_id>/ (a folder moved aside, e.g. dry_run.old, is not one)
JOB_NAME_RE = re.compile(r"phase\d+|rerun(?:_1gpu)?|copy_check|dry_run(?:_C\d+)?"
                         r"|placement_C\d+_gpus\d+(?:-\d+)*")


class SetupError(RuntimeError):
    """Missing or inconsistent inputs (binary, model, tasks): stops the whole command."""


# ---------------------------------------------------------------- small helpers
def _say(msg: str) -> None:
    print(msg, flush=True)


def _warn(msg: str) -> None:
    print(f"warning: {msg}", file=sys.stderr, flush=True)


def _err(msg: str) -> None:
    print(f"error: {msg}", file=sys.stderr, flush=True)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fresh_path(path: Path) -> Path:
    """`path`, or `<stem>.<n><suffix>` with the first n not taken (keeps earlier files)."""
    n = 0
    candidate = path
    while candidate.exists():
        n += 1
        candidate = path.with_name(f"{path.stem}.{n}{path.suffix}")
    return candidate


def _append_jsonl(path: Path, record: dict) -> None:
    """Append one JSON line and fsync it (a status line must survive a power loss)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(record_line(record))
        f.flush()
        os.fsync(f.fileno())


def _read_json_file(path: Path, what: str, hint: str) -> dict:
    """A JSON object file; SetupError naming the file and what to do if it cannot be read."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SetupError(f"cannot read {what} {path}: {e}. {hint}") from None
    if not isinstance(data, dict):
        raise SetupError(f"{what} {path} is not a JSON object. {hint}")
    return data


def _read_jsonl(path: Path) -> list[dict]:
    """Records of a JSON-lines file; unreadable lines (a cut-off write) are skipped."""
    if not Path(path).exists():
        return []
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise SetupError(f"cannot read {path}: {e}. Result files are not edited by hand: send "
                         "this message and the file home before running anything else") from None
    out = []
    for line in text.splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict):
            out.append(rec)
    return out


def _last_records(path: Path) -> dict[str, dict]:
    """trial key -> its last record (a retried trial has several; the last one counts)."""
    return {rec["trial"]: rec for rec in _read_jsonl(path) if "trial" in rec}


def _trial(combo: Combo, kv: KVSpec, t: Task) -> str:
    return trial_key(combo.id, kv.label, t.scenario, t.length, t.depth_idx, t.rep)


def _cells(scenarios: Iterable, lengths: Iterable[int], depth_idxs: Iterable[int],
           reps: Iterable[int]) -> frozenset:
    lengths, depth_idxs, reps = tuple(lengths), tuple(depth_idxs), tuple(reps)
    return frozenset((Scenario(s), n, d, r) for s in scenarios for n in lengths
                     for d in depth_idxs for r in reps)


def _cell(t: Task) -> Cell:
    return (t.scenario, t.length, t.depth_idx, t.rep)


def _describe_procs(procs: Sequence[tuple[int, str, int]]) -> str:
    return ", ".join(f"{name} (pid {pid}, {mib} MiB)" for pid, name, mib in procs)


def _procs_json(procs: Sequence[tuple[int, str, int]] | None) -> list[dict] | None:
    """GPU process list for a JSON record; None stays None (unknown)."""
    if procs is None:
        return None
    return [{"pid": pid, "name": name, "used_mib": mib} for pid, name, mib in procs]


def _shared_flag(*checks: Sequence | None) -> bool | None:
    """shared_gpu from several GPU process checks: True if any found another process, None
    (unknown: no nvidia-smi, or it failed) if none did but one could not look, else False."""
    if any(c for c in checks if c is not None):
        return True
    if any(c is None for c in checks):
        return None
    return False


def _env_vars() -> dict[str, str]:
    """LLAMA_*, GGML_* and CUDA_* variables of this process, sorted (env-*.json, job_meta.json)."""
    return {k: os.environ[k] for k in sorted(os.environ) if k.startswith(ENV_VAR_PREFIXES)}


def _unified_memory_problem() -> str | None:
    value = os.environ.get(UNIFIED_MEMORY_VAR)
    if value is None or value in ("", "0"):
        return None
    return (f"{UNIFIED_MEMORY_VAR}={value} is set. With it llama.cpp lets CUDA memory spill into "
            "host RAM instead of running out of GPU memory, which changes exactly the memory and "
            "out-of-memory results this experiment measures. Unset it "
            f"(`unset {UNIFIED_MEMORY_VAR}`) and run the same command again")


def _registered_phases() -> tuple[Phase, ...]:
    """The phases of the registered experiment (REGISTERED_PHASES), without the post-hoc ones."""
    return tuple(p for p in PHASES if p.number in REGISTERED_PHASES)


def _combo_phases(combo_id: str) -> tuple[Phase, ...]:
    """The registered phases of a combo; for a combo without any (C4, C5: post-hoc batches 3
    and 4 only; C6: batch 4 only, docs/posthoc_plan.md) its post-hoc phases."""
    registered = tuple(p for p in _registered_phases() if p.combo_id == combo_id)
    return registered or tuple(p for p in PHASES if p.combo_id == combo_id)


def _combo_kvs(combo_id: str) -> tuple[KVSpec, ...]:
    """KV conditions of the combo's phases (_combo_phases), in phase order, without repeats
    (dry-run, memory-curve): those of its registered phases (the post-hoc phases of C1-C3 add
    none, docs/posthoc_plan.md); for C4-C6 those of their post-hoc phases (C6: f16-f16,
    q4_0-q4_0, q4_0-f16, f16-q4_0 of phase 23; phase 24's q4_0-q4_0 adds none, and dry-run
    does not try its rotation off)."""
    return tuple(dict.fromkeys(kv for p in _combo_phases(combo_id) for kv in p.kvs))


def _model_scenarios(model_id: str) -> tuple[Scenario, ...]:
    """Scenarios gen-tasks builds for a model, in Scenario order: those of every phase whose
    combo uses the model, and MEMORY_LONG_SCENARIO (S1), the memory curve's long request at
    each point (design 12-B), also when no phase of the model runs it (design 12-D: C2)."""
    used = {sc for p in PHASES if COMBOS[p.combo_id].model.id == model_id for sc in p.scenarios}
    used.add(MEMORY_LONG_SCENARIO)
    return tuple(sc for sc in Scenario if sc in used)


def _check_scenarios(combo: Combo) -> tuple[Scenario, ...]:
    """The scenarios of S1-S3 that the combo's model has tasks for (_model_scenarios), which
    dry-run and placement-check run: S1, S2, S3 for C1 and C3, S1 and S3 for C2 (design 12-D:
    no phase runs S2 on C2, so gen-tasks does not build it)."""
    have = _model_scenarios(combo.model.id)
    return tuple(sc for sc in BASIC if sc in have)


def _dry_run_scenarios(combo: Combo) -> tuple[Scenario, ...]:
    """The scenarios dry-run runs: _check_scenarios for a combo with registered phases (C1-C3);
    for one without (C4-C6) the scenarios of its first post-hoc phase (17, 18: S1, S7;
    gen-tasks builds no S2 or S3 for its model; C6's 23: S2, S7). A later phase of the combo
    adds none (C5's S7h phase 22), so a dry-run folder already run (run_post3/dry_run_C5)
    stays resumable."""
    if any(p.combo_id == combo.id for p in _registered_phases()):
        return _check_scenarios(combo)
    first = _combo_phases(combo.id)[0]
    return tuple(sc for sc in Scenario if sc in first.scenarios)


def _rerun_kvs(combo_id: str) -> tuple[KVSpec, ...]:
    """KV conditions rerun-subset may repeat: those of the combo's phases that run every
    scenario of S1-S3, whose trials it repeats (design 12-D: C1 core phases 1 and 2; registered
    phases only)."""
    return tuple(dict.fromkeys(kv for p in _registered_phases() if p.combo_id == combo_id
                               and set(BASIC) <= set(p.scenarios) for kv in p.kvs))


def load_log_lines(path: Path, max_lines: int | None = None) -> list[str]:
    """Non-blank lines of a log file (line endings stripped), at most `max_lines`."""
    lines: list[str] = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line.strip():
                lines.append(line)
                if max_lines is not None and len(lines) >= max_lines:
                    break
    return lines


# ---------------------------------------------------------------- git / preregistration
def _git(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(["git", "-C", str(cwd or REPO_ROOT), *args],
                              capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None


def _git_out(*args: str, cwd: Path | None = None) -> str | None:
    r = _git(*args, cwd=cwd)
    return r.stdout.strip() if r is not None and r.returncode == 0 else None


def _preregistration_committed() -> bool:
    """docs/preregistration.md is in HEAD and neither index nor working tree differ from it."""
    in_head = _git("cat-file", "-e", f"HEAD:{PREREG}")
    if in_head is None or in_head.returncode != 0:
        return False
    same = _git("diff", "--quiet", "HEAD", "--", PREREG)
    return same is not None and same.returncode == 0


def _repo_state() -> dict:
    """This repository's commit and whether tracked files differ from it."""
    status = _git_out("status", "--porcelain", "--untracked-files=no")
    return {"commit": _git_out("rev-parse", "HEAD"),
            "dirty": None if status is None else bool(status)}


def _commit_label(repo: dict | None) -> str | None:
    """A _repo_state() record as the short commit of the records ("repo_commit"), with
    "-dirty" when tracked files differed from it, e.g. "7ce3fee-dirty"; None when git could
    not tell the commit."""
    commit = (repo or {}).get("commit")
    if not commit:
        return None
    return commit[:7] + ("-dirty" if (repo or {}).get("dirty") else "")


def _repo_warning(folder: Path, old: dict | None, new: dict | None) -> None:
    """One warning line when `folder` (a job folder, or a memory curve) is resumed by other
    code than it was started with: the commit is recorded and warned about, not compared."""
    if (old or {}) != (new or {}):
        _warn(f"{folder} was started at commit {_commit_label(old)} and is resumed at commit "
              f"{_commit_label(new)} (git pull?); it goes on: the records written from now on "
              f"carry repo_commit {_commit_label(new)}")


# check: the preregistration and repository records call git, which the server has only in
# the conda env (design 12-B)
GIT_MISSING = 'git is not on PATH: activate the conda env first (conda activate "$PWD/.venv")'


def _require_prereg() -> bool:
    if _preregistration_committed():
        return True
    _err(f"{PREREG} is not committed, or differs from the committed version: the "
         f"preregistration must be committed before any experiment run "
         f"(git add {PREREG} && git commit)")
    return False


# ---------------------------------------------------------------- inputs
def _require_binary(binary: Path) -> None:
    if not (binary.is_file() and os.access(binary, os.X_OK)):
        raise SetupError(f"llama-server not found or not executable: {binary} "
                         "(build it with scripts/build_llamacpp.sh, or pass --binary)")


def _require_file(path: Path, what: str) -> None:
    if not path.is_file():
        raise SetupError(f"{what} not found: {path}")


def _probe(binary: Path) -> ServerFeatures:
    try:
        return probe_features(binary)
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        raise SetupError(f"cannot read `{binary} --help`: {e}") from None


def _model_path(args: argparse.Namespace, combo: Combo) -> Path:
    if args.model_path:
        return Path(args.model_path).expanduser()
    return Path(args.models).expanduser() / combo.model.gguf_file


def _port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def _port_busy_message(port: int) -> str:
    # no `pkill -f llama-server` here: it would also stop the other pair's server
    return (f"port {port} is in use (pair B uses --port 8091). If no other memcliff command "
            "uses it, a llama-server was left running: `pgrep -u $USER -fa llama-server` shows "
            f"each one's --port; stop only the one on {port} (`kill <pid>`)")


# ---------------------------------------------------------------- GPUs (design 12-A)
def _gpu_text(gpus: Sequence[int]) -> str:
    """'the GPU' (none selected), 'GPU 1' or 'GPUs 0,1' for messages."""
    if not gpus:
        return "the GPU"
    return f"GPU{'s' if len(gpus) > 1 else ''} {','.join(map(str, gpus))}"


def _select_gpus(requested: tuple[int, ...] | None, option: str,
                 example: str) -> tuple[int, ...]:
    """The GPUs a command uses (nvidia-smi numbers): `requested`, each listed by nvidia-smi;
    else the only visible GPU. Without nvidia-smi (CPU at home) `requested` unchecked, or ().
    SetupError when several GPUs are visible and none is requested (llama-server would
    spread over all of them, and memory and other processes would be read from all)."""
    if not memory.nvidia_smi_available():
        return requested or ()
    try:
        visible = memory.visible_gpus()
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        raise SetupError(f"nvidia-smi could not list the GPUs ({e}), so the GPUs for {option} "
                         "cannot be checked. Run `nvidia-smi` in this shell to see why") from None
    listed = ", ".join(map(str, visible)) or "none"
    if requested is None:
        if len(visible) > 1:
            raise SetupError(f"several GPUs are visible: pass {option}, e.g. {option} {example} "
                             f"(nvidia-smi lists GPUs {listed}); without it llama-server would "
                             "spread over all of them")
        return tuple(visible)
    missing = [g for g in requested if g not in visible]
    if missing:
        raise SetupError(f"{option} {','.join(map(str, requested))}: nvidia-smi lists no GPU "
                         f"{', '.join(map(str, missing))} (it lists GPUs {listed})")
    return requested


def _resolve_gpus(args: argparse.Namespace) -> None:
    """Replace --gpus (args.gpus) or memory-curve's --gpu (args.gpu, default 0) by the GPU
    numbers the command uses (_select_gpus), and set args.gpu_uuids to their uuids for
    llama-server (design 12-B; () without nvidia-smi). SetupError when GPUs are selected
    while the shell sets CUDA_VISIBLE_DEVICES: the server gets its own value, but the shell's
    would be recorded in job_meta's env_vars and refuse a resume on the other pair.
    Nothing for ask --url: it starts no llama-server."""
    given = vars(args)
    if given.get("url"):
        return
    if "gpus" in given:
        option, what = "--gpus", "GPUs"
        chosen = args.gpus = _select_gpus(args.gpus, "--gpus", "0,1")
    elif "gpu" in given:
        option, what = "--gpu", "GPU"
        chosen = _select_gpus(None if args.gpu is None else (args.gpu,), "--gpu", "0")
        args.gpu = chosen[0] if chosen else 0
    else:
        return
    if chosen and "CUDA_VISIBLE_DEVICES" in os.environ:
        raise SetupError(f"CUDA_VISIBLE_DEVICES is set in this shell; unset it: {option} selects "
                         f"the {what} (`unset CUDA_VISIBLE_DEVICES`, then run the same command "
                         "again)")
    args.gpu_uuids = _nvidia_smi_call(memory.gpu_uuids, chosen, "find the uuid of")


def _nvidia_smi_call(query: Callable[[Sequence[int]], list[str]], gpus: Sequence[int],
                     what: str) -> tuple[str, ...]:
    """`query(gpus)` (memory.gpu_names, gpu_uuids), an nvidia-smi failure as SetupError."""
    try:
        return tuple(query(gpus))
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        raise SetupError(f"nvidia-smi could not {what} {_gpu_text(gpus)}: {e}") from None


def _gpu_names(gpus: Sequence[int]) -> list[str]:
    """memory.gpu_names, with an nvidia-smi failure as SetupError (job_meta needs the names)."""
    return list(_nvidia_smi_call(memory.gpu_names, gpus, "name"))


def _write_manifest(model_dir: Path, seed: int = SEED, doc_shift: int = 0) -> dict[str, str]:
    """manifest.json: task file name -> sha256 of every *.jsonl, and the generator version
    (TASKS_GENERATOR) under MANIFEST_GENERATOR; MANIFEST_SEED and MANIFEST_DOC_SHIFT only
    when seed or doc_shift is not the default (the default manifest stays as it was).
    Returns the file entries."""
    files = {p.name: _sha256_file(p) for p in sorted(model_dir.glob("*.jsonl"))}
    manifest = {**files, MANIFEST_GENERATOR: TASKS_GENERATOR}
    if (seed, doc_shift) != (SEED, 0):
        manifest |= {MANIFEST_SEED: seed, MANIFEST_DOC_SHIFT: doc_shift}
    (model_dir / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return files


def _generator_problem(manifest: dict, model_id: str) -> str | None:
    """Why task files under `manifest` must not be used: built by an older generator than
    TASKS_GENERATOR (a manifest without the version was written before it existed: 1)."""
    found = manifest.get(MANIFEST_GENERATOR, 1)
    if isinstance(found, int) and not isinstance(found, bool) and found >= TASKS_GENERATOR:
        return None
    return (f"task files of {model_id} were built by an older generator (version {found}); "
            f"rebuild: gen-tasks --force --model-id {model_id} ... (this code builds version "
            f"{TASKS_GENERATOR}; a phase already started with the old files cannot be resumed)")


def _version_meta(binary: Path, model_path: Path) -> dict:
    """What a result folder was produced with (compared on resume, see _ensure_job_meta)."""
    return {"repo": _repo_state(),
            "llama_server_version": _cmd_output([str(binary), "--version"]),
            "build_options": _build_options(binary.resolve().parent.parent),
            "model": {"file": model_path.name, "bytes": model_path.stat().st_size},
            "env_vars": _env_vars()}


def _short(value) -> str:
    text = json.dumps(value, ensure_ascii=False)
    return text if len(text) <= 160 else text[:157] + "..."


def _job_meta_changes(old: dict, new: dict) -> list[str]:
    """JOB_META_KEYS of `new` whose compared part (JOB_META_COMPARED) differs in `old`."""
    def part(key: str, value):
        return JOB_META_COMPARED.get(key, lambda v: v)(value)
    return [k for k in JOB_META_KEYS if k in new and part(k, old.get(k)) != part(k, new.get(k))]


def _changed_versions(old: dict, meta: dict, folder: Path, again: str) -> str | None:
    """Why `folder` (started with job_meta `old`) must not be resumed with `meta`: the
    JOB_META_KEYS that differ (_job_meta_changes), what they were and are, and `again`, how
    to start it again; None when none differs."""
    changed = _job_meta_changes(old, meta)
    if not changed:
        return None
    details = "; ".join(f"{k}: {_short(old.get(k))} -> {_short(meta.get(k))}" for k in changed)
    gpu_hint = ""
    if {"gpus", "gpu_names"} & set(changed) and isinstance(old.get("gpus"), list):
        gpu_hint = (f" To resume here, pass --gpus with {len(old['gpus'])} GPU(s) of the "
                    f"model it was started on ({_short(old.get('gpu_names'))}); the GPU "
                    "numbers may differ.")
    return (f"{folder} was started with a different {', '.join(changed)} ({details}). "
            f"Resuming would mix versions in one result folder: {again}.{gpu_hint}")


def _ensure_job_meta(path: Path, meta: dict) -> None:
    """Write `path` at a job folder's first start; later, refuse if a compared entry differs
    (JOB_META_KEYS) and warn if the commit does (_repo_warning)."""
    if path.exists():
        old = _read_json_file(path, "job_meta", f"It is written at the folder's first start and "
                              f"only compared afterwards: restore it from a bundle, or move "
                              f"{path.parent} aside to start this step again (docs/runbook.md)")
        problem = _changed_versions(old, meta, path.parent, f"use a new --run-id (or move "
                                    f"{path.parent} aside to start this step again)")
        if problem:
            raise SetupError(problem)
        _repo_warning(path.parent, old.get("repo"), meta.get("repo"))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**meta, "created": _now()}, indent=2, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- jobs
@dataclass
class Job:
    """One results folder (phase<N>, dry_run, copy_check, rerun, rerun_1gpu) and the grid
    cells it runs."""
    name: str
    phase: int | str          # "phase" value written to status.jsonl
    combo: Combo
    scenarios: tuple[Scenario, ...]
    cells: frozenset          # exactly the (scenario, length, depth_idx, rep) cells to run
    out_dir: Path
    tasks_dir: Path
    binary: Path
    model_path: Path
    port: int
    # --allow-reduced-ctx: step down from the combo's ctx on out of memory (_combo_ladder; else
    # the combo's ctx only, Combo.ctx)
    allow_reduced_ctx: bool = False
    retry_oom: bool = False   # with allow_reduced_ctx: also retry an "ok" line's oom_lengths
    request_timeout_s: float = REQUEST_TIMEOUT_S   # one trial's request (--request-timeout)
    gpus: tuple[int, ...] = ()  # nvidia-smi numbers of the GPUs llama-server uses; () = any
    gpu_uuids: tuple[str, ...] = ()  # their uuids, given to llama-server; () = by number
    sample_ms: int = 1000     # GPU memory sampling interval (placement-check: 200)
    repo_commit: str | None = None  # _commit_label of this command's code, set by ensure_meta
    _tasks: list[Task] | None = field(default=None, repr=False)
    _feats: ServerFeatures | None = field(default=None, repr=False)
    _task_files: dict[str, str] = field(default_factory=dict, repr=False)  # name -> sha256
    _meta_checked: bool = field(default=False, repr=False)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def status_path(self) -> Path:
        return self.out_dir / "status.jsonl"

    def answers_path(self, kv: KVSpec) -> Path:
        return self.out_dir / f"answers_{self.combo.id}_{kv.label}.jsonl"

    def check_inputs(self) -> None:
        _require_binary(self.binary)
        _require_file(self.model_path, "model file")

    def tasks(self) -> list[Task]:
        """The job's tasks, sorted by (length, scenario, depth, rep): shorter documents of
        every scenario finish first if the run is cut short."""
        if self._tasks is None:
            self._tasks = _load_job_tasks(self)
        return self._tasks

    def feats(self) -> ServerFeatures:
        if self._feats is None:
            self._feats = _probe(self.binary)
        return self._feats

    def ensure_meta(self) -> None:
        """job_meta.json: written at the folder's first start, compared on every resume; and
        repo_commit, the commit of this command's code for its records. Call after tasks()
        so the task file digests are known."""
        if self._meta_checked:
            return
        meta = {**_version_meta(self.binary, self.model_path),
                "tasks": {"model_id": self.combo.model.id,
                          "files": dict(sorted(self._task_files.items()))},
                "gpus": list(self.gpus), "gpu_names": _gpu_names(self.gpus),
                "gpu_uuids": list(self.gpu_uuids), "request_timeout_s": self.request_timeout_s}
        _ensure_job_meta(self.out_dir / JOB_META, meta)
        self.repo_commit = _commit_label(meta["repo"])
        self._meta_checked = True


def _load_job_tasks(job: Job) -> list[Task]:
    model_dir = job.tasks_dir / job.combo.model.id
    manifest_path = model_dir / MANIFEST
    hint = f"run `python -m memcliff gen-tasks --model-id {job.combo.model.id} ...` first"
    if not manifest_path.exists():
        raise SetupError(f"{manifest_path} not found: {hint}")
    manifest = _read_json_file(manifest_path, "task manifest",
                               f"Run gen-tasks for {job.combo.model.id} again: existing task "
                               "files are kept and the manifest is rewritten")
    stale = _generator_problem(manifest, job.combo.model.id)
    if stale:
        raise SetupError(stale)
    tasks: list[Task] = []
    for sc in job.scenarios:
        path = model_dir / f"{sc.value}.jsonl"
        if not path.exists():
            raise SetupError(f"{path} not found: {hint}")
        sha = _sha256_file(path)
        if manifest.get(path.name) != sha:
            raise SetupError(f"{path} does not match its sha256 in {manifest_path}; "
                             "rebuild it with gen-tasks --force")
        job._task_files[path.name] = sha
        try:
            tasks += [t for t in read_tasks(path) if _cell(t) in job.cells]
        except (ValueError, KeyError, TypeError) as e:
            raise SetupError(f"{path} is not a valid task file ({type(e).__name__}: {e}); "
                             "rebuild it with gen-tasks --force (before any run of this "
                             "model has started)") from None
    missing = job.cells - {_cell(t) for t in tasks}
    if missing:
        sc, n, d, r = sorted(missing)[0]
        raise SetupError(f"{len(missing)} of the {len(job.cells)} tasks this command needs are "
                         f"not in {model_dir} (e.g. {sc.value} length {n} depth_idx {d} rep {r}); "
                         "were they built with fewer --lengths/--reps? Rebuild with gen-tasks")
    order = {sc: i for i, sc in enumerate(job.scenarios)}
    tasks.sort(key=lambda t: (t.length, order[t.scenario], t.depth_idx, t.rep))
    return tasks


def _make_job(args: argparse.Namespace, name: str, phase: int | str, combo: Combo,
              scenarios: Sequence[Scenario], cells: frozenset) -> Job:
    """The job; SetupError (nothing written) if a cell's document does not fit the combo's
    server ctx with CTX_HEADROOM (Combo.ctx: CTX_SIZE fits every length, C6's QWEN_CTX
    documents up to 30720 tokens)."""
    too_long = sorted({c[1] for c in cells if c[1] + CTX_HEADROOM > combo.ctx})
    if too_long:
        raise SetupError(f"{combo.id} runs at server ctx {combo.ctx} (config.Combo.ctx), which "
                         f"holds documents of at most {combo.ctx - CTX_HEADROOM} tokens; this "
                         f"command needs {', '.join(map(str, too_long))}")
    return Job(name=name, phase=phase, combo=combo, scenarios=tuple(scenarios), cells=cells,
               out_dir=Path(args.results_dir) / args.run_id / name,
               tasks_dir=Path(args.tasks_dir), binary=Path(args.binary).expanduser(),
               model_path=_model_path(args, combo), port=args.port,
               allow_reduced_ctx=getattr(args, "allow_reduced_ctx", False),
               retry_oom=getattr(args, "retry_oom", False),
               request_timeout_s=getattr(args, "request_timeout", REQUEST_TIMEOUT_S),
               gpus=tuple(getattr(args, "gpus", None) or ()),
               gpu_uuids=tuple(getattr(args, "gpu_uuids", None) or ()))


@contextmanager
def _sole_writer(job: Job) -> Iterator[None]:
    """For the whole of a command that writes `job`'s folder: --port must be free (else
    SetupError before anything is written), then an exclusive, non-waiting flock on
    <job>/.lock (else SetupError: another command writes this folder). The lock goes with
    the file descriptor, so it is released however the command ends (signals, kill -9).
    A file system that cannot lock (flock fails otherwise, e.g. ENOLCK on NFS) gets one
    warning line and the command runs without the lock."""
    if not _port_free(job.port):
        raise SetupError(_port_busy_message(job.port))
    job.out_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(job.out_dir / LOCK_FILE, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SetupError(f"another memcliff command is writing {job.out_dir} (the same phase "
                             "on both pairs?); nothing was started here") from None
        except OSError as e:
            _warn(f"could not lock {job.out_dir / LOCK_FILE} ({e}): this file system does not "
                  "support flock; going on without the lock, so make sure no other command "
                  "writes this folder (never the same phase on both pairs)")
        yield
    finally:
        os.close(fd)


# ---------------------------------------------------------------- one condition
def _combo_ladder(combo: Combo) -> list[int]:
    """The server ctx steps of a condition of `combo` with --allow-reduced-ctx: its ctx
    (Combo.ctx), then the smaller sizes of config.ctx_ladder() (for a combo at CTX_SIZE
    exactly ctx_ladder())."""
    return [combo.ctx] + [c for c in ctx_ladder() if c < combo.ctx]


def _start_with_ladder(start: Callable[[int], object],
                       ladder: Sequence[int] | None = None) -> dict:
    """Call `start(ctx)` for each ctx of `ladder` (default config.ctx_ladder(), largest
    first), moving down while it raises ServerOOM; other errors propagate. A condition
    without --allow-reduced-ctx passes the one-step ladder [its combo's ctx].

    Returns {"status": "ok", "ctx_used", "oom_lengths": LENGTHS that do not fit ctx_used,
    "server": what start returned}, or {"status": "oom", "ctx_used": None,
    "oom_lengths": all LENGTHS, "server": None} when every step is out of memory.
    "oom_lengths" is over the global config.LENGTHS, not a phase's lengths (C6: QWEN_LENGTHS),
    and informational only: _run_one_condition does not read it; its status line records
    the lengths of its own pending trials that did not fit."""
    steps = list(ctx_ladder() if ladder is None else ladder)
    for i, ctx in enumerate(steps):
        try:
            server = start(ctx)
        except ServerOOM:
            more = "; trying the next smaller size" if i + 1 < len(steps) else ""
            _say(f"    out of memory at ctx {ctx}{more}")
            continue
        fits = set(lengths_for_ctx(ctx))
        return {"status": "ok", "ctx_used": ctx,
                "oom_lengths": [n for n in LENGTHS if n not in fits], "server": server}
    return {"status": "oom", "ctx_used": None, "oom_lengths": list(LENGTHS), "server": None}


def _other_gpu_processes(gpus: Sequence[int] = ()) -> list[tuple[int, str, int]] | None:
    """Other compute processes on the GPUs `gpus` (every GPU when none is selected); None
    when unknown (no nvidia-smi, or it failed)."""
    if not memory.nvidia_smi_available():
        return None
    try:
        return memory.other_gpu_processes(own_pids={os.getpid()}, indices=tuple(gpus) or None)
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        _warn(f"could not list GPU processes: {e}")
        return None


def _start_server(job: Job, kv: KVSpec, ctx: int, feats: ServerFeatures,
                  logs: list[Path]) -> tuple[LlamaServer, object]:
    if not _port_free(job.port):
        raise ServerStartError(_port_busy_message(job.port))
    log = _fresh_path(job.out_dir / "server_logs" / f"{job.combo.id}_{kv.label}_ctx{ctx}.log")
    logs.append(log)
    srv = LlamaServer(server_command(job.binary, job.model_path, kv, ctx, job.port, feats,
                                     gpus=job.gpus),
                      log, job.port, env=server_env(gpus=job.gpus, uuids=job.gpu_uuids))
    _say(f"    starting llama-server {kv.label} ctx {ctx}")
    info = srv.start()
    try:
        check_ctx(info, ctx)    # llama.cpp may cap the slot below -c (CtxMismatch: "error")
    except CtxMismatch:
        srv.stop()
        raise
    return srv, info


def _progress_post(label: str, total: int, post: Callable = LOCAL_HTTP.post) -> Callable:
    sent = 0
    t0 = time.monotonic()

    def wrapped(*args, **kwargs):
        nonlocal sent
        sent += 1
        if sent == 1 or sent % PROGRESS_EVERY == 0 or sent == total:
            _say(f"    [{label}] trial {sent}/{total}, {(time.monotonic() - t0) / 60:.1f} min")
        return post(*args, **kwargs)
    return wrapped


def _fits(t: Task, ctx: int) -> bool:
    return t.length + CTX_HEADROOM <= ctx


def _fallback_lines(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if FALLBACK_RE.search(ln)]


def _mismatch_elsewhere(job: Job, combo: Combo, kv: KVSpec) -> list[Path]:
    """status.jsonl files of the run's OTHER job folders (JOB_NAME_RE; folders moved aside
    such as dry_run.old do not count) with a kv_mismatch line for (combo, kv)."""
    run_dir = job.out_dir.parent
    if not run_dir.is_dir():
        return []
    found = []
    for d in sorted(run_dir.iterdir()):
        if d == job.out_dir or not d.is_dir() or not JOB_NAME_RE.fullmatch(d.name):
            continue
        path = d / "status.jsonl"
        if any(r.get("status") == "kv_mismatch" and r.get("combo") == combo.id
               and r.get("kv") == kv.label for r in _read_jsonl(path)):
            found.append(path)
    return found


def _run_one_condition(combo: Combo, kv: KVSpec, job: Job, capture: bool = False) -> str:
    """Run the job's not-yet-recorded trials for one KV condition, append its status line
    (module docstring) and return the status.

    `capture` (dry-run --capture-fallback): the K/V checks are skipped and the status line
    gets "fallback_warning" instead."""
    label = f"{combo.id} {kv.label}"
    job.check_inputs()
    tasks = job.tasks()
    job.ensure_meta()
    history = [r for r in _read_jsonl(job.status_path)
               if r.get("combo") == combo.id and r.get("kv") == kv.label]
    if not capture and any(r.get("status") == "kv_mismatch" for r in history):
        _warn(f"[{label}] a kv_mismatch is recorded for this condition in {job.status_path}: its "
              "data in this job folder is excluded and it is not run again here. Send the results "
              "home; after the build is fixed this step is re-measured under a new --run-id "
              "(docs/runbook.md)")
        return "kv_mismatch"
    known_oom: set[int] = set()
    # with the ladder only: an earlier "ok" run already found these lengths do not fit (at
    # the combo's ctx alone an "oom" is never final: every unrecorded trial is tried again)
    if job.allow_reduced_ctx and not job.retry_oom:
        last_ok = next((r for r in reversed(history) if r.get("status") == "ok"), None)
        if last_ok is not None:
            known_oom = {int(n) for n in last_ok.get("oom_lengths") or []}
    answers = job.answers_path(kv)
    done = completed_keys(answers)
    todo = [t for t in tasks if _trial(combo, kv, t) not in done]
    pending = [t for t in todo if t.length not in known_oom]
    kept_oom = {t.length for t in todo if t.length in known_oom}
    if not pending:
        note = (f"; lengths {sorted(kept_oom)} not measured (out of memory in an earlier run; "
                "--retry-oom tries them again)" if kept_oom else "")
        _say(f"[{label}] complete: {len(tasks) - len(todo)} of {len(tasks)} trials recorded{note}")
        return "ok"
    feats = job.feats()
    _say(f"[{label}] {len(pending)} of {len(tasks)} trials to run")
    elsewhere = [] if capture else _mismatch_elsewhere(job, combo, kv)
    if elsewhere:
        _warn(f"[{label}] another job folder of this --run-id has a kv_mismatch line for this "
              f"condition: {', '.join(map(str, elsewhere))}. This job runs it anyway (analysis "
              "excludes only that folder's data for it); mention it when sending the results home")
    before = _other_gpu_processes(job.gpus)
    if before:
        _warn(f"other processes on {_gpu_text(job.gpus)}: {_describe_procs(before)} (recorded "
              "as shared_gpu)")
    if kept_oom:
        _say(f"    lengths {sorted(kept_oom)} stay unmeasured (out of memory in an earlier run; "
             "--retry-oom tries them again)")
    status, detail = "ok", None
    ctx_used: int | None = None
    fallback: bool | None = None
    oom: set[int] = set(kept_oom)   # carried into this line so the next resume keeps them
    logs: list[Path] = []
    # the combo's server ctx (config.Combo.ctx: CTX_SIZE, C6 QWEN_CTX); check_ctx compares the
    # slot with it
    ladder: list[int] = _combo_ladder(combo) if job.allow_reduced_ctx else [combo.ctx]
    remaining = pending
    sampler = None
    if memory.nvidia_smi_available():
        sampler = GpuSampler(_fresh_path(job.out_dir / "gpu" / f"{combo.id}_{kv.label}.csv"),
                             interval_ms=job.sample_ms, gpus=job.gpus)
    t0 = time.monotonic()
    try:
        if sampler is not None:
            sampler.start()
        while remaining:
            steps = [c for c in ladder if any(_fits(t, c) for t in remaining)]
            res = _start_with_ladder(lambda ctx: _start_server(job, kv, ctx, feats, logs), steps)
            if res["ctx_used"] is None:
                oom |= {t.length for t in remaining}
                if ctx_used is None:
                    status, detail = "oom", (
                        "out of memory at every server size" if job.allow_reduced_ctx else
                        f"out of memory at ctx {combo.ctx}: llama-server did not start. Nothing "
                        "is run at a smaller ctx without --allow-reduced-ctx; the same command "
                        "tries this condition again (docs/runbook.md)")
                break
            srv, info = res["server"]
            ctx_used = res["ctx_used"]
            try:
                started = len(srv.read_log())
                if not capture:
                    check_kv(info, kv)
                run_now = [t for t in remaining if _fits(t, ctx_used)]
                oom |= {t.length for t in remaining if not _fits(t, ctx_used)}
                hook = None if capture else (lambda s=srv: check_kv(parse_server_log(s.read_log()), kv))
                try:
                    run_condition(job.base_url, run_now, combo.id, kv, answers,
                                  post=_progress_post(label, len(run_now)),
                                  timeout_s=job.request_timeout_s, after_first=hook,
                                  stamp={"ctx": ctx_used, "repo_commit": job.repo_commit})
                except RunAborted:
                    if not _is_oom(srv.read_log()[started:]):
                        raise
                    done = completed_keys(answers)
                    remaining = [t for t in run_now if _trial(combo, kv, t) not in done]
                    if not job.allow_reduced_ctx:
                        oom |= {t.length for t in remaining}
                        status, detail = "oom", (
                            f"llama-server ran out of memory during the run at ctx {ctx_used}; "
                            f"the {len(remaining)} trial(s) left are not run at a smaller ctx "
                            "without --allow-reduced-ctx; the same command tries them again "
                            "(docs/runbook.md)")
                        break
                    ladder = [c for c in ctx_ladder() if c < ctx_used]
                    _say(f"    llama-server ran out of memory during the run at ctx {ctx_used}; "
                         "restarting one step smaller for the trials that still fit")
                    continue
                remaining = []
                text = srv.read_log()
                if capture:
                    fallback = bool(_fallback_lines(text))
                else:
                    check_kv(parse_server_log(text), kv)  # anything logged during the run
            finally:
                srv.stop()
    except KVMismatch as e:
        status, detail = "kv_mismatch", str(e)
    except (RunAborted, ServerStartError, LogParseError) as e:
        status, detail = "error", str(e)
    finally:
        if sampler is not None:
            sampler.stop()
    after = _other_gpu_processes(job.gpus)
    rec = {"phase": job.phase, "combo": combo.id, "kv": kv.label, "status": status,
           "ctx_used": ctx_used, "oom_lengths": sorted(oom), "shared_gpu": _shared_flag(before, after),
           "gpus": list(job.gpus), "log": str(logs[-1]) if logs else None,
           "repo_commit": job.repo_commit, "ts": _now()}
    if capture:
        rec["fallback_warning"] = fallback
    if detail:
        rec["detail"] = detail
    _append_jsonl(job.status_path, rec)
    extra = f", not measured (memory): {sorted(oom)}" if oom else ""
    _say(f"[{label}] {status}{f': {detail}' if detail else ''} (ctx {ctx_used}{extra}, "
         f"{(time.monotonic() - t0) / 60:.1f} min)")
    return status


def _status_rows(job: Job, recs: list[dict], capture_kv: KVSpec | None) -> tuple[list[list[str]], int]:
    """Summary table rows and the number of problems (non-ok status or invalid trial)
    among the regular (non-capture) conditions."""
    rows, problems = [], 0
    for rec in recs:
        kv = _parse_kv(rec["kv"])
        is_capture = capture_kv is not None and kv == capture_kv
        last = _last_records(job.answers_path(kv))
        keys = [_trial(job.combo, kv, t) for t in job.tasks()]
        valid = sum(1 for k in keys if last.get(k, {}).get("valid"))
        invalid = sum(1 for k in keys if k in last and not last[k].get("valid"))
        seen, fb = "-", "-"
        log = Path(rec["log"]) if rec.get("log") else None
        if log is not None and log.exists():
            text = log.read_text(errors="replace")
            try:
                info = parse_server_log(text)
                seen = f"{info.k_type}/{info.v_type}"
            except LogParseError:
                pass
            fb = "YES" if _fallback_lines(text) else "no"
        if not is_capture:
            problems += (rec["status"] != "ok") + invalid
        rows.append([f"{rec['combo']} {rec['kv']}{' (capture)' if is_capture else ''}",
                     rec["status"], str(rec.get("ctx_used") or "-"), f"{valid}/{len(keys)}",
                     str(invalid), seen, fb, ",".join(map(str, rec.get("oom_lengths") or [])) or "-",
                     str(log or "-")])
    return rows, problems


def _print_table(header: list[str], rows: list[list[str]]) -> None:
    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(len(header))]
    for r in [header, *rows]:
        _say("  " + "  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip())


def _run_job(job: Job, kvs: Sequence[KVSpec], capture_kv: KVSpec | None = None,
             strict: bool = False, statuses: list[tuple[str, str]] | None = None) -> int:
    """Run the conditions in order; print a summary. Exit code 1 if a regular condition is
    not "ok" (or, with `strict`, has invalid trials). `statuses` gets (kv label, status) of
    each regular condition as it ends (so a caller sees which ran before an exception)."""
    first_new = len(_read_jsonl(job.status_path))
    ended = []
    for kv in kvs:
        ended.append(_run_one_condition(job.combo, kv, job))
        if statuses is not None:
            statuses.append((kv.label, ended[-1]))
    if capture_kv is not None:
        _run_one_condition(job.combo, capture_kv, job, capture=True)
    recs = _read_jsonl(job.status_path)[first_new:]
    rows, problems = _status_rows(job, recs, capture_kv) if recs else ([], 0)
    if rows:
        _say(f"\nsummary ({job.out_dir}):")
        _print_table(["condition", "status", "ctx", "valid", "invalid", "K/V in log",
                      "fallback", "oom_lengths", "log"], rows)
    for rec in recs:
        if capture_kv is not None and rec["kv"] == capture_kv.label:
            _report_capture(rec)
    mismatched = [kv.label for kv, s in zip(kvs, ended) if s == "kv_mismatch"]
    if mismatched:
        if job.phase == "dry_run":
            again = "dry-run" if job.combo.id == "C1" else f"dry-run --combo {job.combo.id}"
            _err(f"kv_mismatch in {', '.join(mismatched)}: this llama-server build does not run "
                 "these K/V types as requested. Rebuild (scripts/build_llamacpp.sh --clean), move "
                 f"{job.out_dir} aside and run `{again}` again (docs/runbook.md step 6)")
        else:
            _err(f"STOP: kv_mismatch in {', '.join(mismatched)}. Do not run this command again; "
                 "send the results home (docs/runbook.md, kv_mismatch). A re-measurement after "
                 "fixing the build goes into a new --run-id")
    failed = any(s != "ok" for s in ended) or (strict and problems > 0)
    return 1 if failed else 0


def _report_capture(rec: dict) -> None:
    log = Path(rec["log"]) if rec.get("log") else None
    lines = _fallback_lines(log.read_text(errors="replace")) if log and log.exists() else []
    _say(f"\n--capture-fallback ({rec['combo']} {rec['kv']}): status {rec['status']}, log {log}")
    if lines:
        _say("  fallback warning lines (send this log home; FALLBACK_RE is narrowed to them):")
        for ln in lines:
            _say(f"    {ln}")
    else:
        _say("  no line matched FALLBACK_RE (a CPU build, a build that has this K/V kernel, "
             "or a changed warning text): send this log home")


# ---------------------------------------------------------------- copy check
def copy_check_table(tasks: Sequence[Task], records: dict[str, dict], combo_id: str,
                     kv: KVSpec) -> dict[Scenario, tuple[int, int]]:
    """scenario -> (correct, trials). A missing or invalid record counts as not correct."""
    table: dict[Scenario, tuple[int, int]] = {}
    for t in tasks:
        rec = records.get(trial_key(combo_id, kv.label, t.scenario, t.length, t.depth_idx, t.rep))
        ok = bool(rec and rec.get("valid")
                  and score(t.scenario, t.answer, rec.get("output") or "", t.distractors).correct)
        correct, n = table.get(t.scenario, (0, 0))
        table[t.scenario] = (correct + ok, n + 1)
    return table


def copy_check_verdict(table: dict[Scenario, tuple[int, int]]) -> tuple[bool, list[str]]:
    failed = [sc for sc, (correct, _) in table.items() if correct < COPY_CHECK_MIN_CORRECT]
    if not failed:
        return True, []
    messages = [f"copy check FAILED for {', '.join(sc.value for sc in failed)} "
                f"(fewer than {COPY_CHECK_MIN_CORRECT} of 25 correct)"]
    if Scenario.S3 in failed:
        messages.append("S3 (32-char hash) failed: stop here. The hash length must be re-decided "
                        "before the main experiment (design 6-5); send the results home")
    else:
        messages.append("stop here and send the results home before the main experiment")
    return False, messages


# ---------------------------------------------------------------- commands
def _dry_run_folder(combo_id: str) -> str:
    """dry_run for C1 (as before), dry_run_<combo> for the others: job_meta is per model."""
    return "dry_run" if combo_id == "C1" else f"dry_run_{combo_id}"


def cmd_dry_run(args: argparse.Namespace) -> int:
    combo = COMBOS[args.combo]
    kvs = args.kvs or _combo_kvs(combo.id)
    scenarios = _dry_run_scenarios(combo)
    cells = _cells(scenarios, DRY_RUN_LENGTHS, (DRY_RUN_DEPTH_IDX,), (0,))
    job = _make_job(args, _dry_run_folder(combo.id), "dry_run", combo, scenarios, cells)
    _say(f"dry-run: {combo.id} x {', '.join(kv.label for kv in kvs)} x "
         f"{', '.join(sc.value for sc in scenarios)} x {DRY_RUN_LENGTHS} tokens, depth "
         f"{DEPTHS[DRY_RUN_DEPTH_IDX]}, rep 0 ({len(cells) * len(kvs)} trials)")
    with _sole_writer(job):
        return _run_job(job, kvs, capture_kv=CAPTURE_KV if args.capture_fallback else None,
                        strict=True)


def cmd_copy_check(args: argparse.Namespace) -> int:
    combo = COMBOS["C1"]
    cells = _cells(COPY_CHECK_SCENARIOS, (COPY_CHECK_LENGTH,), range(len(DEPTHS)), range(REPS))
    job = _make_job(args, "copy_check", "copy_check", combo, COPY_CHECK_SCENARIOS, cells)
    with _sole_writer(job):
        return _copy_check(combo, job)


def _copy_check(combo: Combo, job: Job) -> int:
    status = _run_one_condition(combo, F16, job)
    table = copy_check_table(job.tasks(), _last_records(job.answers_path(F16)), combo.id, F16)
    _say(f"\ncopy check ({combo.id} {F16.label}, {COPY_CHECK_LENGTH} tokens; "
         f"pass = at least {COPY_CHECK_MIN_CORRECT} of 25 correct per scenario):")
    for sc, (correct, n) in table.items():
        mark = "pass" if correct >= COPY_CHECK_MIN_CORRECT else "FAIL"
        _say(f"  {sc.value:<4} {correct:>3}/{n}  {mark}")
    passed, messages = copy_check_verdict(table)
    if status != "ok":
        passed = False
        messages.insert(0, f"the condition ended with status {status!r} (see {job.status_path})")
    if passed:
        _say("copy check PASSED")
        return 0
    for m in messages:
        _err(m)
    return 1


def cmd_run(args: argparse.Namespace) -> int:
    if not _require_prereg():
        return 2
    if args.phases is None:
        return _run_phase(args, _phase(args.phase))
    return _run_phases(args, args.phases)


def _phase(number: int) -> Phase:
    return next(p for p in PHASES if p.number == number)


def _phase_job(args: argparse.Namespace, phase: Phase) -> Job:
    """The job of a phase: folder phase<N>, the full grid of its scenarios at its lengths
    (Phase.lengths: LENGTHS, or QWEN_LENGTHS for C6's phases 23 and 24)."""
    cells = _cells(phase.scenarios, phase.lengths, range(len(DEPTHS)), range(REPS))
    return _make_job(args, f"phase{phase.number}", phase.number, COMBOS[phase.combo_id],
                     phase.scenarios, cells)


def _registered_run(args: argparse.Namespace) -> bool:
    """--run-id names the registered run's folder (results/run1), however it is spelled
    (run1/, ./run1, ...)."""
    results = Path(args.results_dir)
    return (results / args.run_id).resolve() == (results / REGISTERED_RUN_ID).resolve()


def _task_set_problem(args: argparse.Namespace, phase: Phase) -> str | None:
    """Why --tasks-dir holds the wrong task set for the phase, or None: a phase of
    REPLICATION_SETS (phase -> folder, seed, doc_shift) needs a manifest with exactly its
    MANIFEST_SEED and MANIFEST_DOC_SHIFT (gen-tasks --seed --doc-shift), every other phase one
    without these keys (the default task set). A missing or unreadable manifest is not judged
    here: loading the phase's tasks names it."""
    path = Path(args.tasks_dir) / COMBOS[phase.combo_id].model.id / MANIFEST
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(manifest, dict):
        return None
    built = {k: manifest[k] for k in (MANIFEST_SEED, MANIFEST_DOC_SHIFT) if k in manifest}
    replication = REPLICATION_SETS.get(phase.number)
    needed = ({MANIFEST_SEED: replication[1], MANIFEST_DOC_SHIFT: replication[2]}
              if replication else {})
    if built == needed:
        return None
    found = (f"seed {built.get(MANIFEST_SEED, SEED)}, doc_shift "
             f"{built.get(MANIFEST_DOC_SHIFT, 0)}")
    if replication:
        folder, seed, doc_shift = replication
        return (f"phase {phase.number} runs on the replication task set (seed {seed}, "
                f"doc_shift {doc_shift}, docs/posthoc_plan.md), but {path} was built with "
                f"{found}: pass --tasks-dir {folder}")
    return (f"phase {phase.number} runs on the default task set, but {path} was built with "
            f"{found}: use the default --tasks-dir {DEFAULT_TASKS_DIR}")


def _phase_problem(args: argparse.Namespace, phase: Phase) -> str | None:
    """Why the phase may not start here, or None (docs/posthoc_plan.md): a post-hoc phase
    under the registered run-id (_registered_run), attention rotation not as the phase needs
    it (off, LLAMA_ATTN_ROT_DISABLE=1, for ROTATION_OFF_PHASES; on, the variable unset or 0,
    for every other phase), or --tasks-dir holding the other task set (_task_set_problem)."""
    n = phase.number
    if n in POSTHOC_PHASES and _registered_run(args):
        return (f"phase {n} is a post-hoc phase (docs/posthoc_plan.md): run it under its own "
                f"--run-id, not {REGISTERED_RUN_ID}")
    value = os.environ.get(ROTATION_OFF_VAR)
    if n in ROTATION_OFF_PHASES:
        if value != "1":
            return (f"phase {n} needs {ROTATION_OFF_VAR}=1 (rotation off, "
                    "docs/posthoc_plan.md)")
    elif value not in (None, "0"):
        return f"phase {n} must run with attention rotation on: unset {ROTATION_OFF_VAR}"
    return _task_set_problem(args, phase)


def _run_phase(args: argparse.Namespace, phase: Phase,
               statuses: list[tuple[str, str]] | None = None) -> int:
    """`run --phase N`: the phase's conditions in order in its own job folder (SetupError,
    nothing written, when _phase_problem forbids it)."""
    problem = _phase_problem(args, phase)
    if problem:
        raise SetupError(problem)
    job = _phase_job(args, phase)
    combo = job.combo
    lengths = ("" if phase.lengths == LENGTHS else
               f" x lengths {', '.join(map(str, phase.lengths))}")
    _say(f"phase {phase.number}: {combo.id} ({combo.model.id}) x "
         f"{', '.join(kv.label for kv in phase.kvs)} x "
         f"{', '.join(s.value for s in phase.scenarios)}{lengths}")
    with _sole_writer(job):
        return _run_job(job, phase.kvs, statuses=statuses)


def _phase_complete(job: Job, kvs: Sequence[KVSpec]) -> bool:
    """Every trial of every condition of the job is recorded (runner.completed_keys: valid
    or invalid, not a request failure), so a run of it would start nothing, and no
    condition has a kv_mismatch status line (one found at the end of a condition leaves every
    trial recorded; the phase run reports it instead of a silent skip)."""
    mismatched = {r.get("kv") for r in _read_jsonl(job.status_path)
                  if r.get("combo") == job.combo.id and r.get("status") == "kv_mismatch"}
    for kv in kvs:
        if kv.label in mismatched:
            return False
        done = completed_keys(job.answers_path(kv))
        if any(trial_key(job.combo.id, kv.label, *cell) not in done for cell in job.cells):
            return False
    return True


def _one_line(text: str, limit: int = 200) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit - 3] + "..."


def _run_phases(args: argparse.Namespace, numbers: Sequence[int]) -> int:
    """`run --phases 2,3` (design 12-D): each phase in the order given, exactly as `run
    --phase N` (its own folder, lock and job_meta.json). A phase whose trials are all
    recorded is skipped as already complete. A phase that ends with a condition not "ok",
    that cannot start (another command writes its folder, task files missing, ...: "did not
    run"), that stops after some of its conditions ended ("stopped") or whose completeness
    cannot be checked (an OSError: "could not check", not run) does not stop the list: the
    next phase runs. Ctrl-C / SIGTERM stop the whole list (the same
    command resumes it). Ends with one summary line per phase; the exit code is the worst of
    the phases' (0 ok or already complete, 1 a condition not ok, 2 a phase could not run)."""
    _say(f"run --phases {','.join(map(str, numbers))}: one phase after the other in "
         f"{Path(args.results_dir) / args.run_id}")
    results: list[tuple[int, str, int]] = []
    current: int | None = None
    try:
        for n in numbers:
            current = n
            phase = _phase(n)
            problem = _phase_problem(args, phase)
            if problem:                             # before the completeness check
                _err(problem)
                results.append((n, f"did not run: {_one_line(problem)}", 2))
                continue
            job = _phase_job(args, phase)
            try:
                complete = _phase_complete(job, phase.kvs)
            except (ValueError, SetupError) as e:   # an unreadable file: the phase run names it
                complete = False
                _warn(f"phase {n}: {e}")
            except OSError as e:                    # e.g. a folder it may not read: not run
                _err(f"phase {n}: could not check whether it is complete: {e}; the next "
                     "phase runs")
                results.append((n, f"could not check: {_one_line(e)}", 2))
                continue
            if complete:
                _say(f"\nphase {n}: {PHASE_COMPLETE} ({len(job.cells) * len(phase.kvs)} "
                     f"trials recorded in {job.out_dir}); skipped")
                results.append((n, PHASE_COMPLETE, 0))
                continue
            _say("")
            statuses: list[tuple[str, str]] = []
            try:
                code = _run_phase(args, phase, statuses)
            except (SetupError, ServerStartError, LogParseError) as e:
                _err(str(e))                        # "stopped:" once a condition has ended
                results.append((n, f"stopped: {_one_line(e)}" if statuses else
                                f"did not run: {_one_line(e)}", 2))
                continue
            except (ValueError, OSError) as e:      # as main() reports them for one phase
                _err(_failure_message("run", e))
                results.append((n, f"stopped: {_one_line(e)}", 2))
                continue
            bad = [f"{job.combo.id} {kv} {status}" for kv, status in statuses if status != "ok"]
            results.append((n, f"not ok: {', '.join(bad)}" if bad else
                            "ok" if code == 0 else "not ok", code))
        current = None
    except KeyboardInterrupt:
        if current is not None:
            results.append((current, "interrupted", 130))
        raise
    finally:
        done = {n for n, _, _ in results}
        lines = [(n, text) for n, text, _ in results]
        lines += [(n, "not started") for n in numbers if n not in done]
        _say(f"\nsummary of run --phases {','.join(map(str, numbers))}:")
        for n, text in lines:
            _say(f"  phase {n}: {text}")
    return max(code for _, _, code in results)


def _rerun_folder(gpus: Sequence[int]) -> str:
    """rerun_1gpu for a run on one GPU (design 12-C: its outputs are compared with the
    pair's trials of the phases), else rerun (the pair; also when no GPU is selected)."""
    return RERUN_1GPU_FOLDER if len(gpus) == 1 else RERUN_FOLDER


def cmd_rerun_subset(args: argparse.Namespace) -> int:
    if not _require_prereg():
        return 2
    combo = COMBOS["C1"]
    kvs = tuple(dict.fromkeys(args.kvs or RERUN_KVS))
    phase_kvs = _rerun_kvs(combo.id)
    other = [kv.label for kv in kvs if kv not in phase_kvs]
    if other:
        numbers = [str(p.number) for p in _registered_phases() if p.combo_id == combo.id
                   and set(BASIC) <= set(p.scenarios)]
        raise SetupError(f"rerun-subset repeats S1-S3 trials of the {combo.id} phases that run "
                         f"all three (phase {', '.join(numbers)}); {', '.join(other)} is not one "
                         f"of their KV conditions ({', '.join(kv.label for kv in phase_kvs)})")
    cells = _cells(BASIC, LENGTHS, range(len(DEPTHS)), (0,))
    folder = _rerun_folder(args.gpus or ())
    job = _make_job(args, folder, folder, combo, BASIC, cells)
    _say(f"rerun-subset: {combo.id} x {', '.join(kv.label for kv in kvs)} x S1-S3 x rep 0 "
         f"({len(cells) * len(kvs)} trials) into {job.out_dir}")
    with _sole_writer(job):
        return _run_job(job, kvs)


# ---------------------------------------------------------------- placement check (12-B)
def _placement_folder(combo_id: str, gpus: Sequence[int]) -> str:
    """placement_<combo>_gpus<numbers joined by ->, e.g. placement_C2_gpus0-1: one per pair."""
    return f"placement_{combo_id}_gpus{'-'.join(map(str, gpus))}"


def _gpu_samples(job: Job, kv: KVSpec) -> tuple[list[GpuSample], list[dict]]:
    """Rows of every GPU memory file of the condition in the job folder, in the order they
    were written (<combo>_<kv>.csv, then .1.csv, ...: one per run of the command), and per
    file {"file", "rows", "bad_rows"}: a row cut off when the sampler stopped is left out
    and counted (memory.read_gpu_csv), not fatal."""
    stem = f"{job.combo.id}_{kv.label}"
    found = []
    for path in (job.out_dir / "gpu").glob(f"{stem}*.csv"):
        m = re.fullmatch(re.escape(stem) + r"(?:\.(\d+))?\.csv", path.name)
        if m:
            found.append((int(m.group(1) or 0), path))
    samples: list[GpuSample] = []
    files = []
    for _, path in sorted(found):
        rows, bad = memory.read_gpu_csv(path)
        samples += rows
        files.append({"file": path.name, "rows": len(rows), "bad_rows": bad})
    return samples, files


def placement_report(job: Job, kv: KVSpec, status: str) -> dict:
    """The placement check of `job` (one KV condition; `status` is what the condition ended
    with): GPU memory per selected GPU over every run of it (first and peak reading, total,
    headroom = total - peak; names and uuids from job_meta.json, so nvidia-smi is not asked
    again after the trials), the lengths the condition's last status line records as out of
    memory, and per trial its speed, validity and correctness. "ok": the condition ended
    "ok", every trial is valid and every GPU has readings and kept at least
    PLACEMENT_MIN_HEADROOM_MIB free; "problems" says what is not."""
    samples, files = _gpu_samples(job, kv)
    peaks = memory.gpu_peaks(samples)
    meta = _read_json_file(job.out_dir / JOB_META, "job_meta",
                           f"Move {job.out_dir} aside and run placement-check again")
    names = dict(zip(meta.get("gpus") or [], meta.get("gpu_names") or []))
    uuids = dict(zip(meta.get("gpus") or [], meta.get("gpu_uuids") or []))
    lines = [r for r in _read_jsonl(job.status_path)
             if r.get("combo") == job.combo.id and r.get("kv") == kv.label]
    oom = sorted({int(n) for n in lines[-1].get("oom_lengths") or []}) if lines else []
    problems = [] if status == "ok" else [
        f"the condition ended with status {status!r} (see {job.status_path})"]
    if oom:
        problems.append(f"out of memory at {', '.join(map(str, oom))} tokens on "
                        f"{_gpu_text(job.gpus)} (oom_lengths in {job.status_path}): llama-server "
                        "could not process documents of that length")
    gpus = []
    for g in job.gpus:
        first, peak, total = peaks.get(g, (None, None, None))
        headroom = total - peak if peak is not None and total else None
        gpus.append({"index": g, "uuid": uuids.get(g), "name": names.get(g),
                     "total_mib": total or None, "first_mib": first, "peak_mib": peak,
                     "headroom_mib": headroom})
        if headroom is None:
            problems.append(f"GPU {g}: no memory reading (nvidia-smi sampled nothing for it), so "
                            "its headroom is unknown")
        elif headroom < PLACEMENT_MIN_HEADROOM_MIB:
            problems.append(f"GPU {g}: only {headroom} MiB free at its peak ({peak} of {total} "
                            f"MiB used); each GPU must keep {PLACEMENT_MIN_HEADROOM_MIB} MiB")
    last = _last_records(job.answers_path(kv))
    trials = []
    for t in job.tasks():
        rec = last.get(_trial(job.combo, kv, t)) or {}
        valid = bool(rec.get("valid"))
        n, pps = rec.get("tokens_evaluated"), rec.get("prompt_per_second")
        trials.append({"scenario": t.scenario.value, "prompt_tokens": t.prompt_tokens,
                       "prompt_per_second": pps,
                       "seconds": round(n / pps, 1) if n and pps else None, "valid": valid,
                       "correct": valid and score(t.scenario, t.answer, rec.get("output") or "",
                                                  t.distractors).correct})
        if not valid:
            if t.length in oom:
                why = "out of memory"
            else:
                why = rec.get("error") or ("not recorded" if not rec else rec.get("failure"))
            problems.append(f"{t.scenario.value} trial ({t.length} tokens) is not valid: {why}")
    return {"combo": job.combo.id, "kv": kv.label, "length": max(c[1] for c in job.cells),
            "status": status, "oom_lengths": oom, "min_headroom_mib": PLACEMENT_MIN_HEADROOM_MIB,
            "gpus": gpus, "gpu_files": files, "bad_rows": sum(f["bad_rows"] for f in files),
            "trials": trials, "ok": not problems, "problems": problems, "created": _now()}


def cmd_placement_check(args: argparse.Namespace) -> int:
    combo = COMBOS[args.combo]
    scenarios = _check_scenarios(combo)
    cells = _cells(scenarios, (args.length,), (DRY_RUN_DEPTH_IDX,), (0,))
    job = _make_job(args, _placement_folder(combo.id, args.gpus), "placement", combo, scenarios,
                    cells)
    job.sample_ms = PLACEMENT_SAMPLE_MS
    _say(f"placement-check: {combo.id} {args.kv.label} x {', '.join(sc.value for sc in scenarios)} "
         f"x {args.length} tokens, depth "
         f"{DEPTHS[DRY_RUN_DEPTH_IDX]}, rep 0 on {_gpu_text(job.gpus)}, GPU memory every "
         f"{job.sample_ms} ms -> {job.out_dir}")
    with _sole_writer(job):
        status = _run_one_condition(combo, args.kv, job)
        report = placement_report(job, args.kv, status)
        out = job.out_dir / PLACEMENT_FILE
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    if report.get("bad_rows"):
        _warn(f"{report['bad_rows']} GPU memory row(s) in {job.out_dir / 'gpu'} could not be "
              "read (cut off when the sampler stopped) and were left out; placement.json counts "
              "them as bad_rows")
    if report["gpus"]:
        _say("\nGPU memory (MiB):")
        _print_table(["gpu", "name", "total", "first", "peak", "headroom"],
                     [[str(g["index"]), str(g["name"] or "-")]
                      + [str("-" if g[k] is None else g[k])
                         for k in ("total_mib", "first_mib", "peak_mib", "headroom_mib")]
                      for g in report["gpus"]])
    if report["trials"]:
        _say("\ntrials:")
        _print_table(["scenario", "tokens", "tokens/s", "seconds", "valid", "correct"],
                     [[t["scenario"], str(t["prompt_tokens"]), _fmt(t["prompt_per_second"], ".1f"),
                       _fmt(t["seconds"], ".1f"), str(t["valid"]), str(t["correct"])]
                      for t in report["trials"]])
    if report["ok"]:
        _say(f"placement check OK: send {out} home (its speeds set the schedule)")
        return 0
    for p in report["problems"]:
        _err(p)
    _err(f"placement check FAILED: stop here and send placement.json home ({out})")
    return 1


def cmd_memory_curve(args: argparse.Namespace) -> int:
    if not _require_prereg():
        return 2
    combo = COMBOS[args.combo]
    if max(MEMORY_CURVE_CTXS) > combo.ctx:
        _err(f"memory-curve measures at server ctx up to {max(MEMORY_CURVE_CTXS)}, but {combo.id} "
             f"runs at {combo.ctx} (config.Combo.ctx: llama.cpp caps a larger ctx at the model's "
             f"training context); docs/posthoc_plan.md plans no {combo.id} curve")
        return 2
    has_gpu = memory.nvidia_smi_available()
    if not has_gpu and not args.allow_no_gpu:
        _err("memory-curve needs nvidia-smi (an NVIDIA GPU). --allow-no-gpu runs it with "
             "every GPU reading 0, for a sanity run at home only")
        return 2
    gpus = (args.gpu,)          # design 12-A: the curve is measured on one GPU
    others = _other_gpu_processes(gpus)
    if others and not args.allow_shared:
        _err(f"other processes are using {_gpu_text(gpus)}: {_describe_procs(others)}. The "
             "memory curve must run alone (stop them, or pass --allow-shared)")
        return 2
    mem_dir = Path(args.results_dir) / args.run_id / "memory"
    out = mem_dir / f"{combo.id}.jsonl"
    meta_path = mem_dir / f"job_meta_{combo.id}.json"
    aside = mem_dir / f"aborted-{_utc_stamp()}"
    move_aside = (f"move the curve, its job_meta and its logs aside to measure {combo.id} again "
                  f"(docs/runbook.md step 10): mkdir -p {aside} && mv {out} {meta_path} "
                  f"{mem_dir / 'logs' / combo.id} {aside}/")
    binary = Path(args.binary).expanduser()
    _require_binary(binary)
    model = _model_path(args, combo)
    _require_file(model, "model file")
    long_prompts, task_files = _memory_long_prompts(args, combo, mem_dir, binary, model)
    feats = _probe(binary)
    if not _port_free(args.port):
        raise SetupError(_port_busy_message(args.port))
    kvs = _combo_kvs(combo.id)
    # job_meta_<combo>.json records the versions and the other GPU processes before and after
    # the curve (each point records its own check as shared_gpu). A resumed curve (its file
    # exists) is compared with it like a job folder; the resume is added under "resumes"
    uuids = args.gpu_uuids      # () without nvidia-smi: the server gets the GPU number
    meta = {**_version_meta(binary, model),
            "tasks": {"model_id": combo.model.id, "files": task_files},
            "gpus": list(gpus), "gpu_names": _gpu_names(gpus),
            "gpu_uuids": list(uuids), "allow_shared": bool(args.allow_shared),
            "gpu_processes_before": _procs_json(others), "created": _now()}
    record = this_run = meta
    if out.exists():
        record = _read_json_file(meta_path, "memory curve job_meta",
                                 f"It is written when the curve starts: {move_aside}")
        problem = _changed_versions(record, meta, out, move_aside)
        if problem:
            raise SetupError(problem)
        _repo_warning(out, record.get("repo"), meta.get("repo"))
        this_run = {k: meta[k] for k in ("created", "repo", "allow_shared",
                                         "gpu_processes_before")}
        this_run["points_before"] = len(_read_jsonl(out))
        record.setdefault("resumes", []).append(this_run)

    def write_meta() -> None:
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")

    write_meta()
    if others:
        _warn(f"other processes on {_gpu_text(gpus)}: {_describe_procs(others)} (--allow-shared; "
              f"recorded in {meta_path} and as shared_gpu of each point)")
    _say(f"memory-curve: {combo.id} x {', '.join(kv.label for kv in kvs)} x ctx "
         f"{', '.join(map(str, MEMORY_CURVE_CTXS))} on {_gpu_text(gpus)}, one "
         f"{MEMORY_LONG_SCENARIO.value} task of ctx - {CTX_HEADROOM} tokens per point -> {out}")
    if this_run is not meta:
        # memory._settled: started ("ok", "kv_mismatch") or out of memory, long request not
        # "error"
        _say(f"resuming {out}: points recorded \"ok\", \"oom\" or \"kv_mismatch\" whose long "
             "request did not end in \"error\" are kept; the others are measured")
    try:
        points = measure_memory_curve(binary, combo.id, model, kvs, MEMORY_CURVE_CTXS, out,
                                      feats=feats, port=args.port,
                                      log_dir=mem_dir / "logs" / combo.id,
                                      used_mib=None if has_gpu else (lambda: 0),
                                      gpu_procs=lambda: _other_gpu_processes(gpus), gpus=gpus,
                                      uuids=uuids, long_prompts=long_prompts, on_error=_warn)
    finally:
        this_run["gpu_processes_after"] = _procs_json(_other_gpu_processes(gpus))
        write_meta()
    rows = [[p.kv, str(p.ctx), p.status, _fmt(p.idle_mib, "d"), _fmt(p.loaded_mib, "d"),
             _fmt(p.peak_mib, "d"),
             _fmt(p.long_status, "s"), _fmt(p.long_seconds, ".1f"), f"{p.kv_mib:.0f}",
             f"{p.compute_mib:.0f}", f"{p.host_compute_mib or 0:.0f}"]
            for p in points]
    if rows:
        _print_table(["kv", "ctx", "status", "idle MiB", "loaded MiB", "peak MiB", "long",
                      "long s", "KV MiB", "GPU compute MiB", "host compute MiB"], rows)
    # a long request out of memory is a result (the document does not fit), like status "oom"
    bad = [p for p in points if p.status in ("error", "kv_mismatch")
           or p.long_status in ("error", "kv_mismatch")]
    return 1 if bad else 0


def _memory_long_prompts(args: argparse.Namespace, combo: Combo, mem_dir: Path, binary: Path,
                         model: Path) -> tuple[dict[int, tuple[str, int]], dict[str, str]]:
    """The long request of every memory-curve point (design 12-B): ctx -> (prompt,
    prompt_tokens) of the task (MEMORY_LONG_SCENARIO, length ctx - CTX_HEADROOM,
    MEMORY_LONG_DEPTH_IDX, MEMORY_LONG_REP) in the combo model's task files of --tasks-dir,
    checked against their manifest like every job's tasks; and the task files read (name ->
    sha256). SetupError when they are missing (gen-tasks has not run)."""
    lengths = {ctx: ctx - CTX_HEADROOM for ctx in MEMORY_CURVE_CTXS}
    cells = _cells((MEMORY_LONG_SCENARIO,), lengths.values(), (MEMORY_LONG_DEPTH_IDX,),
                   (MEMORY_LONG_REP,))
    job = Job(name=mem_dir.name, phase="memory", combo=combo, scenarios=(MEMORY_LONG_SCENARIO,),
              cells=cells, out_dir=mem_dir, tasks_dir=Path(args.tasks_dir), binary=binary,
              model_path=model, port=args.port)
    try:
        by_length = {t.length: t for t in job.tasks()}
    except SetupError as e:
        raise SetupError(f"memory-curve processes one real {MEMORY_LONG_SCENARIO.value} task of "
                         f"ctx - {CTX_HEADROOM} tokens (depth_idx {MEMORY_LONG_DEPTH_IDX}, rep "
                         f"{MEMORY_LONG_REP}) at each ctx: {e}") from None
    prompts = {ctx: (by_length[n].prompt, by_length[n].prompt_tokens) for ctx, n in lengths.items()}
    return prompts, dict(sorted(job._task_files.items()))


def cmd_bundle(args: argparse.Namespace) -> int:
    run_dir = Path(args.results_dir) / args.run_id
    if not run_dir.is_dir():
        _err(f"{run_dir} not found")
        return 2
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"memcliff_{args.run_id}.tar.gz"
    tasks_dir = Path(args.tasks_dir)
    manifests = sorted(tasks_dir.glob(f"*/{MANIFEST}"))
    task_files = sorted(tasks_dir.glob("*/*.jsonl")) if args.with_tasks else []
    with tarfile.open(out, "w:gz") as tar:
        tar.add(run_dir, arcname=f"results/{args.run_id}")
        for f in manifests + task_files:
            tar.add(f, arcname=f"tasks/{f.parent.name}/{f.name}")
    _say(f"wrote {out} ({out.stat().st_size / 2**20:.1f} MiB, {len(manifests)} task manifests"
         f"{f', {len(task_files)} task files' if task_files else ''})")
    _say(f"sha256 {_sha256_file(out)}  (compare with `sha256sum {out.name}` after copying)")
    return 0


def _fmt(value, spec: str = ".3f") -> str:
    return "-" if value is None else format(value, spec)


def cmd_analyze(args: argparse.Namespace) -> int:
    from memcliff import analysis   # pandas/scipy only for this command

    out = Path(args.out) if args.out else Path("analysis") / args.run_id
    try:
        summary = analysis.analyze_run(Path(args.results_dir), args.run_id, Path(args.tasks_dir),
                                       out, tuple(args.remeasure_run_id))
    except analysis.AnalysisError as e:
        _err(str(e))
        return 2
    data = summary["data"]["totals"]
    _say(f"analysis of {args.run_id} -> {out}/summary.json (+ CSV tables)")
    _say(f"  trials: {data['n_valid']} valid, {data['n_invalid']} invalid; "
         f"{data['n_oom_cells']} out-of-memory cells; {data['n_reduced_ctx']} at reduced ctx")
    for row in summary["data"]["kv_mismatch"]:
        where = f"{row['run_id']}/{row['job']}"
        _say(f"  kv_mismatch: {row['combo']} {row['kv']} excluded from {where}"
             f"{', taken from ' + row['replaced_by'] + '/' + row['job'] if row['replaced_by'] else ' (no re-measure)'}")
    for flag in summary["versions"]["flags"]:
        _warn(flag)
    conf = summary["confirmatory"]
    _say(f"confirmatory tests (C1, exact sign-flip test over the 25 slots (depth, rep), slot "
         f"bootstrap 95 % interval; Holm over the {conf['n_evaluable']} evaluable of "
         f"{conf['n_tests']}, alpha 0.05):")
    verdicts = {"supported": "supported", "not supported": "not supported",
                "not evaluable": "평가 불가 / not evaluable"}
    for t in conf["tests"]:
        verdict = verdicts[t["verdict"]]
        at = ", ".join(map(str, t["ctx_mismatch_lengths"]))
        dropped = (f"({t['dropped_oom']} out of memory, {t['dropped_ctx_mismatch']} at another "
                   f"ctx{f' ({at})' if at else ''}, {t['dropped_invalid_or_missing']} "
                   f"invalid/missing)")
        effect = (f"diff {_fmt(t['diff'])} [{_fmt(t['diff_ci_low'])}, {_fmt(t['diff_ci_high'])}], "
                  f"p {_fmt(t['p'], '.3g')}, Holm p {_fmt(t['p_holm'], '.3g')} -> {verdict}")
        if "n_quads" in t:      # H3: interaction of quads
            _say(f"  {t['hypothesis']} {t['contrast']}: quads {t['n_quads']}/{t['n_expected']} "
                 f"{dropped}, {t['n_slots']} slots, drop {t['scen_x']} {_fmt(t['drop_x'])} "
                 f"{t['scen_y']} {_fmt(t['drop_y'])}, {effect}")
            continue
        _say(f"  {t['hypothesis']} {t['cond_a']} vs {t['cond_b']}: pairs {t['n_pairs']}/"
             f"{t['n_expected']} {dropped}, {t['n_slots']} slots, b {t['b']} c {t['c']}, {effect}")
        _say(f"      McNemar p over the pairs {_fmt(t['p_pairs_mcnemar'], '.3g')}: "
             f"{analysis.MCNEMAR_REFERENCE}")
    judged, every = summary["h1_judged"], summary["h1_all"]
    first = judged["curves"][0]
    where = "; ".join(f"{c['kv']} {c['from_length']} -> {c['to_length']}"
                      for c in judged["curves"] if c["cliff"])
    _say(f"H1 (judged on {first['combo']} {first['scenario']} "
         f"{' and '.join(c['kv'] for c in judged['curves'])}): cliff in "
         f"{judged['n_with_cliff']} of {judged['n_measured']} measured"
         + (f" ({where})" if where else ""))
    _say(f"H1 (descriptive): cliff in {every['n_with_cliff']} of {every['n_curves']} C1 curves "
         "of the core phases")
    drops = summary["cliff_sensitivity"]
    _say(f"cliff drop sensitivity (post hoc, descriptive; H1 is judged at "
         f"{drops['registered_drop']:g}): "
         + "; ".join(f"{b['drop']:g}: judged {b['h1_judged_n_with_cliff']} of "
                     f"{b['h1_judged_n_measured']}, core {b['h1_all_n_with_cliff']} of "
                     f"{b['h1_all_n_curves']}" for b in drops["by_drop"]))
    sens = summary["h3_sensitivity"]
    if sens["n_quads"]:
        agree = {True: "yes", False: "no", None: "- (registered H3 not evaluable)"}
        _say(f"H3 sensitivity (exploratory, quads where f16-f16 got S3 and S3c right): "
             f"{sens['cond_a']} vs {sens['cond_b']}, quads {sens['n_quads']}/"
             f"{sens['n_quads_complete']}, diff {_fmt(sens['diff'])} [{_fmt(sens['diff_ci_low'])}, "
             f"{_fmt(sens['diff_ci_high'])}], p {_fmt(sens['p'], '.3g')}; scale dependent: "
             f"{agree[sens['scale_dependent']]}")
    eight = summary["eight_bit"]
    if eight:
        _say(f"8-bit (exploratory): f16-f16 - q8_0-q8_0, S1+S2+S3, pairs {eight['n_pairs']}, "
             f"diff {_fmt(eight['diff'])} [{_fmt(eight['diff_ci_low'])}, "
             f"{_fmt(eight['diff_ci_high'])}] -> {eight['verdict']} (upper end below "
             f"{eight['margin']}: equivalent)")
    for key, what in (("reproducibility", "rerun, the pair again"),
                      ("split_invariance", "rerun_1gpu, one GPU against the pair")):
        if summary[key]:
            _say(f"{key} ({what}): {summary[key]['same']} of {summary[key]['n']} outputs "
                 "identical")
    fits: dict[tuple, list[dict]] = {}
    for f in summary["fit_lengths"]:
        if f["reserve_gib"] == RESERVE_GIB:
            fits.setdefault((f["combo"], f["kv"]), []).append(f)
    if fits:
        _say(f"fit lengths (computed, document tokens that fit with {RESERVE_GIB} GiB reserve; "
             "outside the measured ctx range: 외삽 / extrapolated):")
    for (combo, kv), rows in fits.items():
        _say(f"  {combo} {kv}: " + ", ".join(
            f"{f['gpu_gib']} GiB {f['doc_length']}"
            + (" (외삽 / extrapolated)" if f["extrapolated"] else "") for f in rows))
    for p in summary["memory"]["long_oom"]:
        _say(f"  long request out of memory: {p['combo']} {p['kv']} ctx {p['ctx']} "
             f"(document {p['length']} tokens): the server starts but cannot process it")
    return 0


def cmd_analyze_posthoc(args: argparse.Namespace) -> int:
    from memcliff import posthoc   # pandas/scipy only for this command

    out = Path(args.out)
    summary = posthoc.analyze_posthoc(Path(args.results_dir), out)
    for line in posthoc.report_lines(summary, out):
        _say(line)
    return 1 if posthoc.has_errors(summary) else 0


def _run_tasks(text: str) -> tuple[str, str]:
    """RUN=TASKS: a run id under --results-dir and its task folder."""
    run_id, sep, tasks_dir = text.partition("=")
    if not sep or not run_id.strip() or not tasks_dir.strip():
        raise argparse.ArgumentTypeError(f"expected RUN=TASKS (e.g. run_post=tasks), got {text!r}")
    return run_id.strip(), tasks_dir.strip()


def cmd_analyze_verify(args: argparse.Namespace) -> int:
    from memcliff import verify   # pandas/scipy only for this command

    out = Path(args.out)
    runs = tuple(args.run) if args.run else verify.DEFAULT_RUNS
    reference = tuple(args.reference) if args.reference else verify.DEFAULT_REFERENCE
    summary = verify.analyze_verify(Path(args.results_dir), out, runs, reference)
    for line in verify.report_lines(summary, out):
        _say(line)
    return 1 if verify.has_errors(summary) else 0


def cmd_export_demo(args: argparse.Namespace) -> int:
    from memcliff import analysis, demo_export   # pandas/scipy only for this command

    runs = tuple(args.run) if args.run else demo_export.DEFAULT_RUNS
    summary = Path(args.summary or demo_export.DEFAULT_SUMMARY)
    vsum = args.verify_summary
    if vsum is None and Path(demo_export.DEFAULT_VERIFY_SUMMARY).is_file():
        vsum = demo_export.DEFAULT_VERIFY_SUMMARY
    out = Path(args.out)
    try:
        data = demo_export.export_demo(Path(args.results_dir), out, runs, summary_path=summary,
                                       verify_summary_path=None if vsum is None else Path(vsum))
    except (demo_export.DemoExportError, analysis.AnalysisError) as e:
        _err(f"export-demo: {e}")
        return 2
    for line in demo_export.report_lines(data, out):
        _say(line)
    return 0


def _note(msg: str) -> None:
    """A progress line on stderr (ask --json keeps stdout for the JSON)."""
    print(msg, file=sys.stderr, flush=True)


def _remote_url_notice(url: str) -> str | None:
    """ask --url: a one-line notice that the whole document goes to that host, or None when
    the host is this machine (localhost, a loopback address)."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    if host == "localhost" or host.endswith(".localhost"):
        return None
    try:
        if ipaddress.ip_address(host).is_loopback:
            return None
    except ValueError:
        pass
    scheme = (parts.scheme or "http").upper()
    plain = ", 암호화 없음" if scheme == "HTTP" else ""
    return f"알림: 문서 전체를 {host or url}의 llama-server로 보냅니다 ({scheme}{plain})"


@contextmanager
def _ask_server(args: argparse.Namespace) -> Iterator[str]:
    """The base URL of the llama-server ask uses: --url as given (nothing started), or one
    started as a condition starts it (server_command at the combo's server ctx, Combo.ctx:
    CTX_SIZE, C6 QWEN_CTX, with --kv, --gpus, --port; slot context and K/V types checked
    after the start, the K/V types again at the end since llama.cpp logs a CUDA fallback at
    the first kernel call) and stopped at the end. Its log goes to a temporary file (the start
    error shows its tail)."""
    if args.url:
        yield args.url.rstrip("/")
        return
    combo = next(c for c in COMBOS.values() if c.model.id == args.model_id)
    binary = Path(args.binary).expanduser()
    _require_binary(binary)
    model = _model_path(args, combo)
    _require_file(model, "model file")
    feats = _probe(binary)
    if not _port_free(args.port):
        raise SetupError(_port_busy_message(args.port))
    fd, log = tempfile.mkstemp(prefix="memcliff_ask_", suffix=".log")
    os.close(fd)
    gpus = tuple(args.gpus or ())
    cmd = server_command(binary, model, args.kv, combo.ctx, args.port, feats, gpus=gpus)
    with LlamaServer(cmd, Path(log), args.port,
                     env=server_env(gpus=gpus, uuids=getattr(args, "gpu_uuids", ()))) as srv:
        _note(f"llama-server 시작: {model.name}, KV {args.kv.label}, ctx {combo.ctx} "
              f"(로그 {log})")
        info = srv.start()
        check_ctx(info, combo.ctx)
        check_kv(info, args.kv)
        yield f"http://127.0.0.1:{args.port}"
        check_kv(parse_server_log(srv.read_log()), args.kv)


def cmd_ask(args: argparse.Namespace) -> int:
    from memcliff import ask   # pandas/scipy (memcliff.verify) only for this command
    from memcliff.posthoc import ROTATION_OFF, rotation_of
    from memcliff.verify import load_reliable_table

    if args.url and args.gpus is not None:
        _err("--url uses a llama-server already running: leave --gpus out")
        return 2
    if not args.url and (args.model_id is None or args.kv is None):
        _err("ask starts llama-server with --model-id ID --kv K-V (or give --url URL of one "
             "already running)")
        return 2
    path = Path(args.doc)
    if not path.is_file():
        raise SetupError(f"document not found: {path}")
    try:
        document = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as e:
        raise SetupError(f"{path} is not UTF-8 text ({e})") from None
    reliable = load_reliable_table()
    notice = _remote_url_notice(args.url) if args.url else None
    if notice:
        _note(notice)
    if not args.url and rotation_of({"env_vars": dict(os.environ)}) == ROTATION_OFF:
        reliable = None     # run1's reliable lengths were measured with rotation on
        _note(f"{ROTATION_OFF_VAR}가 켜져 있어(회전 끔) 3단계 길이는 표시하지 않습니다")
    run = ask.ask_split if args.split else ask.ask
    try:
        with _ask_server(args) as base_url:
            report = run(document, args.question, args.kind, tok=ServerTokenizer(base_url),
                         post=LOCAL_HTTP.post, base_url=base_url, model_id=args.model_id,
                         kv=args.kv.label if args.kv else None, reliable=reliable,
                         own_server=not args.url, progress=_note)
    except ask.AskError as e:
        _err(str(e))
        return 2
    except KVMismatch as e:
        _err(f"the K/V cache is not the requested {args.kv.label}, so the answer is not of that "
             f"setting: {e}")
        return 2
    except requests.RequestException as e:
        _err(f"llama-server did not answer ({args.url or f'port {args.port}'}): {e}")
        return 2
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    else:
        for line in ask.report_lines(report):
            _say(line)
    return 0


def _refuse_relabelling(model_dir: Path, todo: Sequence[Scenario], model_id: str) -> None:
    """SetupError if gen-tasks would keep task files (the *.jsonl it does not rebuild) whose
    manifest names an older generator: the manifest it writes would call them current. A
    missing or unreadable manifest (gen-tasks cut off before writing it) is not judged."""
    rebuilt = {f"{sc.value}.jsonl" for sc in todo}
    kept = [p for p in model_dir.glob("*.jsonl") if p.name not in rebuilt]
    if not kept:
        return
    try:
        manifest = json.loads((model_dir / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    stale = _generator_problem(manifest, model_id) if isinstance(manifest, dict) else None
    if stale:
        raise SetupError(stale)


def _refuse_other_task_set(model_dir: Path, seed: int, doc_shift: int) -> None:
    """SetupError if model_dir's manifest was written for another seed or doc_shift (keys
    absent: SEED and 0): one folder holds one task set, --force included. A missing or
    unreadable manifest is not judged (as in _refuse_relabelling)."""
    try:
        manifest = json.loads((model_dir / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if not isinstance(manifest, dict):
        return
    built = (manifest.get(MANIFEST_SEED, SEED), manifest.get(MANIFEST_DOC_SHIFT, 0))
    if built != (seed, doc_shift):
        raise SetupError(f"{model_dir} was built with seed {built[0]}, doc_shift {built[1]}; "
                         "use another --tasks-dir")


def cmd_gen_tasks(args: argparse.Namespace) -> int:
    combo = next(c for c in COMBOS.values() if c.model.id == args.model_id)
    scenarios = args.scenarios or _model_scenarios(args.model_id)
    lengths = args.lengths or LENGTHS
    if not 1 <= args.reps <= REPS:
        _err(f"--reps must be 1..{REPS}")
        return 2
    if args.doc_shift < 0:
        _err("--doc-shift must be 0 or more")
        return 2
    model_dir = Path(args.tasks_dir) / args.model_id
    _refuse_other_task_set(model_dir, args.seed, args.doc_shift)
    todo = [sc for sc in scenarios
            if args.force or not (model_dir / f"{sc.value}.jsonl").exists()]
    _refuse_relabelling(model_dir, todo, args.model_id)
    for sc in scenarios:
        if sc not in todo:
            _say(f"{model_dir / f'{sc.value}.jsonl'} exists; kept (--force rebuilds it)")
    if todo:
        log_lines = None
        if Scenario.S6 in todo:
            log_path = Path(args.logs)
            if not log_path.is_file():
                raise SetupError(f"S6 needs a log file: {log_path} not found (run "
                                 "scripts/fetch_data.sh logs, pass --logs PATH, or leave S6 "
                                 "out with --scenarios)")
            log_lines = load_log_lines(log_path, args.log_lines)
            if not log_lines:
                raise SetupError(f"{log_path} has no lines")
        sysmon_log = None
        if Scenario.S8 in todo:
            sysmon_path = Path(args.sysmon)
            fetch = "run scripts/fetch_data.sh sysmon"
            if not sysmon_path.is_file():
                raise SetupError(f"S8 needs the Sysmon CSV: {sysmon_path} not found ({fetch}, "
                                 "pass --sysmon PATH, or leave S8 out with --scenarios)")
            try:
                sysmon_log = load_sysmon(sysmon_path)
            except ValueError as e:   # not the pinned file
                raise SetupError(f"{e}; {fetch} for the pinned file") from None
        essays = load_corpus(Path(args.essays))   # S6, S8 documents need none, build_tasks does
        if not essays:
            raise SetupError(f"no essays (*.txt) in {args.essays}: run scripts/fetch_data.sh essays")
        binary = Path(args.binary).expanduser()
        _require_binary(binary)
        model = _model_path(args, combo)
        _require_file(model, "model file")
        feats = _probe(binary)
        if not _port_free(args.port):
            raise SetupError(_port_busy_message(args.port))
        model_dir.mkdir(parents=True, exist_ok=True)
        cmd = server_command(binary, model, F16, GEN_TASKS_CTX, args.port, feats, gpus=args.gpus)
        with LlamaServer(cmd, model_dir / "gen_tasks_server.log", args.port,
                         env=server_env(gpus=args.gpus, uuids=args.gpu_uuids)) as srv:
            _say(f"starting llama-server with {model} (tokenizer only)")
            srv.start()
            tok = ServerTokenizer(f"http://127.0.0.1:{args.port}")
            for sc in todo:
                t0 = time.monotonic()
                _say(f"building {sc.value}: lengths {', '.join(map(str, lengths))}, "
                     f"{len(DEPTHS)} depths, {args.reps} reps")
                refit: list[str] = []
                tasks = build_tasks(args.model_id, (sc,), essays, tok, lengths=lengths,
                                    reps=args.reps, log_lines=log_lines, seed=args.seed,
                                    doc_shift=args.doc_shift, sysmon=sysmon_log,
                                    on_refit=refit.append)
                path = model_dir / f"{sc.value}.jsonl"
                part = path.with_name(path.name + ".part")
                sha = write_tasks(tasks, part)
                os.replace(part, path)   # never leave a half-written file under the final name
                _say(f"  {path}: {len(tasks)} tasks, sha256 {sha[:16]}, "
                     f"{time.monotonic() - t0:.0f} s")
                if refit:   # S6 only (docs/posthoc_plan.md, 5차 실험): record these keys
                    _say(f"  {sc.value}: {len(refit)} of {len(tasks)} tasks fitted by cutting "
                         f"an edge line: {', '.join(refit)}")
    manifest = (_write_manifest(model_dir, args.seed, args.doc_shift) if model_dir.is_dir()
                else {})
    _say(f"{model_dir / MANIFEST}: {len(manifest)} files, generator {TASKS_GENERATOR}")
    return 0


# ---------------------------------------------------------------- check / env.json
def _cmd_output(cmd: list[str]) -> str | None:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    out = (r.stdout + r.stderr).strip()
    return out if r.returncode == 0 and out else None


def _gpu_info() -> list[dict] | None:
    if not memory.nvidia_smi_available():
        return None
    out = _cmd_output([memory.SMI, "--query-gpu=index,name,memory.total,driver_version",
                       "--format=csv,noheader,nounits"])
    if out is None:
        return None
    gpus = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 4:
            gpus.append({"index": parts[0], "name": parts[1], "memory_total_mib": parts[2],
                         "driver_version": parts[3]})
    return gpus


def _build_options(build_dir: Path) -> dict | None:
    cache = build_dir / "CMakeCache.txt"
    if not cache.is_file():
        return None
    found: dict[str, str] = {}
    for line in cache.read_text(errors="replace").splitlines():
        if line.startswith(("#", "//")) or "=" not in line or ":" not in line.split("=", 1)[0]:
            continue
        name_type, value = line.split("=", 1)
        name = name_type.split(":", 1)[0]
        if name in BUILD_OPTIONS:
            found[name] = value
    return {name: found.get(name) for name in BUILD_OPTIONS}


def _llama_source(src_dir: Path) -> dict | None:
    if not (src_dir / ".git").exists():
        return None
    return {"dir": str(src_dir), "commit": _git_out("rev-parse", "HEAD", cwd=src_dir),
            "describe": _git_out("describe", "--tags", "--always", cwd=src_dir)}


def _model_files(args: argparse.Namespace) -> dict[str, Path]:
    if args.model_path:
        p = Path(args.model_path).expanduser()
        return {p.name: p}
    models = Path(args.models).expanduser()
    return {c.model.gguf_file: models / c.model.gguf_file for c in COMBOS.values()}


def _essays_digest(essay_dir: Path) -> dict:
    """Same digest as scripts/fetch_data.sh: sha256 of `sha256sum *.txt` (C-locale order)."""
    files = sorted(essay_dir.glob("*.txt"), key=lambda p: p.name.encode())
    listing = "".join(f"{_sha256_file(p)}  {p.name}\n" for p in files)
    return {"dir": str(essay_dir), "files": len(files),
            "sha256": hashlib.sha256(listing.encode()).hexdigest()}


def _disk_free_gib(path: Path) -> float | None:
    p = path.resolve()
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        return round(shutil.disk_usage(p).free / 2**30, 1)
    except OSError:
        return None


def _missing_inputs(args: argparse.Namespace) -> list[str]:
    problems = []
    binary = Path(args.binary).expanduser()
    if not (binary.is_file() and os.access(binary, os.X_OK)):
        problems.append(f"llama-server not found or not executable: {binary}")
    for path in _model_files(args).values():
        if not path.is_file():
            problems.append(f"model file missing: {path}")
    if not any(Path(args.essays).glob("*.txt")):
        problems.append(f"no essays (*.txt) in {args.essays}: run scripts/fetch_data.sh essays")
    return problems


def _collect_env(args: argparse.Namespace) -> dict:
    """Best-effort environment record; a value that cannot be read is null."""
    binary = Path(args.binary).expanduser()
    build_dir = (Path(args.llama_build_dir).expanduser() if args.llama_build_dir
                 else binary.resolve().parent.parent)
    try:
        feats = asdict(probe_features(binary))
    except (OSError, subprocess.SubprocessError, ValueError):
        feats = None
    models = {}
    for name, path in _model_files(args).items():
        if path.is_file():
            _say(f"hashing {path} ...")
            models[name] = {"path": str(path), "bytes": path.stat().st_size,
                            "sha256": _sha256_file(path)}
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    gpus = tuple(getattr(args, "gpus", None) or ())
    try:
        names = memory.gpu_names(gpus)
    except (OSError, subprocess.SubprocessError, ValueError):
        names = None
    return {
        "created": _now(),
        "run_id": args.run_id,
        "gpu": _gpu_info(),
        "gpus": list(gpus),            # selected with --gpus (or the only GPU); [] = none
        "gpu_names": names,
        "llama_server_version": _cmd_output([str(binary), "--version"]),
        "llama_cpp_version": LLAMA_CPP_VERSION_FILE.read_text().strip(),
        "llama_cpp_source": _llama_source(build_dir.parent),
        "build_dir": str(build_dir),
        "build_options": _build_options(build_dir),
        "server_features": feats,
        "binary": str(binary),
        "models": models,
        "essays": _essays_digest(Path(args.essays)),
        "python": sys.version,
        "packages": packages,
        "platform": platform.platform(),
        "repo": _repo_state(),
        "disk_free_gib": _disk_free_gib(Path(args.results_dir)),
        "env_vars": _env_vars(),
        "nvidia_smi_available": memory.nvidia_smi_available(),
    }


def _cmake_on(value) -> bool:
    return str(value).strip().upper() in {"ON", "1", "TRUE", "YES", "Y"}


def _env_problems(env: dict) -> list[str]:
    problems = []
    if not env.get("llama_server_version"):
        problems.append("`llama-server --version` failed")
    if env.get("server_features") is None:
        problems.append("could not read `llama-server --help` (or it lacks `--flash-attn on|off`)")
    opts = env.get("build_options")
    if opts is None:
        problems.append(f"no CMakeCache.txt in {env.get('build_dir')}: cannot verify the "
                        "llama.cpp build options (pass --llama-build-dir)")
    elif _cmake_on(opts.get("GGML_CUDA")):
        fa = opts.get("GGML_CUDA_FA")
        if fa is not None and not _cmake_on(fa):
            problems.append(f"the CUDA build has GGML_CUDA_FA={fa}: no FlashAttention CUDA "
                            "kernels, so `-fa on` cannot run on the GPU as the experiment "
                            "requires. Rebuild with scripts/build_llamacpp.sh --clean")
        have = {q.strip().lower() for q in (opts.get("GGML_CUDA_FA_QUANTS") or "").split(";")}
        if _cmake_on(opts.get("GGML_CUDA_FA_ALL_QUANTS")):   # deprecated alias of "all"
            have.add("all")
        missing = [] if "all" in have else [q for q in REQUIRED_FA_QUANTS if q not in have]
        if missing:
            problems.append(f"the CUDA build lacks the FlashAttention K/V combinations "
                            f"{', '.join(missing)} (GGML_CUDA_FA_QUANTS="
                            f"{opts.get('GGML_CUDA_FA_QUANTS')}); llama.cpp would silently "
                            "convert them to f16. Rebuild with scripts/build_llamacpp.sh")
        if env.get("nvidia_smi_available") is False:
            problems.append("the llama.cpp build is a CUDA build (GGML_CUDA=ON) but nvidia-smi "
                            "was not found: GPU memory and other GPU processes could not be "
                            "recorded. Put nvidia-smi on PATH (ask the administrator) and run "
                            "check again")
    # several visible GPUs without --gpus never get here: _resolve_gpus refuses them first
    src, pinned = env.get("llama_cpp_source"), env.get("llama_cpp_version")
    if src and src.get("describe") and pinned and src["describe"] != pinned:
        problems.append(f"llama.cpp source {src.get('dir')} is at {src['describe']}, expected "
                        f"{pinned} (memcliff/LLAMA_CPP_VERSION); rebuild with "
                        "scripts/build_llamacpp.sh")
    return problems


def cmd_check(args: argparse.Namespace) -> int:
    problems = list(_missing_inputs(args))
    if shutil.which("git") is None:     # on the server git comes only with the conda env
        problems.append(GIT_MISSING)
    env = _collect_env(args)
    problems += _env_problems(env)
    procs: list[tuple[int, str, int]] | None = None     # None: unknown
    if memory.nvidia_smi_available():
        try:   # only the selected GPUs: another pair's processes do not share them
            procs = memory.other_gpu_processes(own_pids={os.getpid()},
                                               indices=tuple(args.gpus) or None)
        except (OSError, subprocess.SubprocessError, ValueError) as e:
            problems.append(f"could not list GPU processes with nvidia-smi: {e}")
    env["gpu_processes"] = _procs_json(procs)
    env["shared_gpu"] = _shared_flag(procs)
    if procs and not args.allow_shared:
        problems.append(f"other processes are using {_gpu_text(args.gpus)}: "
                        f"{_describe_procs(procs)}. The GPUs must be used alone during "
                        "measurements (stop them, or pass --allow-shared to go on anyway; "
                        "conditions record shared_gpu)")
    env["problems"] = problems
    run_dir = Path(args.results_dir) / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    out = _fresh_path(run_dir / f"env-{_utc_stamp()}.json")   # every check is kept
    out.write_text(json.dumps(env, indent=2, ensure_ascii=False) + "\n")
    shutil.copyfile(out, run_dir / "env.json")                 # env.json = the latest check
    _say(f"wrote {out} (and {run_dir / 'env.json'})")
    if problems:
        for p in problems:
            _err(p)
        _err("check FAILED")
        return 1
    _say("check OK")
    return 0


# ---------------------------------------------------------------- argument parsing
def _parse_kv(label: str) -> KVSpec:
    parts = label.strip().split("-")
    if len(parts) != 2 or not all(p in KV_TYPES for p in parts):
        raise argparse.ArgumentTypeError(
            f"bad KV condition {label!r}: expected K-V with types from {', '.join(sorted(KV_TYPES))}")
    return KVSpec(*parts)


def _kv_list(text: str) -> tuple[KVSpec, ...]:
    kvs = tuple(_parse_kv(x) for x in text.split(",") if x.strip())
    if not kvs:
        raise argparse.ArgumentTypeError("no KV condition given")
    return kvs


def _length_list(text: str) -> tuple[int, ...]:
    try:
        values = tuple(int(x) for x in text.split(",") if x.strip())
    except ValueError:
        raise argparse.ArgumentTypeError(f"bad length list {text!r}") from None
    if not values or any(n not in LENGTHS for n in values):
        raise argparse.ArgumentTypeError(f"lengths must be from {', '.join(map(str, LENGTHS))}")
    return values


def _length(text: str) -> int:
    values = _length_list(text)
    if len(values) != 1:
        raise argparse.ArgumentTypeError(f"one length from {', '.join(map(str, LENGTHS))}")
    return values[0]


def _scenario_list(text: str) -> tuple[Scenario, ...]:
    try:
        return tuple(Scenario(x.strip()) for x in text.split(",") if x.strip())
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"scenarios must be from {', '.join(s.value for s in Scenario)}") from None


def _seconds(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = 0.0
    if not value > 0 or value == float("inf"):
        raise argparse.ArgumentTypeError(f"bad number of seconds {text!r}: a number above 0, "
                                         "e.g. 3600")
    return value


def _phase_list(text: str) -> tuple[int, ...]:
    numbers = [p.number for p in PHASES]
    try:
        values = tuple(int(x) for x in text.split(","))
    except ValueError:
        values = ()
    if not values or any(n not in numbers for n in values) or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError(
            f"bad phase list {text!r}: different phase numbers from "
            f"{', '.join(map(str, numbers))}, comma-separated, in the order to run them, e.g. 2,3")
    return values


def _gpu_number(text: str) -> int:
    try:
        n = int(text)
    except ValueError:
        n = -1
    if n < 0:
        raise argparse.ArgumentTypeError(f"bad GPU number {text!r}: a number as nvidia-smi "
                                         "shows it, e.g. 0")
    return n


def _gpu_list(text: str) -> tuple[int, ...]:
    try:
        gpus = tuple(_gpu_number(x) for x in text.split(","))
    except argparse.ArgumentTypeError:
        gpus = ()
    if not gpus or len(set(gpus)) != len(gpus):
        raise argparse.ArgumentTypeError(f"bad GPU list {text!r}: different GPU numbers as "
                                         "nvidia-smi shows them, comma-separated, e.g. 0,1")
    return gpus


def _parser() -> argparse.ArgumentParser:
    paths = argparse.ArgumentParser(add_help=False)
    paths.add_argument("--results-dir", default="results", help="default: results")
    paths.add_argument("--run-id", default=REGISTERED_RUN_ID,
                       help=f"results/<run-id>/ (default: {REGISTERED_RUN_ID})")
    paths.add_argument("--tasks-dir", default=DEFAULT_TASKS_DIR,
                       help=f"default: {DEFAULT_TASKS_DIR}")
    server = argparse.ArgumentParser(add_help=False)
    server.add_argument("--binary", default=DEFAULT_BINARY,
                        help=f"llama-server (default: {DEFAULT_BINARY})")
    server.add_argument("--models", default=DEFAULT_MODELS,
                        help=f"folder with the GGUF files of config.COMBOS (default: {DEFAULT_MODELS})")
    server.add_argument("--model-path", default=None,
                        help="use this GGUF instead of the combo's file (home smoke run)")
    server.add_argument("--port", type=int, default=DEFAULT_PORT,
                        help=f"llama-server port (default: {DEFAULT_PORT})")
    resume = argparse.ArgumentParser(add_help=False)     # the commands that run conditions
    resume.add_argument("--allow-reduced-ctx", action="store_true",
                        help=f"if llama-server is out of memory at the combo's server ctx "
                             f"({CTX_SIZE}, C6 {QWEN_CTX}), start it "
                             "smaller and run the lengths that fit (the old ladder; their trials "
                             "pair with nothing at full ctx). Default: the condition ends "
                             "\"oom\" with nothing run smaller, and the same command tries it "
                             "again")
    resume.add_argument("--retry-oom", action="store_true",
                        help="with --allow-reduced-ctx only: also retry the lengths an earlier "
                             "run of a condition recorded as out of memory (default: they stay "
                             "unmeasured)")
    resume.add_argument("--request-timeout", type=_seconds, default=REQUEST_TIMEOUT_S,
                        metavar="SECONDS",
                        help=f"time limit of one trial's request (default: {REQUEST_TIMEOUT_S:g}); "
                             "recorded in job_meta.json, not compared on resume")
    gpus = argparse.ArgumentParser(add_help=False)
    gpus.add_argument("--gpus", type=_gpu_list, default=None, metavar="LIST",
                      help="GPUs for llama-server, numbered as nvidia-smi shows them, e.g. 0,1 "
                           "(two or more: layers split evenly). Needed when several GPUs are "
                           "visible; default: the only GPU")

    p = argparse.ArgumentParser(prog="python -m memcliff",
                                description="Memory Cliff experiment commands (docs/runbook.md)")
    sub = p.add_subparsers(dest="command", required=True, metavar="command")

    c = sub.add_parser("check", parents=[paths, server, gpus],
                       help="record env.json, check inputs")
    c.add_argument("--allow-shared", action="store_true", help="pass despite other GPU processes")
    c.add_argument("--llama-build-dir", default=None,
                   help="llama.cpp build folder with CMakeCache.txt (default: <binary>/../..)")
    c.add_argument("--essays", default="data/essays")
    c.set_defaults(func=cmd_check)

    g = sub.add_parser("gen-tasks", parents=[paths, server, gpus],
                       help="build the task files of a model")
    g.add_argument("--model-id", required=True,
                   choices=sorted({c.model.id for c in COMBOS.values()}))
    g.add_argument("--lengths", type=_length_list, default=None,
                   help="comma list (default: all); fewer only for a home check, or "
                        "2048,4096,8192,16384 for C6 (phases 23-24)")
    g.add_argument("--reps", type=int, default=REPS, help=f"default {REPS}; fewer only for a home check")
    g.add_argument("--scenarios", type=_scenario_list, default=None,
                   help="comma list (default: every scenario the model's phases use)")
    g.add_argument("--essays", default="data/essays")
    g.add_argument("--logs", default="data/logs/openssh.log", help="log file for S6")
    g.add_argument("--log-lines", type=int, default=DEFAULT_LOG_LINES,
                   help=f"use the first N lines of the log (default: {DEFAULT_LOG_LINES})")
    g.add_argument("--sysmon", default=SYSMON_PATH, help="Sysmon CSV for S8")
    g.add_argument("--force", action="store_true", help="rebuild existing scenario files")
    g.add_argument("--seed", type=int, default=SEED,
                   help=f"needle seed (default {SEED}); another one only for a replication "
                        "task set in its own --tasks-dir")
    g.add_argument("--doc-shift", type=int, default=0,
                   help="start every essay document this many sources later (default 0; "
                        "S6 log documents do not move)")
    g.set_defaults(func=cmd_gen_tasks)

    d = sub.add_parser("dry-run", parents=[paths, server, resume, gpus],
                       help="short end-to-end run")
    d.add_argument("--combo", choices=sorted(COMBOS), default="C1",
                   help="model and KV conditions of this combo (default: C1); results go to "
                        "dry_run (C1) or dry_run_<combo>")
    d.add_argument("--kvs", type=_kv_list, default=None,
                   help="comma list of K-V conditions (default: the combo's phase conditions)")
    d.add_argument("--capture-fallback", action="store_true",
                   help=f"add {CAPTURE_KV.label} to capture the FlashAttention fallback warning")
    d.set_defaults(func=cmd_dry_run)

    cc = sub.add_parser("copy-check", parents=[paths, server, resume, gpus],
                        help="design 6-5 copy ability check")
    cc.set_defaults(func=cmd_copy_check)

    r = sub.add_parser("run", parents=[paths, server, resume, gpus],
                       help="run one phase, or a list of phases one after the other")
    which = r.add_mutually_exclusive_group(required=True)
    which.add_argument("--phase", type=int, choices=[ph.number for ph in PHASES],
                       help="one phase of config.PHASES (design 12-D: 1-3 core, 4-9 "
                            "optional tiers; 10-29 post-hoc, docs/posthoc_plan.md)")
    which.add_argument("--phases", type=_phase_list, default=None, metavar="LIST",
                       help="phases in the order to run them, comma-separated, e.g. 2,3: each "
                            "runs as with --phase N; a phase already complete is skipped, one "
                            "that ends not ok or cannot start does not stop the list (Ctrl-C "
                            "does); a summary line per phase at the end")
    r.set_defaults(func=cmd_run)

    rr = sub.add_parser("rerun-subset", parents=[paths, server, resume, gpus],
                        help="reproducibility run, 120 trials per KV condition")
    rr.add_argument("--kvs", type=_kv_list, default=None,
                    help="comma list of C1 K-V conditions (default: "
                         f"{','.join(kv.label for kv in RERUN_KVS)}); results go to "
                         f"{RERUN_FOLDER}, or to {RERUN_1GPU_FOLDER} on one GPU (--gpus 0)")
    rr.set_defaults(func=cmd_rerun_subset)

    pc = sub.add_parser("placement-check", parents=[paths, server, resume],
                        help="the longest condition on one GPU pair: memory of each GPU")
    pc.add_argument("--combo", choices=sorted(COMBOS), default=PLACEMENT_COMBO,
                    help=f"default: {PLACEMENT_COMBO}")
    pc.add_argument("--kv", type=_parse_kv, default=F16, help=f"default: {F16.label}")
    pc.add_argument("--length", type=_length, default=PLACEMENT_LENGTH,
                    help=f"document length in tokens (default: {PLACEMENT_LENGTH})")
    pc.add_argument("--gpus", type=_gpu_list, required=True, metavar="LIST",
                    help="the GPU pair, numbered as nvidia-smi shows it, e.g. 0,1")
    pc.set_defaults(func=cmd_placement_check)

    m = sub.add_parser("memory-curve", parents=[paths, server], help="memory curve of one combo")
    m.add_argument("--combo", required=True, choices=sorted(COMBOS),
                   help="C6 is refused: its server ctx (32768) is below the curve's largest "
                        "point, and docs/posthoc_plan.md plans no C6 curve")
    m.add_argument("--gpu", type=_gpu_number, default=None, metavar="N",
                   help="the one GPU to measure on, numbered as nvidia-smi shows it (default 0; "
                        "needed when several GPUs are visible)")
    m.add_argument("--allow-shared", action="store_true", help="measure despite other GPU processes")
    m.add_argument("--allow-no-gpu", action="store_true",
                   help="run without nvidia-smi, every reading 0 (home sanity run only)")
    m.set_defaults(func=cmd_memory_curve)

    b = sub.add_parser("bundle", parents=[paths], help="pack results/<run-id> for the trip home")
    b.add_argument("--out", default=".", help="folder for memcliff_<run-id>.tar.gz (default: .)")
    b.add_argument("--with-tasks", action="store_true",
                   help="also pack tasks/*/*.jsonl (needed once at home for scoring)")
    b.set_defaults(func=cmd_bundle)

    a = sub.add_parser("analyze", parents=[paths],
                       help="score a run and write summary.json and tables (at home)")
    a.add_argument("--remeasure-run-id", action="append", default=[], metavar="ID",
                   help="a later run that re-measured kv_mismatch conditions (repeatable, "
                        "oldest first); only the primary run's kv_mismatch (condition, job "
                        "folder) units and memory curves are taken from it")
    a.add_argument("--out", default=None, help="output folder (default: analysis/<run-id>)")
    a.set_defaults(func=cmd_analyze)

    ph = sub.add_parser("analyze-posthoc",
                        help="the post-hoc comparisons of docs/posthoc_plan.md (at home); exit "
                             "1 if a comparison or the f16 rotation check has status error or a "
                             "post-hoc memory curve cannot be read")
    ph.add_argument("--results-dir", default="results", help="default: results")
    ph.add_argument("--out", default="analysis/posthoc",
                    help="output folder (default: analysis/posthoc)")
    ph.set_defaults(func=cmd_analyze_posthoc)

    v = sub.add_parser("analyze-verify",
                       help="the answer checks of docs/verifier_plan.md on the runs (at home)")
    v.add_argument("--results-dir", default="results", help="default: results")
    v.add_argument("--run", type=_run_tasks, action="append", default=None, metavar="RUN=TASKS",
                   help="a run to test and its task folder (repeatable; default: "
                        "run_post=tasks run_rot=tasks run_rep2=tasks_rep2)")
    v.add_argument("--reference", type=_run_tasks, action="append", default=None,
                   metavar="RUN=TASKS",
                   help="the data the rules were set on, reported apart (repeatable; default: "
                        "run1=tasks)")
    v.add_argument("--out", default="analysis/verify",
                   help="output folder (default: analysis/verify)")
    v.set_defaults(func=cmd_analyze_verify)

    q = sub.add_parser("ask", parents=[server, gpus],
                       help="one question about one document: answer, three checks, evidence "
                            "lines (확인 도우미)")
    q.add_argument("--doc", required=True, metavar="FILE", help="the document (UTF-8 text)")
    q.add_argument("--question", required=True, metavar="TEXT")
    q.add_argument("--kind", required=True, choices=ASK_KINDS,
                   help="the answer is a number (graded as S2), hash (S3), ip (S6) or text (S1). "
                        "The value is extracted as scoring does: number 5-9 digits (digit groups "
                        "joined), hash a run of 8 or more hex digits (one of 32 first), ip an "
                        "IPv4 address only; an answer without one that is not a refusal "
                        "(scoring's refusal patterns) is shown as 값을 뽑지 못함 (check it "
                        "yourself)")
    q.add_argument("--model-id", default=None,
                   choices=sorted({c.model.id for c in COMBOS.values()}),
                   help="the model to start llama-server with (needed without --url)")
    q.add_argument("--kv", type=_parse_kv, default=None,
                   help="K-V cache types, e.g. q4_0-q4_0 (needed without --url)")
    q.add_argument("--url", default=None,
                   help="a llama-server already running, e.g. http://127.0.0.1:8090: nothing is "
                        "started; --model-id and --kv then only name its setting for the "
                        "length check")
    q.add_argument("--split", action="store_true",
                   help="ask on pieces of the document (at most 30,720 tokens each, cut at line "
                        "boundaries, overlapping by at least 512) and compare the answers")
    q.add_argument("--json", action="store_true", help="print the result as JSON")
    q.set_defaults(func=cmd_ask)

    x = sub.add_parser("export-demo",
                       help="the data file of the offline demo page demo/index.html (at home)")
    x.add_argument("--results-dir", default="results", help="default: results")
    x.add_argument("--run", type=_run_tasks, action="append", default=None, metavar="RUN=TASKS",
                   help="a run to show and its task folder (repeatable; default: run1=tasks); "
                        "run1 is shown as 기준 데이터, any other run as 사후 데이터")
    x.add_argument("--summary", default=None, metavar="FILE",
                   help="run1's analyze summary.json, for the fit lengths (default: "
                        "analysis/run1/summary.json)")
    x.add_argument("--verify-summary", default=None, metavar="FILE",
                   help="analyze-verify summary.json whose warning metrics to show (default: "
                        "analysis/verify/summary.json if it exists, else computed here by the "
                        "same functions)")
    x.add_argument("--out", default="demo/data.js", help="default: demo/data.js")
    x.set_defaults(func=cmd_export_demo)
    return p


def _raise_interrupt(signum, frame) -> None:
    raise KeyboardInterrupt(f"signal {signal.Signals(signum).name}")


def _install_signal_handlers() -> dict:
    """SIGTERM and SIGHUP raise KeyboardInterrupt, so `kill <pid>` or a closed terminal stops
    llama-server and the GPU sampler through the same cleanup as Ctrl-C. A signal that is
    already ignored stays ignored (SIGHUP under nohup). Returns the previous handlers."""
    previous: dict = {}
    if threading.current_thread() is not threading.main_thread():
        return previous
    for name in ("SIGTERM", "SIGHUP"):
        sig = getattr(signal, name, None)
        if sig is None or signal.getsignal(sig) is signal.SIG_IGN:
            continue
        previous[sig] = signal.signal(sig, _raise_interrupt)
    return previous


def _restore_signal_handlers(previous: dict) -> None:
    for sig, handler in previous.items():
        signal.signal(sig, signal.SIG_DFL if handler is None else handler)


def _failure_message(command: str, e: Exception) -> str:
    """One paragraph for an unexpected ValueError / OSError: what failed, which file, what to do."""
    if isinstance(e, json.JSONDecodeError):
        what = f"a JSON file could not be read ({e.msg}, line {e.lineno} column {e.colno})"
    else:
        what = f"{type(e).__name__}: {e}"
    filename = getattr(e, "filename", None)
    where = f" File: {filename}." if filename else ""
    return (f"{command} stopped: {what}.{where} Results recorded so far are kept. Check the "
            "file or input named here (a file cut off or edited by hand, a missing or unreadable "
            "file, task files that could not be built), restore or fix it, and run the same "
            "command again; if the cause is not clear, change nothing on the server and send "
            "this message home (docs/runbook.md, 문제 해결)")


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    try:
        args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    except SystemExit as e:  # --help, or a usage error already printed by argparse
        return e.code if isinstance(e.code, int) else 2
    if getattr(args, "retry_oom", False) and not args.allow_reduced_ctx:
        _err(RETRY_OOM_ALONE)
        return 2
    if args.command in GPU_COMMANDS:
        problem = _unified_memory_problem()
        if problem:
            _err(problem)
            return 2
    previous = _install_signal_handlers()
    try:
        _resolve_gpus(args)     # several visible GPUs and no --gpus: SetupError, nothing written
        return args.func(args)
    except (SetupError, ServerStartError, LogParseError) as e:
        _err(str(e))
        return 2
    except KeyboardInterrupt:
        _err("interrupted; run the same command again to resume (recorded trials are skipped)")
        return 130
    except (ValueError, OSError) as e:    # json.JSONDecodeError is a ValueError
        _err(_failure_message(args.command, e))
        return 2
    finally:
        _restore_signal_handlers(previous)
