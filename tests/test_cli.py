"""Tests for the command line (memcliff.cli). No real llama-server or GPU is used."""
from __future__ import annotations

import argparse
import contextlib
import errno
import fcntl
import hashlib
import http.server
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import tarfile
import threading
import time
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import requests

from conftest import SYSMON_TINY, synthetic_sysmon_csv
from memcliff import cli, memory, runner, sysmon
from memcliff import tasks as tasks_mod
from memcliff.cli import main
from memcliff.config import (
    COMBOS, DEFAULT_TASKS_DIR, LENGTHS, MEMORY_CURVE_CTXS, QWEN_CTX, QWEN_LENGTHS,
    REGISTERED_PHASES, REGISTERED_RUN_ID, REPLICATION_DOC_SHIFT, REPLICATION_PHASES,
    REPLICATION_SEED, REPLICATION_TASKS_DIR, ROTATION_OFF_VAR, SEED, KVSpec, Scenario, ctx_ladder,
    trial_key,
)
from memcliff.runner import RunAborted, RunSummary
from memcliff.server import (
    LlamaServer, ServerFeatures, ServerOOM, ServerStartError, parse_server_log,
)
from memcliff.tasks import Task, read_tasks, write_tasks
from memcliff.tokenizer import ServerTokenizer

FIXTURES = Path(__file__).parent / "fixtures"
C1 = COMBOS["C1"]
F16 = KVSpec("f16", "f16")
NO_FEATS = ServerFeatures(False, None)
S1, S2, S3, S3C = Scenario.S1, Scenario.S2, Scenario.S3, Scenario.S3C
V100 = "Tesla V100-SXM2-16GB"


@pytest.fixture(autouse=True)
def _no_nvidia_smi_by_default(monkeypatch):
    """Every test starts on a machine without nvidia-smi, as at home; a test that needs GPUs
    says so (_gpus_visible, _smi_four_v100, or its own patch). Without this the suite fails on
    the GPU server, whose real nvidia-smi lists 4 GPUs (docs/runbook.md runs it there)."""
    monkeypatch.setattr(memory, "nvidia_smi_available", lambda: False)
    # attention rotation on (the variable unset), as every phase but 13 and 14 needs it; a
    # test of those sets it itself
    monkeypatch.delenv(ROTATION_OFF_VAR, raising=False)


def _uuid(i: int) -> str:
    """The uuid of GPU i in tests/fixtures/nvidia_smi_gpus_uuid.csv."""
    return f"GPU-6b1c3f0e-2a4d-4c55-9e10-7f00000000a{i}"


def _gpus_visible(monkeypatch, n: int, name: str = V100) -> None:
    """nvidia-smi present and listing GPUs 0 .. n-1, all of model `name`."""
    monkeypatch.setattr(memory, "nvidia_smi_available", lambda: True)
    monkeypatch.setattr(memory, "visible_gpus", lambda: list(range(n)))
    monkeypatch.setattr(memory, "gpu_names", lambda indices: [name] * len(indices))
    monkeypatch.setattr(memory, "gpu_uuids", lambda indices: [_uuid(i) for i in indices])


def _smi_four_v100(monkeypatch) -> None:
    """The real nvidia-smi parsing on the 4-GPU server's output (uuids of
    tests/fixtures/nvidia_smi_gpus_uuid.csv), with no other compute process."""
    monkeypatch.setattr(memory, "nvidia_smi_available", lambda: True)
    outputs = {"--query-gpu=index,uuid": (FIXTURES / "nvidia_smi_gpus_uuid.csv").read_text(),
               "--query-gpu=index,name": "".join(f"{i}, {V100}\n" for i in range(4)),
               memory.APPS_QUERY: ""}
    monkeypatch.setattr(memory, "_run_smi", lambda args: outputs[args[0]])


# ---------------------------------------------------------------- brief tests
def test_run_refuses_without_committed_preregistration(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: False)
    assert main(["run", "--phase", "1"]) != 0
    assert "preregistration" in capsys.readouterr().err


def test_check_fails_on_shared_gpu(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    # every other check passes, so only the shared GPU can fail it
    monkeypatch.setattr(cli, "_missing_inputs", lambda args: [])
    monkeypatch.setattr(cli, "_collect_env", lambda args: {})
    monkeypatch.setattr(cli, "_env_problems", lambda env: [])
    _gpus_visible(monkeypatch, 1)
    monkeypatch.setattr(memory, "other_gpu_processes", lambda own_pids, indices=None: [(42, "python", 3000)])
    assert main(["check", "--binary", "x", "--models", "y"]) != 0
    err = capsys.readouterr().err
    assert "python" in err and "pid 42" in err


def test_phase_iterates_conditions_in_order(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    seen = []
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    monkeypatch.setattr(cli, "_port_free", lambda port: True)
    monkeypatch.setattr(cli, "_run_one_condition", lambda combo, kv, *a, **k: seen.append(kv.label) or "ok")
    main(["run", "--phase", "3"])
    assert seen == ["q4_0-f16", "f16-q4_0"]


def test_oom_falls_back_to_smaller_ctx():
    tried = []

    def fake_start(ctx):
        tried.append(ctx)
        if ctx > 100352:
            raise ServerOOM("out of memory")

    status = cli._start_with_ladder(fake_start)
    assert tried == [131072, 100352] and status["ctx_used"] == 100352 and status["oom_lengths"] == [129024]


# ---------------------------------------------------------------- ladder
def test_ladder_every_step_oom():
    tried = []

    def fake_start(ctx):
        tried.append(ctx)
        raise ServerOOM("out of memory")

    status = cli._start_with_ladder(fake_start)
    assert tried == list(ctx_ladder())
    assert status["status"] == "oom" and status["ctx_used"] is None
    assert status["oom_lengths"] == list(LENGTHS) and status["server"] is None


def test_ladder_other_start_error_propagates():
    def fake_start(ctx):
        raise ServerStartError("bad model file")

    with pytest.raises(ServerStartError):
        cli._start_with_ladder(fake_start)


def test_ladder_returns_server():
    status = cli._start_with_ladder(lambda ctx: ("srv", ctx))
    assert status == {"status": "ok", "ctx_used": 131072, "oom_lengths": [], "server": ("srv", 131072)}


# ---------------------------------------------------------------- preregistration
def test_preregistration_committed_requires_clean_committed_file(monkeypatch, tmp_path):
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t",
                        "-c", "user.email=t@example.invalid", *args],
                       check=True, capture_output=True)

    git("init", "-q")
    monkeypatch.setattr(cli, "REPO_ROOT", tmp_path)
    prereg = tmp_path / "docs" / "preregistration.md"
    prereg.parent.mkdir()
    prereg.write_text("v1\n")
    assert not cli._preregistration_committed()      # untracked
    git("add", "docs/preregistration.md")
    assert not cli._preregistration_committed()      # staged, not committed
    git("commit", "-q", "-m", "prereg")
    assert cli._preregistration_committed()
    prereg.write_text("v2\n")
    assert not cli._preregistration_committed()      # changed after the commit


# ---------------------------------------------------------------- one condition
KV_LINE = ("I llama_kv_cache: size =   48.00 MiB (  4096 cells,  24 layers,  1/1 seqs), "
           "K ({k}):   24.00 MiB, V ({v}):   24.00 MiB\n")
SLOT_LINE = ("I srv    load_model: initializing, n_slots = 1, n_ctx_slot = {n}, "
             "kv_unified = 'false'\n")
CUDA_FALLBACK = ("W no FlashAttention vector kernel compiled for K/V types q4_0-f16, "
                 "converting K and V to f16 instead (slow)\n")


class World:
    """Fake llama-server processes and a fake runner sharing one state."""

    def __init__(self, max_ctx: int = 131072, log_kv: tuple[str, str] | None = None,
                 crash_at: int | None = None, after_first_log: str = "", crash_log: str =
                 "CUDA error: out of memory\n", request_fail: frozenset = frozenset(),
                 slot_cap: int | None = None):
        self.max_ctx = max_ctx
        self.slot_cap = slot_cap              # llama.cpp caps the slot (e.g. training context)
        self.log_kv = log_kv
        self.crash_at = crash_at
        self.after_first_log = after_first_log
        self.crash_log = crash_log
        self.request_fail = request_fail      # (length, depth_idx) recorded as request failures
        self.start_error: Exception | None = None  # raised by every start while set
        self.servers: list = []
        self.tried: list[int] = []
        self.calls: list[list[int]] = []
        self.stamps: list = []
        self.timeouts: list = []
        world = self

        class FakeServer:
            def __init__(self, cmd, log_path, port, kill_after_s=5.0, env=None):
                self.cmd, self.log_path, self.port = cmd, Path(log_path), port
                self.env = env
                self.ctx = int(cmd[cmd.index("-c") + 1])
                k, v = world.log_kv or (cmd[cmd.index("-ctk") + 1], cmd[cmd.index("-ctv") + 1])
                slot = self.ctx if world.slot_cap is None else min(self.ctx, world.slot_cap)
                self.log = KV_LINE.format(k=k, v=v) + SLOT_LINE.format(n=slot)
                self.stopped = False
                world.servers.append(self)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self.stop()

            def start(self, timeout_s=600):
                world.tried.append(self.ctx)
                if world.start_error is not None:
                    raise world.start_error
                if self.ctx > world.max_ctx:
                    raise ServerOOM("cudaMalloc failed: out of memory")
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                self.log_path.write_text(self.log)
                return parse_server_log(self.log)

            def read_log(self):
                return self.log

            def stop(self):
                self.stopped = True

        self.server_cls = FakeServer

    def run_condition(self, base_url, tasks, combo_id, kv, out_path, post=None, timeout_s=1800.0,
                      after_first=None, stamp=None):
        self.calls.append([t.length for t in tasks])
        self.stamps.append(stamp)
        self.timeouts.append(timeout_s)
        srv = self.servers[-1]
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "a") as f:
            for i, t in enumerate(tasks):
                if i == 0:  # the server logs this at its first kernel call, hook or not
                    srv.log += self.after_first_log
                    if after_first is not None:
                        after_first()
                if t.length == self.crash_at and len(self.calls) == 1:
                    srv.log += self.crash_log
                    raise RunAborted("3 request failures in a row")
                key = trial_key(combo_id, kv.label, t.scenario, t.length, t.depth_idx, t.rep)
                failed = len(self.calls) == 1 and (t.length, t.depth_idx) in self.request_fail
                f.write(json.dumps({"trial": key, "valid": not failed,
                                    "failure": "request" if failed else None,
                                    "output": t.answer,
                                    "tokens_evaluated": None if failed else t.prompt_tokens,
                                    "prompt_per_second": None if failed else 512.0,
                                    **(stamp or {})}) + "\n")
        return RunSummary(len(tasks), 0, 0)


@pytest.fixture
def world(monkeypatch):
    def make(**kw):
        w = World(**kw)
        monkeypatch.setattr(cli, "LlamaServer", w.server_cls)
        monkeypatch.setattr(cli, "run_condition", w.run_condition)
        monkeypatch.setattr(cli, "_port_free", lambda port: True)
        monkeypatch.setattr(memory, "nvidia_smi_available", lambda: False)
        return w
    return make


def _task(sc: Scenario, length: int, d: int = 0, r: int = 0, answer: str = "ans",
          model_id: str = C1.model.id) -> Task:
    return Task(f"{model_id}|{sc.value}|{length}|{d}|{r}", model_id, sc, length, d, r,
                f"prompt {sc.value} {length} {d} {r}", length, answer)


def _job(tmp_path: Path, tasks: list[Task], name: str = "phase1", phase=1) -> cli.Job:
    binary = tmp_path / "llama-server"
    binary.write_text("#!/bin/sh\n")
    binary.chmod(0o755)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUF")
    return cli.Job(name=name, phase=phase, combo=C1,
                   scenarios=tuple(dict.fromkeys(t.scenario for t in tasks)),
                   cells=frozenset(cli._cell(t) for t in tasks),
                   out_dir=tmp_path / "results" / "run1" / name, tasks_dir=tmp_path / "tasks",
                   binary=binary, model_path=model, port=8090, _tasks=list(tasks), _feats=NO_FEATS)


def _status_lines(job: cli.Job) -> list[dict]:
    return [json.loads(line) for line in job.status_path.read_text().splitlines()]


def test_condition_ok_writes_status_line(world, tmp_path):
    w = world()
    job = _job(tmp_path, [_task(S1, 2048), _task(S1, 8192)])
    assert cli._run_one_condition(C1, F16, job) == "ok"
    [rec] = _status_lines(job)
    assert set(rec) == {"phase", "combo", "kv", "status", "ctx_used", "oom_lengths",
                        "shared_gpu", "gpus", "log", "repo_commit", "ts"}
    assert rec["gpus"] == []                  # no GPU selected (CPU at home)
    assert rec["phase"] == 1 and rec["combo"] == "C1" and rec["kv"] == "f16-f16"
    assert rec["status"] == "ok" and rec["ctx_used"] == 131072 and rec["oom_lengths"] == []
    assert rec["shared_gpu"] is None          # this world has no nvidia-smi: unknown
    assert Path(rec["log"]) == job.out_dir / "server_logs" / "C1_f16-f16_ctx131072.log"
    assert w.calls == [[2048, 8192]] and all(s.stopped for s in w.servers)
    cmd = w.servers[0].cmd
    assert cmd[cmd.index("-ctk") + 1] == "f16" and cmd[cmd.index("--port") + 1] == "8090"


def test_status_line_is_fsynced(tmp_path, monkeypatch):
    synced = []
    monkeypatch.setattr(cli.os, "fsync", lambda fd: synced.append(fd))
    cli._append_jsonl(tmp_path / "s" / "status.jsonl", {"status": "ok"})
    assert len(synced) == 1
    assert json.loads((tmp_path / "s" / "status.jsonl").read_text()) == {"status": "ok"}


def test_condition_start_oom_steps_down_and_records_oom_lengths(world, tmp_path):
    w = world(max_ctx=100352)
    job = _job(tmp_path, [_task(S1, 2048), _task(S1, 129024)])
    job.allow_reduced_ctx = True                  # the ladder (--allow-reduced-ctx) from here on
    assert cli._run_one_condition(C1, F16, job) == "ok"
    [rec] = _status_lines(job)
    assert w.tried == [131072, 100352] and w.calls == [[2048]]
    assert rec["ctx_used"] == 100352 and rec["oom_lengths"] == [129024]


def test_condition_every_ctx_oom(world, tmp_path):
    w = world(max_ctx=0)
    job = _job(tmp_path, [_task(S1, 2048), _task(S1, 8192)])
    job.allow_reduced_ctx = True
    assert cli._run_one_condition(C1, F16, job) == "oom"
    [rec] = _status_lines(job)
    assert rec["status"] == "oom" and rec["ctx_used"] is None and rec["oom_lengths"] == [2048, 8192]
    assert w.calls == [] and rec["log"] is not None  # the last attempt's log


def test_mid_run_oom_restarts_one_step_smaller(world, tmp_path):
    # server dies out of memory at 98304 tokens: restart at 100352 for what still fits
    w = world(crash_at=98304)
    job = _job(tmp_path, [_task(S1, 2048), _task(S1, 98304), _task(S1, 129024)])
    job.allow_reduced_ctx = True
    assert cli._run_one_condition(C1, F16, job) == "ok"
    [rec] = _status_lines(job)
    assert w.tried == [131072, 100352]
    assert w.calls == [[2048, 98304, 129024], [98304]]
    assert rec["status"] == "ok" and rec["ctx_used"] == 100352 and rec["oom_lengths"] == [129024]
    assert Path(rec["log"]).name == "C1_f16-f16_ctx100352.log"


def test_mid_run_oom_at_longest_length_marks_it(world, tmp_path):
    w = world(crash_at=129024)
    job = _job(tmp_path, [_task(S1, 2048), _task(S1, 129024)])
    job.allow_reduced_ctx = True
    assert cli._run_one_condition(C1, F16, job) == "ok"
    [rec] = _status_lines(job)
    assert w.tried == [131072] and w.calls == [[2048, 129024]]
    assert rec["ctx_used"] == 131072 and rec["oom_lengths"] == [129024]


def test_run_aborted_without_oom_is_error(world, tmp_path):
    w = world(crash_at=8192, crash_log="E connection reset\n")
    job = _job(tmp_path, [_task(S1, 2048), _task(S1, 8192)])
    assert cli._run_one_condition(C1, F16, job) == "error"
    [rec] = _status_lines(job)
    assert rec["status"] == "error" and "request failures" in rec["detail"]
    assert Path(rec["log"]) == w.servers[0].log_path and w.servers[0].stopped
    assert len(w.servers) == 1  # no restart


def test_fallback_after_first_answer_is_kv_mismatch(world, tmp_path):
    # the CUDA substitution warning appears only at the first kernel call, after /health
    w = world(after_first_log=CUDA_FALLBACK)
    kv = KVSpec("q4_0", "f16")
    job = _job(tmp_path, [_task(S1, 2048), _task(S1, 8192)])
    assert cli._run_one_condition(C1, kv, job) == "kv_mismatch"
    [rec] = _status_lines(job)
    assert rec["status"] == "kv_mismatch" and "fallback" in rec["detail"]
    assert w.servers[0].stopped
    assert not job.answers_path(kv).exists() or job.answers_path(kv).read_text() == ""


def test_slot_context_below_requested_ctx_is_error(world, tmp_path):
    # e.g. a model trained on 32K tokens: llama.cpp caps the slot below -c 131072
    w = world(slot_cap=32768)
    job = _job(tmp_path, [_task(S1, 2048), _task(S1, 129024)])
    assert cli._run_one_condition(C1, F16, job) == "error"
    [rec] = _status_lines(job)
    assert rec["status"] == "error" and rec["detail"].startswith("n_ctx mismatch")
    assert "131072" in rec["detail"] and "32768" in rec["detail"]
    assert w.calls == [] and w.tried == [131072] and all(s.stopped for s in w.servers)
    assert Path(rec["log"]) == w.servers[0].log_path


def test_kv_mismatch_at_start_runs_nothing(world, tmp_path):
    w = world(log_kv=("f16", "f16"))
    job = _job(tmp_path, [_task(S1, 2048)])
    assert cli._run_one_condition(C1, KVSpec("q4_0", "f16"), job) == "kv_mismatch"
    assert w.calls == [] and w.servers[0].stopped


def test_fallback_at_end_of_run_is_kv_mismatch(world, tmp_path, monkeypatch):
    w = world()
    orig = w.run_condition

    def run_then_warn(*a, **k):
        out = orig(*a, **k)
        w.servers[-1].log += CUDA_FALLBACK
        return out

    monkeypatch.setattr(cli, "run_condition", run_then_warn)
    job = _job(tmp_path, [_task(S1, 2048)])
    assert cli._run_one_condition(C1, F16, job) == "kv_mismatch"


def test_capture_condition_ignores_fallback(world, tmp_path):
    w = world(after_first_log=CUDA_FALLBACK)
    job = _job(tmp_path, [_task(S1, 2048)], name="dry_run", phase="dry_run")
    assert cli._run_one_condition(C1, cli.CAPTURE_KV, job, capture=True) == "ok"
    [rec] = _status_lines(job)
    assert rec["phase"] == "dry_run" and rec["fallback_warning"] is True
    assert w.calls == [[2048]]


def test_condition_already_complete_is_skipped(world, tmp_path):
    w = world()
    job = _job(tmp_path, [_task(S1, 2048)])
    cli._run_one_condition(C1, F16, job)
    assert cli._run_one_condition(C1, F16, job) == "ok"
    assert len(w.servers) == 1 and len(_status_lines(job)) == 1


def test_cli_pending_matches_runner_after_cut_line(world, tmp_path, monkeypatch, capsys):
    # the last record was written whole but its newline never was: the CLI counts that trial
    # as pending, as run_condition does, so it is run again instead of the condition being
    # reported complete (and the record then cut away by the next run)
    w = world()
    monkeypatch.setattr(cli, "run_condition", runner.run_condition)    # the real runner
    sent = []

    def post(url, json, timeout):
        sent.append(json["prompt"])
        n = int(json["prompt"].split()[2])          # _task prompts: "prompt S1 <length> <d> <r>"
        return _JsonResponse({"content": "ans", "tokens_evaluated": n, "truncated": False,
                              "timings": {"prompt_per_second": 500.0,
                                          "predicted_per_second": 50.0}})

    monkeypatch.setattr(cli, "_progress_post", lambda label, total: post)
    tasks = [_task(S1, 2048), _task(S1, 8192)]
    job = _job(tmp_path, tasks)
    answers = job.answers_path(F16)
    answers.parent.mkdir(parents=True)
    recs = [json.dumps({"trial": cli._trial(C1, F16, t), "valid": True, "failure": None})
            for t in tasks]
    answers.write_text(recs[0] + "\n" + recs[1])            # the second newline is missing
    assert cli._run_one_condition(C1, F16, job) == "ok"
    assert "1 of 2 trials to run" in capsys.readouterr().out
    assert sent == [tasks[1].prompt] and len(w.servers) == 1
    lines = answers.read_text().splitlines(keepends=True)
    assert len(lines) == 2 and all(line.endswith("\n") for line in lines)
    redone = json.loads(lines[1])
    assert redone["trial"] == cli._trial(C1, F16, tasks[1]) and redone["valid"] is True


def test_no_nvidia_smi_means_no_sampler_and_unknown_sharing(world, tmp_path, monkeypatch):
    world()

    def no_sampler(*a, **k):
        raise AssertionError("GpuSampler must not be used without nvidia-smi")

    monkeypatch.setattr(cli, "GpuSampler", no_sampler)
    monkeypatch.setattr(memory, "other_gpu_processes", no_sampler)
    job = _job(tmp_path, [_task(S1, 2048)])
    assert cli._run_one_condition(C1, F16, job) == "ok"
    assert _status_lines(job)[0]["shared_gpu"] is None       # unknown, not "alone"


class _FakeSampler:
    def __init__(self, out_csv, interval_ms=1000, gpus=()):
        self.out_csv = Path(out_csv)
        self.interval_ms = interval_ms
        self.gpus = gpus

    def start(self):
        pass

    def stop(self):
        pass


def test_failed_gpu_process_listing_is_unknown_sharing(world, tmp_path, monkeypatch, capsys):
    world()
    monkeypatch.setattr(memory, "nvidia_smi_available", lambda: True)
    monkeypatch.setattr(cli, "GpuSampler", _FakeSampler)

    def broken(own_pids, indices=None):
        raise OSError("nvidia-smi: driver not loaded")

    monkeypatch.setattr(memory, "other_gpu_processes", broken)
    job = _job(tmp_path, [_task(S1, 2048)])
    assert cli._run_one_condition(C1, F16, job) == "ok"
    assert _status_lines(job)[0]["shared_gpu"] is None
    assert "could not list GPU processes" in capsys.readouterr().err


def test_shared_flag_three_states():
    assert cli._shared_flag([], []) is False
    assert cli._shared_flag(None, []) is None and cli._shared_flag([], None) is None
    assert cli._shared_flag(None, [(1, "x", 5)]) is True and cli._shared_flag([(1, "x", 5)], []) is True


def test_with_nvidia_smi_samples_gpu_and_records_sharing(world, tmp_path, monkeypatch):
    world()
    monkeypatch.setattr(memory, "nvidia_smi_available", lambda: True)
    monkeypatch.setattr(memory, "other_gpu_processes", lambda own_pids, indices=None: [(7, "blender", 900)])
    samplers = []

    class FakeSampler:
        def __init__(self, out_csv, interval_ms=1000, gpus=()):
            self.out_csv, self.started, self.stopped = Path(out_csv), False, False
            self.interval_ms = interval_ms
            samplers.append(self)

        def start(self):
            self.started = True

        def stop(self):
            self.stopped = True

    monkeypatch.setattr(cli, "GpuSampler", FakeSampler)
    job = _job(tmp_path, [_task(S1, 2048)])
    assert cli._run_one_condition(C1, F16, job) == "ok"
    assert _status_lines(job)[0]["shared_gpu"] is True
    [s] = samplers
    assert s.started and s.stopped and s.out_csv == job.out_dir / "gpu" / "C1_f16-f16.csv"
    assert s.interval_ms == 1000                     # once a second (placement-check: 200 ms)


def test_run_job_moves_on_after_mismatch(world, tmp_path):
    world(log_kv=("f16", "f16"))  # every server shows f16 caches
    job = _job(tmp_path, [_task(S1, 2048)])
    assert cli._run_job(job, (KVSpec("q4_0", "f16"), F16)) != 0
    assert [(r["kv"], r["status"]) for r in _status_lines(job)] == [
        ("q4_0-f16", "kv_mismatch"), ("f16-f16", "ok")]


# ---------------------------------------------------------------- tasks on disk
def _write_task_files(tasks_dir: Path, tasks: list[Task]) -> Path:
    model_dir = tasks_dir / tasks[0].model_id
    for sc in dict.fromkeys(t.scenario for t in tasks):
        write_tasks([t for t in tasks if t.scenario is sc], model_dir / f"{sc.value}.jsonl")
    cli._write_manifest(model_dir)
    return model_dir


def _grid(scenarios, lengths, depths=range(5), reps=range(5)) -> list[Task]:
    return [_task(sc, n, d, r) for sc in scenarios for n in lengths for d in depths for r in reps]


def test_job_loads_and_orders_its_cells(tmp_path):
    _write_task_files(tmp_path / "tasks", _grid((S1, S2), (2048, 8192), reps=range(2)))
    job = _job(tmp_path, [_task(S1, 2048)])
    job._tasks = None
    job.scenarios = (S1, S2)
    job.cells = cli._cells((S1, S2), (2048, 8192), (2,), (0,))
    tasks = job.tasks()
    assert [(t.length, t.scenario) for t in tasks] == [
        (2048, S1), (2048, S2), (8192, S1), (8192, S2)]


def test_job_missing_cells_is_setup_error(tmp_path):
    _write_task_files(tmp_path / "tasks", _grid((S1,), (2048,), reps=range(1)))
    job = _job(tmp_path, [_task(S1, 2048)])
    job._tasks = None
    job.cells = cli._cells((S1,), (2048,), range(5), range(5))
    with pytest.raises(cli.SetupError, match="gen-tasks"):
        job.tasks()


def test_job_manifest_mismatch_is_setup_error(tmp_path):
    model_dir = _write_task_files(tmp_path / "tasks", _grid((S1,), (2048,)))
    with open(model_dir / "S1.jsonl", "a") as f:
        f.write("\n")
    job = _job(tmp_path, [_task(S1, 2048)])
    job._tasks = None
    with pytest.raises(cli.SetupError, match="sha256"):
        job.tasks()


def _rewrite_manifest(model_dir: Path, **change) -> None:
    """Rewrite the manifest with `change` applied; a value None removes that key."""
    manifest = json.loads((model_dir / "manifest.json").read_text())
    manifest.update(change)
    manifest = {k: v for k, v in manifest.items() if v is not None}
    (model_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


@pytest.mark.parametrize("generator, shown", [(None, 1), ("one below", None)])
def test_old_task_manifest_refused(monkeypatch, tmp_path, capsys, generator, shown):
    # task files built before the documents started per slot (Task 17): their manifest has
    # no generator version (written before it existed: version 1) or a smaller one, so no
    # run command and no memory curve may use them
    old = tasks_mod.TASKS_GENERATOR - 1 if generator == "one below" else None
    shown = old if shown is None else shown
    model_dir = _write_task_files(tmp_path / "tasks", _grid((S1,), (2048,)))
    _rewrite_manifest(model_dir, generator=old)
    job = _job(tmp_path, [_task(S1, 2048)])
    job._tasks = None
    with pytest.raises(cli.SetupError) as e:
        job.tasks()
    assert (f"task files of llama31-8b-q4km were built by an older generator (version {shown}); "
            "rebuild: gen-tasks --force") in str(e.value)
    # memory-curve reads the same task files the same way
    args = _memory_curve_env(monkeypatch, tmp_path, [[], []])
    _rewrite_manifest(tmp_path / "tasks" / COMBOS["C2"].model.id, generator=old)
    monkeypatch.setattr(cli, "measure_memory_curve", lambda *a, **k: pytest.fail("measured"))
    assert main(args) == 2
    assert "task files of llama31-8b-q8 were built by an older generator" in capsys.readouterr().err


def test_new_manifest_accepted(tmp_path):
    model_dir = _write_task_files(tmp_path / "tasks", _grid((S1,), (2048,)))
    manifest = json.loads((model_dir / "manifest.json").read_text())
    assert manifest["generator"] == tasks_mod.TASKS_GENERATOR == 2
    for generator in (tasks_mod.TASKS_GENERATOR, tasks_mod.TASKS_GENERATOR + 1):
        _rewrite_manifest(model_dir, generator=generator)
        job = _job(tmp_path, [_task(S1, 2048)])
        job._tasks = None
        assert [cli._cell(t) for t in job.tasks()] == [(S1, 2048, 0, 0)]


# ---------------------------------------------------------------- re-invocation (fix round 1)
def _fresh_job(job: cli.Job) -> cli.Job:
    """The same job as a new command invocation would build it (nothing cached in memory)."""
    return cli.Job(name=job.name, phase=job.phase, combo=job.combo, scenarios=job.scenarios,
                   cells=job.cells, out_dir=job.out_dir, tasks_dir=job.tasks_dir,
                   binary=job.binary, model_path=job.model_path, port=job.port,
                   allow_reduced_ctx=job.allow_reduced_ctx, gpus=job.gpus,
                   _tasks=list(job.tasks()), _feats=NO_FEATS)


def test_records_carry_the_server_ctx(world, tmp_path):
    w = world(crash_at=98304)
    job = _job(tmp_path, [_task(S1, 2048), _task(S1, 98304), _task(S1, 129024)])
    job.allow_reduced_ctx = True
    cli._run_one_condition(C1, F16, job)
    assert [s["ctx"] for s in w.stamps] == [131072, 100352]
    recs = [json.loads(line) for line in job.answers_path(F16).read_text().splitlines()]
    assert [(r["trial"].split("|")[3], r["ctx"]) for r in recs] == [("2048", 131072),
                                                                   ("98304", 100352)]


def test_rerun_does_not_retry_lengths_recorded_as_oom(world, tmp_path, capsys):
    # C2 f16-f16 on 24 GB: 128K does not fit; re-running the phase must not lose the condition
    w = world(max_ctx=100352)
    job = _job(tmp_path, [_task(S1, 2048), _task(S1, 129024)])
    job.allow_reduced_ctx = True
    assert cli._run_one_condition(C1, F16, job) == "ok"
    n_servers = len(w.servers)
    again = _fresh_job(job)
    assert cli._run_one_condition(C1, F16, again) == "ok"
    assert len(w.servers) == n_servers                  # no server started
    assert len(_status_lines(job)) == 1                 # no new status line
    out = capsys.readouterr().out
    assert "complete" in out and "129024" in out and "--retry-oom" in out


def test_retry_oom_tries_the_oom_lengths_again(world, tmp_path):
    w = world(max_ctx=100352)
    job = _job(tmp_path, [_task(S1, 2048), _task(S1, 129024)])
    job.allow_reduced_ctx = True
    cli._run_one_condition(C1, F16, job)
    w.max_ctx = 131072                                   # e.g. the GPU was shared before
    again = _fresh_job(job)
    again.retry_oom = True
    assert cli._run_one_condition(C1, F16, again) == "ok"
    assert w.calls[-1] == [129024] and w.tried[-1] == 131072
    last = _status_lines(job)[-1]
    assert last["status"] == "ok" and last["oom_lengths"] == [] and last["ctx_used"] == 131072


def test_transient_error_on_rerun_keeps_oom_lengths(world, tmp_path):
    w = world(max_ctx=100352, request_fail=frozenset({(2048, 1)}))
    job = _job(tmp_path, [_task(S1, 2048, d=0), _task(S1, 2048, d=1), _task(S1, 129024)])
    job.allow_reduced_ctx = True
    assert cli._run_one_condition(C1, F16, job) == "ok"          # one request failure left
    w.start_error = ServerStartError("port 8090 is already in use")
    assert cli._run_one_condition(C1, F16, _fresh_job(job)) == "error"
    w.start_error = None
    assert cli._run_one_condition(C1, F16, _fresh_job(job)) == "ok"
    lines = _status_lines(job)
    assert [(r["status"], r["oom_lengths"]) for r in lines] == [
        ("ok", [129024]), ("error", [129024]), ("ok", [129024])]
    assert all(129024 not in call for call in w.calls)  # never retried without --retry-oom
    assert w.calls[-1] == [2048]


def test_kv_mismatch_is_not_rerun_in_the_same_run(world, tmp_path, capsys):
    w = world(log_kv=("f16", "f16"))
    kv = KVSpec("q4_0", "f16")
    job = _job(tmp_path, [_task(S1, 2048)])
    assert cli._run_one_condition(C1, kv, job) == "kv_mismatch"
    n_servers = len(w.servers)
    assert cli._run_one_condition(C1, kv, _fresh_job(job)) == "kv_mismatch"
    assert len(w.servers) == n_servers and len(_status_lines(job)) == 1
    assert "--run-id" in capsys.readouterr().err


def test_warns_about_kv_mismatch_in_another_job_folder(world, tmp_path, capsys):
    w = world()
    run_dir = tmp_path / "results" / "run1"
    for folder, kv in (("phase2", "q4_0-f16"), ("dry_run.old", "f16-f16")):
        (run_dir / folder).mkdir(parents=True)
        (run_dir / folder / "status.jsonl").write_text(json.dumps(
            {"phase": folder, "combo": "C1", "kv": kv, "status": "kv_mismatch"}) + "\n")
    job = _job(tmp_path, [_task(S1, 2048)], name="rerun", phase="rerun")
    assert cli._run_one_condition(C1, KVSpec("q4_0", "f16"), job) == "ok"   # warn only
    err = capsys.readouterr().err
    assert "warning" in err and str(run_dir / "phase2" / "status.jsonl") in err
    assert len(w.calls) == 1
    # a folder moved aside (dry_run.old) is not a job folder: no warning
    assert cli._run_one_condition(C1, F16, job) == "ok"
    assert "kv_mismatch" not in capsys.readouterr().err
    # a placement check is one (the same build ran it): warned about as well
    (run_dir / "placement_C1_gpus0-1").mkdir()
    (run_dir / "placement_C1_gpus0-1" / "status.jsonl").write_text(json.dumps(
        {"phase": "placement", "combo": "C1", "kv": "q8_0-q8_0", "status": "kv_mismatch"}) + "\n")
    assert cli._run_one_condition(C1, KVSpec("q8_0", "q8_0"), job) == "ok"
    assert str(run_dir / "placement_C1_gpus0-1" / "status.jsonl") in capsys.readouterr().err


def test_run_job_says_stop_after_kv_mismatch(world, tmp_path, capsys):
    world(log_kv=("f16", "f16"))
    job = _job(tmp_path, [_task(S1, 2048)])
    assert cli._run_job(job, (KVSpec("q4_0", "f16"),)) != 0
    assert "STOP" in capsys.readouterr().err


def test_job_meta_written_once_and_checked_on_resume(world, tmp_path):
    world()
    job = _job(tmp_path, [_task(S1, 2048), _task(S1, 8192)])
    cli._run_one_condition(C1, F16, job)
    meta_path = job.out_dir / "job_meta.json"
    meta = json.loads(meta_path.read_text())
    assert {"repo", "llama_server_version", "build_options", "model", "tasks", "created"} <= set(meta)
    assert len(meta["repo"]["commit"]) == 40 and isinstance(meta["repo"]["dirty"], bool)
    assert meta["model"] == {"file": "model.gguf", "bytes": 4}
    cli._run_one_condition(C1, KVSpec("q8_0", "q8_0"), _fresh_job(job))   # same versions: fine
    meta["llama_server_version"] = "version: 1 (0000000)"
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(cli.SetupError, match="--run-id"):
        cli._run_one_condition(C1, KVSpec("q4_0", "q4_0"), _fresh_job(job))


def test_job_meta_records_and_compares_environment_variables(world, tmp_path, monkeypatch):
    world()
    monkeypatch.setenv("LLAMA_CACHE", "/data/llama-cache")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("GGML_CUDA_NO_VMM", "1")
    monkeypatch.setenv("MEMCLIFF_UNRELATED", "x")
    job = _job(tmp_path, [_task(S1, 2048)])
    cli._run_one_condition(C1, F16, job)
    env_vars = json.loads((job.out_dir / "job_meta.json").read_text())["env_vars"]
    assert {"LLAMA_CACHE": "/data/llama-cache", "CUDA_VISIBLE_DEVICES": "0",
            "GGML_CUDA_NO_VMM": "1"}.items() <= env_vars.items()
    assert all(k.startswith(("LLAMA_", "GGML_", "CUDA_")) for k in env_vars)
    cli._run_one_condition(C1, KVSpec("q8_0", "q8_0"), _fresh_job(job))     # unchanged: fine
    monkeypatch.setenv("GGML_CUDA_FORCE_MMQ", "1")                           # changed on resume
    with pytest.raises(cli.SetupError, match="env_vars"):
        cli._run_one_condition(C1, KVSpec("q4_0", "q4_0"), _fresh_job(job))


GPU_COMMANDS = [["check"], ["run", "--phase", "1"], ["dry-run"], ["copy-check"],
                ["rerun-subset"], ["placement-check", "--gpus", "0,1"],
                ["memory-curve", "--combo", "C1"]]


@pytest.mark.parametrize("command", GPU_COMMANDS, ids=lambda c: c[0])
def test_unified_memory_refused(monkeypatch, tmp_path, capsys, command):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY", "1")
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    seen = _capture_conditions(monkeypatch)
    monkeypatch.setattr(cli, "_collect_env", lambda args: pytest.fail("check must not start"))
    monkeypatch.setattr(cli, "measure_memory_curve", lambda *a, **k: pytest.fail("must not start"))
    assert main(command) == 2
    assert "GGML_CUDA_ENABLE_UNIFIED_MEMORY=1" in capsys.readouterr().err and seen == []
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize("value", ["0", ""])
def test_unified_memory_off_values_are_accepted(monkeypatch, tmp_path, value):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY", value)
    seen = _capture_conditions(monkeypatch)
    assert main(["dry-run", "--kvs", "f16-f16"]) == 0 and len(seen) == 1


def test_job_meta_refuses_rebuilt_tasks(world, tmp_path):
    world()
    tasks = _grid((S1,), (2048,), depths=(2,), reps=(0,))
    model_dir = _write_task_files(tmp_path / "tasks", tasks)
    job = _job(tmp_path, tasks)
    job._tasks = None
    cli._run_one_condition(C1, F16, job)
    assert json.loads((job.out_dir / "job_meta.json").read_text())["tasks"]["files"] == {
        "S1.jsonl": hashlib.sha256((model_dir / "S1.jsonl").read_bytes()).hexdigest()}
    # gen-tasks --force produced different tasks: resuming must not mix them
    write_tasks([Task(t.key, t.model_id, t.scenario, t.length, t.depth_idx, t.rep, "other",
                      t.prompt_tokens, "other answer") for t in tasks], model_dir / "S1.jsonl")
    cli._write_manifest(model_dir)
    again = _job(tmp_path, tasks)
    again._tasks = None
    with pytest.raises(cli.SetupError, match="tasks"):
        cli._run_one_condition(C1, KVSpec("q8_0", "q8_0"), again)


@pytest.mark.parametrize("added", [Scenario.S7, Scenario.S7H])
def test_job_meta_resumes_after_another_scenario_is_added(world, tmp_path, added):
    # gen-tasks --scenarios S7 (post-hoc phases 15-16) or S7h (21-22) adds its file and its
    # manifest entry to a task folder whose phases have started: job_meta records the phase's
    # own scenario files only, so a started phase still resumes, and its job_meta stays as it was
    world()
    tasks = _grid((S1,), (2048,), depths=(2,), reps=(0,))
    model_dir = _write_task_files(tmp_path / "tasks", tasks)
    job = _job(tmp_path, tasks)
    job._tasks = None
    assert cli._run_one_condition(C1, F16, job) == "ok"
    meta = (job.out_dir / "job_meta.json").read_text()
    write_tasks([_task(added, 2048, 2, 0)], model_dir / f"{added.value}.jsonl")
    cli._write_manifest(model_dir)
    assert set(json.loads((model_dir / "manifest.json").read_text())) == {
        "S1.jsonl", f"{added.value}.jsonl", "generator"}
    again = _job(tmp_path, tasks)
    again._tasks = None
    assert cli._run_one_condition(C1, KVSpec("q4_0", "q4_0"), again) == "ok"
    assert (job.out_dir / "job_meta.json").read_text() == meta


# ---------------------------------------------------------------- dry-run, rerun
def _capture_conditions(monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "_port_free", lambda port: True)   # whatever runs on this machine
    monkeypatch.setattr(cli, "_run_one_condition",
                        lambda combo, kv, job, capture=False: seen.append((combo.id, kv.label, capture, job)) or "ok")
    return seen


def test_dry_run_default_is_36_trials_plus_capture(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    seen = _capture_conditions(monkeypatch)
    assert main(["dry-run", "--capture-fallback"]) == 0
    assert [(c, kv, cap) for c, kv, cap, _ in seen] == [            # phase order (phase 1 first)
        ("C1", "f16-f16", False), ("C1", "q4_0-q4_0", False), ("C1", "q8_0-q8_0", False),
        ("C1", "q4_0-f16", False), ("C1", "f16-q4_0", False), ("C1", "q8_0-q4_0", False),
        ("C1", "q5_1-q5_1", True)]
    job = seen[0][3]
    assert sum(len(j.cells) for _, _, cap, j in seen if not cap) == 36
    assert job.cells == cli._cells((S1, S2, S3), (2048, 8192), (2,), (0,))
    assert job.out_dir == Path("results") / "run1" / "dry_run"


def test_dry_run_kvs_override(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    seen = _capture_conditions(monkeypatch)
    assert main(["dry-run", "--kvs", "f16-f16,q8_0-q8_0,q4_0-q4_0"]) == 0
    assert [kv for _, kv, _, _ in seen] == ["f16-f16", "q8_0-q8_0", "q4_0-q4_0"]
    assert sum(len(j.cells) for *_, j in seen) == 18


@pytest.mark.parametrize("combo, folder, kvs, scenarios", [
    ("C1", "dry_run", ["f16-f16", "q4_0-q4_0", "q8_0-q8_0", "q4_0-f16", "f16-q4_0", "q8_0-q4_0"],
     (S1, S2, S3)),
    ("C3", "dry_run_C3", ["f16-f16", "q4_0-q4_0"], (S1, S2, S3)),
    # design 12-D: C2 runs only S3 (phase 5); its tasks are S1 (memory curve) and S3
    ("C2", "dry_run_C2", ["f16-f16", "q4_0-q4_0"], (S1, S3)),
    # post-hoc batch 3: no registered phase, so those of its phase (17, 18): S1 and S7 (no S2
    # or S3 tasks for these models)
    ("C4", "dry_run_C4", ["f16-f16", "q4_0-q4_0"], (S1, Scenario.S7)),
    ("C5", "dry_run_C5", ["f16-f16", "q4_0-q4_0"], (S1, Scenario.S7)),
    # post-hoc batch 4: the KV conditions of phases 23 and 24, the scenarios of phase 23
    ("C6", "dry_run_C6", ["f16-f16", "q4_0-q4_0", "q4_0-f16", "f16-q4_0"], (S2, Scenario.S7))])
def test_dry_run_combo_uses_its_model_kvs_and_folder(monkeypatch, tmp_path, combo, folder, kvs,
                                                     scenarios):
    monkeypatch.chdir(tmp_path)
    seen = _capture_conditions(monkeypatch)
    args = ["dry-run", "--capture-fallback"] + ([] if combo == "C1" else ["--combo", combo])
    assert main(args) == 0
    regular = [(c, kv, job) for c, kv, cap, job in seen if not cap]
    assert [kv for _, kv, _ in regular] == kvs == [kv.label for kv in cli._combo_kvs(combo)]
    assert [(c, kv) for c, kv, cap, _ in seen if cap] == [(combo, "q5_1-q5_1")]
    for c, _, job in regular:
        assert c == combo and job.combo.id == combo and job.phase == "dry_run"
        assert job.out_dir == Path("results") / "run1" / folder
        assert job.model_path.name == COMBOS[combo].model.gguf_file
        assert job.scenarios == scenarios
        assert job.cells == cli._cells(scenarios, (2048, 8192), (2,), (0,))
    assert sum(len(j.cells) for _, _, j in regular) == 2 * len(scenarios) * len(kvs)


def test_combo_kvs_and_dry_run_scenarios():
    def labels(combo):
        return [kv.label for kv in cli._combo_kvs(combo)]
    # C1-C3: their registered phases only (C3's post-hoc q8_0-q8_0, q4_0-f16, ... add none)
    assert labels("C1") == ["f16-f16", "q4_0-q4_0", "q8_0-q8_0", "q4_0-f16", "f16-q4_0",
                            "q8_0-q4_0"]
    assert labels("C2") == labels("C3") == ["f16-f16", "q4_0-q4_0"]
    # C4 and C5 (post-hoc batch 3 only): their post-hoc phase's
    assert labels("C4") == labels("C5") == ["f16-f16", "q4_0-q4_0"]
    assert [p.number for p in cli._combo_phases("C4")] == [17]
    assert [p.number for p in cli._combo_phases("C5")] == [18, 22]
    assert [p.number for p in cli._combo_phases("C3")] == [4, 9]
    # C6 (batch 4 only): phases 23 and 24, their KV conditions once each in phase order (24's
    # q4_0-q4_0 with rotation off is 23's condition: dry-run does not try rotation off)
    assert [p.number for p in cli._combo_phases("C6")] == [23, 24]
    assert labels("C6") == ["f16-f16", "q4_0-q4_0", "q4_0-f16", "f16-q4_0"]
    # C5's dry-run stays that of its first phase (18: S1, S7), as run_post3/dry_run_C5 ran it;
    # its S7h phase 22 (batch 4) adds no scenario to it. C6: phase 23's (S2, S7)
    assert {c: cli._dry_run_scenarios(COMBOS[c]) for c in COMBOS} == {
        "C1": (S1, S2, S3), "C2": (S1, S3), "C3": (S1, S2, S3),
        "C4": (S1, Scenario.S7), "C5": (S1, Scenario.S7), "C6": (S2, Scenario.S7)}
    # placement-check's scenarios of C1-C3 stay S1-S3 of their models (batch 5's S6 and S8
    # phases 25-27 add none), and batch 5 adds no phase or KV condition to their dry-run
    assert {c: cli._check_scenarios(COMBOS[c]) for c in ("C1", "C2", "C3")} == {
        "C1": (S1, S2, S3), "C2": (S1, S3), "C3": (S1, S2, S3)}
    # batch 6's K8V4 phases 28-29 (C3, post-hoc) add no KV condition to C3's dry-run or memory
    # curve, and no scenario (S8, S6 are batch 5's)
    assert {kv.label for p in cli.PHASES if p.number in (28, 29) for kv in p.kvs} == {
        "q8_0-q4_0"}
    assert "q8_0-q4_0" not in labels("C3")
    # every phase's KV condition is one the CUDA build must have (check: GGML_CUDA_FA_QUANTS)
    assert {kv.label for p in cli.PHASES for kv in p.kvs} <= set(cli.REQUIRED_FA_QUANTS)
    # the dry-run lengths are lengths of C6's phases
    assert set(cli.DRY_RUN_LENGTHS) <= set(QWEN_LENGTHS)


def test_dry_run_c4_message(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    _capture_conditions(monkeypatch)
    assert main(["dry-run", "--combo", "C4", "--run-id", "run_post3"]) == 0
    assert ("dry-run: C4 x f16-f16, q4_0-q4_0 x S1, S7 x (2048, 8192) tokens, depth 0.5, rep 0 "
            "(8 trials)") in capsys.readouterr().out


def test_dry_run_c6_message(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    seen = _capture_conditions(monkeypatch)
    assert main(["dry-run", "--combo", "C6", "--run-id", "run_post4"]) == 0
    assert ("dry-run: C6 x f16-f16, q4_0-q4_0, q4_0-f16, f16-q4_0 x S2, S7 x (2048, 8192) "
            "tokens, depth 0.5, rep 0 (16 trials)") in capsys.readouterr().out
    assert {j.out_dir for *_, j in seen} == {Path("results") / "run_post4" / "dry_run_C6"}


def test_dry_run_kv_mismatch_names_the_combo_command(world, tmp_path, capsys):
    world(log_kv=("f16", "f16"))
    job = _job(tmp_path, [_task(S1, 2048)], name="dry_run_C3", phase="dry_run")
    job.combo = COMBOS["C3"]
    assert cli._run_job(job, (KVSpec("q4_0", "q4_0"),)) != 0
    err = capsys.readouterr().err
    assert "dry-run --combo C3" in err and "dry_run_C3" in err and "STOP" not in err


@pytest.mark.parametrize("bad", ["f16-q9_9", "f16", "f16-f16-f16"])
def test_bad_kv_label_rejected(monkeypatch, tmp_path, bad):
    monkeypatch.chdir(tmp_path)
    seen = _capture_conditions(monkeypatch)
    assert main(["dry-run", "--kvs", bad]) != 0 and seen == []


def test_rerun_subset_is_240_trials(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    seen = _capture_conditions(monkeypatch)
    assert main(["rerun-subset", "--run-id", "r7"]) == 0
    assert [(c, kv) for c, kv, _, _ in seen] == [("C1", "f16-f16"), ("C1", "q4_0-q4_0")]
    assert sum(len(j.cells) for *_, j in seen) == 240
    job = seen[0][3]
    assert {c[0] for c in job.cells} == {S1, S2, S3} and {c[3] for c in job.cells} == {0}
    assert {c[1] for c in job.cells} == set(LENGTHS) and {c[2] for c in job.cells} == set(range(5))
    assert job.out_dir == Path("results") / "r7" / "rerun"


@pytest.mark.parametrize("gpus, kv, folder", [("0", "q4_0-q4_0", "rerun_1gpu"),
                                              ("0,1", "f16-f16", "rerun")])
def test_rerun_single_gpu_folder(monkeypatch, tmp_path, gpus, kv, folder):
    # design 12-C: the q4_0-q4_0 half of the reproducibility run goes to one GPU (compared
    # with the pair's trials), the f16-f16 half to the pair as before
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    _gpus_visible(monkeypatch, 4)
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    seen = _capture_conditions(monkeypatch)
    assert main(["rerun-subset", "--kvs", kv, "--gpus", gpus, "--run-id", "r7"]) == 0
    [(combo, label, capture, job)] = seen
    assert (combo, label, capture) == ("C1", kv, False) and len(job.cells) == 120
    assert {c[0] for c in job.cells} == {S1, S2, S3} and {c[3] for c in job.cells} == {0}
    assert job.out_dir == Path("results") / "r7" / folder and job.phase == folder
    assert job.gpus == tuple(int(g) for g in gpus.split(","))
    # a kv_mismatch line in the other folder is seen by the run's other commands
    assert cli.JOB_NAME_RE.fullmatch(folder)


def test_rerun_subset_kvs_must_be_c1_conditions(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    seen = _capture_conditions(monkeypatch)
    assert main(["rerun-subset", "--kvs", "f16-f16,q5_1-q5_1"]) == 2 and seen == []
    assert "q5_1-q5_1 is not one of their KV conditions" in capsys.readouterr().err
    # design 12-D: only phases 1 and 2 run S1-S3 for a C1 condition; K only (S3 in phase 3, S1/S2
    # only in the optional phase 8) and K8V4 (S3 only, phase 7) have no S1-S3 trials to repeat
    for kv in ("q4_0-f16", "q8_0-q4_0"):
        assert main(["rerun-subset", "--kvs", kv]) == 2 and seen == []
        assert f"{kv} is not one of their KV conditions" in capsys.readouterr().err
    assert not (tmp_path / "results").exists()
    assert main(["rerun-subset", "--kvs", "q8_0-q8_0"]) == 0
    assert [kv for _, kv, _, _ in seen] == ["q8_0-q8_0"]


def test_run_phase_numbers(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    seen = _capture_conditions(monkeypatch)
    assert main(["run", "--phase", "99"]) == 2 and seen == []
    assert "invalid choice" in capsys.readouterr().err
    assert main(["run", "--phase", "7"]) == 0        # design 12-D: C1 q8_0-q4_0 x S3
    assert [(c, kv) for c, kv, _, _ in seen] == [("C1", "q8_0-q4_0")]
    assert seen[0][3].out_dir == Path("results") / "run1" / "phase7"
    # the post-hoc phases (docs/posthoc_plan.md) under their own run-id
    assert main(["run", "--phase", "10", "--run-id", "run_post"]) == 0
    assert [(c, kv) for c, kv, _, _ in seen[1:]] == [("C3", "q8_0-q8_0")]
    assert seen[1][3].out_dir == Path("results") / "run_post" / "phase10"
    # S7 (post-hoc 5): phase 15 on C1, phase 16 on C3, f16-f16 and q4_0-q4_0, run_post
    assert main(["run", "--phase", "15", "--run-id", "run_post"]) == 0
    assert main(["run", "--phase", "16", "--run-id", "run_post"]) == 0
    assert [(c, kv) for c, kv, _, _ in seen[2:]] == [
        ("C1", "f16-f16"), ("C1", "q4_0-q4_0"), ("C3", "f16-f16"), ("C3", "q4_0-q4_0")]
    assert {j.out_dir for _, _, _, j in seen[2:]} == {
        Path("results") / "run_post" / "phase15", Path("results") / "run_post" / "phase16"}
    assert all(j.scenarios == (Scenario.S7,) for _, _, _, j in seen[2:])
    # post-hoc batch 3: phase 17 on C4, 18 on C5, f16-f16 and q4_0-q4_0 x S1, S7, run_post3
    seen.clear()
    assert main(["run", "--phases", "17,18", "--run-id", "run_post3"]) == 0
    assert [(c, kv) for c, kv, _, _ in seen] == [
        ("C4", "f16-f16"), ("C4", "q4_0-q4_0"), ("C5", "f16-f16"), ("C5", "q4_0-q4_0")]
    assert [j.out_dir for _, _, _, j in seen[::2]] == [
        Path("results") / "run_post3" / "phase17", Path("results") / "run_post3" / "phase18"]
    for _, _, _, j in seen:
        assert j.scenarios == (S1, Scenario.S7)
        assert j.model_path.name == COMBOS[j.combo.id].model.gguf_file
        assert len(j.cells) == 2 * len(LENGTHS) * 5 * 5
    # post-hoc batch 4: phase 21 on C3, 22 on C5, f16-f16 and q4_0-q4_0 x S7h, run_post4
    seen.clear()
    assert main(["run", "--phases", "21,22", "--run-id", "run_post4"]) == 0
    assert [(c, kv) for c, kv, _, _ in seen] == [
        ("C3", "f16-f16"), ("C3", "q4_0-q4_0"), ("C5", "f16-f16"), ("C5", "q4_0-q4_0")]
    assert [j.out_dir for _, _, _, j in seen[::2]] == [
        Path("results") / "run_post4" / "phase21", Path("results") / "run_post4" / "phase22"]
    for _, _, _, j in seen:
        assert j.scenarios == (Scenario.S7H,)
        assert j.cells == cli._cells((Scenario.S7H,), LENGTHS, range(5), range(5))
        assert len(j.cells) == len(LENGTHS) * 5 * 5
    # post-hoc batch 5: phase 25 (C3, S6), 26 (C3, S8), 27 (C1, S8), f16-f16 and q4_0-q4_0,
    # run_post5, rotation on
    seen.clear()
    assert main(["run", "--phases", "25,26,27", "--run-id", "run_post5"]) == 0
    assert [(c, kv) for c, kv, _, _ in seen] == [
        ("C3", "f16-f16"), ("C3", "q4_0-q4_0"), ("C3", "f16-f16"), ("C3", "q4_0-q4_0"),
        ("C1", "f16-f16"), ("C1", "q4_0-q4_0")]
    assert [j.out_dir for _, _, _, j in seen[::2]] == [
        Path("results") / "run_post5" / f"phase{n}" for n in (25, 26, 27)]
    s6, s8 = Scenario.S6, Scenario.S8
    for (_, _, _, j), sc in zip(seen, (s6, s6, s8, s8, s8, s8)):
        assert j.scenarios == (sc,)
        assert j.model_path.name == COMBOS[j.combo.id].model.gguf_file
        assert j.cells == cli._cells((sc,), LENGTHS, range(5), range(5))
        assert len(j.cells) == len(LENGTHS) * 5 * 5
    # post-hoc batch 6: phase 28 (C3, S8), 29 (C3, S6), q8_0-q4_0 only, run_post6, rotation on,
    # the default task folder
    seen.clear()
    assert main(["run", "--phases", "28,29", "--run-id", "run_post6"]) == 0
    assert [(c, kv) for c, kv, _, _ in seen] == [("C3", "q8_0-q4_0"), ("C3", "q8_0-q4_0")]
    assert [(j.phase, j.out_dir) for _, _, _, j in seen] == [
        (n, Path("results") / "run_post6" / f"phase{n}") for n in (28, 29)]
    for (_, _, _, j), sc in zip(seen, (s8, s6)):
        assert j.scenarios == (sc,) and j.tasks_dir == Path(DEFAULT_TASKS_DIR)
        assert j.model_path.name == COMBOS["C3"].model.gguf_file
        assert j.cells == cli._cells((sc,), LENGTHS, range(5), range(5))
        assert len(j.cells) == len(LENGTHS) * 5 * 5
    # and phase 23 on C6 (Qwen2.5-7B): 4 KV conditions x S2, S7 at 2K-16K only, run_post4;
    # phase 24: q4_0-q4_0 with rotation off, run_rot4
    seen.clear()
    assert main(["run", "--phase", "23", "--run-id", "run_post4"]) == 0
    monkeypatch.setenv(ROTATION_OFF_VAR, "1")
    assert main(["run", "--phase", "24", "--run-id", "run_rot4"]) == 0
    assert [(c, kv) for c, kv, _, _ in seen] == [
        ("C6", "f16-f16"), ("C6", "q4_0-q4_0"), ("C6", "q4_0-f16"), ("C6", "f16-q4_0"),
        ("C6", "q4_0-q4_0")]
    assert [j.out_dir for _, _, _, j in seen[3:]] == [
        Path("results") / "run_post4" / "phase23", Path("results") / "run_rot4" / "phase24"]
    for _, _, _, j in seen:
        assert j.scenarios == (S2, Scenario.S7)
        assert j.model_path.name == "Qwen2.5-7B-Instruct-Q4_K_M.gguf"
        # 2 tasks x 4 lengths x 25 cells
        assert j.cells == cli._cells((S2, Scenario.S7), QWEN_LENGTHS, range(5), range(5))
        assert len(j.cells) == 2 * 4 * 25 and {c[1] for c in j.cells} == {2048, 4096, 8192, 16384}


def test_run_cells_unchanged_but_for_phases_23_24(monkeypatch, tmp_path):
    # Phase.lengths defaults to LENGTHS: the registered phases and those of batches 1-3 and
    # batch 4's 21, 22 run the full grid of their scenarios as before; 23 and 24 QWEN_LENGTHS
    monkeypatch.chdir(tmp_path)
    args = cli._parser().parse_args(["run", "--phase", "1", "--run-id", "x"])
    cells = {p.number: cli._phase_job(args, p).cells for p in cli.PHASES}
    for p in cli.PHASES:
        lengths = QWEN_LENGTHS if p.number in (23, 24) else LENGTHS
        assert cells[p.number] == cli._cells(p.scenarios, lengths, range(5), range(5))
    assert {n: len(c) for n, c in cells.items()} == {
        1: 800, 2: 800, 3: 200, 4: 200, 5: 200, 6: 200, 7: 200, 8: 400, 9: 400,
        10: 200, 11: 200, 12: 200, 13: 800, 14: 200, 15: 200, 16: 200,
        17: 400, 18: 400, 19: 200, 20: 200, 21: 200, 22: 200, 23: 200, 24: 200,
        25: 200, 26: 200, 27: 200, 28: 200, 29: 200}


def test_run_phase_header_names_the_lengths_of_a_short_phase(monkeypatch, tmp_path, capsys):
    # the header of a phase gains its lengths only when they are not all of LENGTHS
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    _capture_conditions(monkeypatch)
    assert main(["run", "--phase", "1"]) == 0
    assert main(["run", "--phase", "23", "--run-id", "run_post4"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert "phase 1: C1 (llama31-8b-q4km) x f16-f16, q4_0-q4_0 x S1, S2, S3, S3c" in out
    assert ("phase 23: C6 (qwen25-7b-q4km) x f16-f16, q4_0-q4_0, q4_0-f16, f16-q4_0 x S2, S7 "
            "x lengths 2048, 4096, 8192, 16384") in out


def test_posthoc_phase_refused_under_run1(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    seen = _capture_conditions(monkeypatch)
    for n in (10, 11, 12, 15, 16, 17, 18, 19, 20, 21, 22, 23, 25, 26, 27, 28, 29):
        assert main(["run", "--phase", str(n)]) == 2         # --run-id defaults to run1
        assert (f"error: phase {n} is a post-hoc phase (docs/posthoc_plan.md): run it under "
                "its own --run-id, not run1") in capsys.readouterr().err
    assert main(["run", "--phase", "11", "--run-id", "run1"]) == 2
    monkeypatch.setenv(ROTATION_OFF_VAR, "1")
    for n in (13, 24):
        assert main(["run", "--phase", str(n), "--run-id", "run1"]) == 2
        assert f"phase {n} is a post-hoc phase" in capsys.readouterr().err
    assert seen == [] and not (tmp_path / "results").exists()
    args = cli._parser().parse_args(["run", "--phase", "10"])
    assert (args.run_id, args.tasks_dir) == (REGISTERED_RUN_ID, DEFAULT_TASKS_DIR)


@pytest.mark.parametrize("run_id", ["run1/", "./run1", "run1//", "../results/run1"])
def test_posthoc_phase_refused_under_run1_however_spelled(monkeypatch, tmp_path, capsys, run_id):
    # the guard compares folders: any spelling of results/run1 is the registered run
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    seen = _capture_conditions(monkeypatch)
    for results_dir in ("results", "./results/"):
        assert main(["run", "--phase", "10", "--run-id", run_id,
                     "--results-dir", results_dir]) == 2
        assert ("error: phase 10 is a post-hoc phase (docs/posthoc_plan.md): run it under its "
                "own --run-id, not run1") in capsys.readouterr().err
    assert main(["run", "--phases", "11", "--run-id", run_id]) == 2
    assert _summary(capsys.readouterr().out) == [
        "phase 11: did not run: phase 11 is a post-hoc phase (docs/posthoc_plan.md): run it "
        "under its own --run-id, not run1"]
    assert seen == [] and not (tmp_path / "results" / "run1").exists()
    # a name that only starts like it is another run
    assert main(["run", "--phase", "10", "--run-id", "run1_post"]) == 0
    assert seen[0][3].out_dir == Path("results") / "run1_post" / "phase10"


def _task_manifest(tasks_dir: Path, model_id: str, **keys) -> None:
    """A task folder's manifest.json alone (the phase fakes never read the task files)."""
    folder = tasks_dir / model_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "manifest.json").write_text(
        json.dumps({"S1.jsonl": "0" * 64, "generator": 2, **keys}))


def test_phase_12_runs_only_on_the_replication_task_set(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    seen = _capture_conditions(monkeypatch)
    gemma = COMBOS["C3"].model.id
    assert (REPLICATION_SEED, REPLICATION_DOC_SHIFT, REPLICATION_PHASES,
            REPLICATION_TASKS_DIR) == (20261209, 1, (12,), "tasks_rep2")
    _task_manifest(Path(DEFAULT_TASKS_DIR), gemma)
    _task_manifest(Path(REPLICATION_TASKS_DIR), gemma, seed=REPLICATION_SEED,
                   doc_shift=REPLICATION_DOC_SHIFT)
    # phase 12 on the default task set
    assert main(["run", "--phase", "12", "--run-id", "run_rep2"]) == 2
    assert ("error: phase 12 runs on the replication task set (seed 20261209, doc_shift 1, "
            "docs/posthoc_plan.md), but tasks/gemma3-12b-q4km/manifest.json was built with seed "
            "20261208, doc_shift 0: pass --tasks-dir tasks_rep2") in capsys.readouterr().err
    # every other phase of the model (post-hoc or registered) on the replication task set
    for n, run_id in ((10, "run_post"), (11, "run_post"), (9, "run1")):
        assert main(["run", "--phase", str(n), "--run-id", run_id,
                     "--tasks-dir", REPLICATION_TASKS_DIR]) == 2
        assert (f"error: phase {n} runs on the default task set, but "
                "tasks_rep2/gemma3-12b-q4km/manifest.json was built with seed 20261209, "
                "doc_shift 1: use the default --tasks-dir tasks") in capsys.readouterr().err
    assert seen == [] and not (tmp_path / "results").exists()
    # each on its own task set starts
    assert main(["run", "--phase", "12", "--run-id", "run_rep2",
                 "--tasks-dir", REPLICATION_TASKS_DIR]) == 0
    assert main(["run", "--phase", "10", "--run-id", "run_post"]) == 0
    assert [(j.out_dir, kv) for _, kv, _, j in seen] == [
        (Path("results/run_rep2/phase12"), "f16-f16"),
        (Path("results/run_rep2/phase12"), "q4_0-q4_0"),
        (Path("results/run_post/phase10"), "q8_0-q8_0")]
    # run --phases: the phase on the other task set did not run, the list goes on
    seen.clear()
    assert main(["run", "--phases", "10,12", "--run-id", "run_x",
                 "--tasks-dir", REPLICATION_TASKS_DIR]) == 2
    assert _summary(capsys.readouterr().out) == [
        "phase 10: did not run: phase 10 runs on the default task set, but "
        "tasks_rep2/gemma3-12b-q4km/manifest.json was built with seed 20261209, doc_shift 1: "
        "use the default --tasks-dir tasks", "phase 12: ok"]
    # one key of the two is another task set too
    _task_manifest(Path("tasks_seed_only"), gemma, seed=REPLICATION_SEED)
    assert main(["run", "--phase", "12", "--run-id", "run_rep2",
                 "--tasks-dir", "tasks_seed_only"]) == 2
    assert "was built with seed 20261209, doc_shift 0: pass --tasks-dir tasks_rep2" in (
        capsys.readouterr().err)


def test_task_set_check_leaves_a_missing_or_unreadable_manifest_to_the_task_loader(tmp_path):
    phase12 = next(p for p in cli.PHASES if p.number == 12)
    args = argparse.Namespace(tasks_dir=str(tmp_path / "nowhere"))
    assert cli._task_set_problem(args, phase12) is None
    bad = tmp_path / "bad" / COMBOS["C3"].model.id
    bad.mkdir(parents=True)
    (bad / "manifest.json").write_text("{")
    assert cli._task_set_problem(argparse.Namespace(tasks_dir=str(tmp_path / "bad")),
                                 phase12) is None


# post-hoc batch 3 (docs/posthoc_plan.md, 3차 사후 탐색): config.REPLICATION_SETS
REP_SETS = {"tasks": {}, "tasks_rep2": {"seed": 20261209, "doc_shift": 1},
            "tasks_rep3": {"seed": 20261210, "doc_shift": 2},
            "tasks_rep4": {"seed": 20261211, "doc_shift": 3}}


def test_replication_phases_run_only_on_their_own_task_set(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    seen = _capture_conditions(monkeypatch)
    assert cli.REPLICATION_SETS == {12: ("tasks_rep2", 20261209, 1),
                                    19: ("tasks_rep3", 20261210, 2),
                                    20: ("tasks_rep4", 20261211, 3)}
    gemma = COMBOS["C3"].model.id
    for folder, keys in REP_SETS.items():
        _task_manifest(Path(folder), gemma, **keys)
    # 19 on tasks_rep2: the message names the phase's own set and folder
    assert main(["run", "--phase", "19", "--run-id", "run_rep3", "--tasks-dir", "tasks_rep2"]) == 2
    assert ("error: phase 19 runs on the replication task set (seed 20261210, doc_shift 2, "
            "docs/posthoc_plan.md), but tasks_rep2/gemma3-12b-q4km/manifest.json was built with "
            "seed 20261209, doc_shift 1: pass --tasks-dir tasks_rep3") in capsys.readouterr().err
    # every replication phase on any other set (the default one included)
    for n, run_id, own in ((12, "run_rep2", "tasks_rep2"), (19, "run_rep3", "tasks_rep3"),
                           (20, "run_rep4", "tasks_rep4")):
        seed, shift = REP_SETS[own]["seed"], REP_SETS[own]["doc_shift"]
        for folder in REP_SETS:
            if folder == own:
                continue
            found = REP_SETS[folder] or {"seed": SEED, "doc_shift": 0}
            assert main(["run", "--phase", str(n), "--run-id", run_id,
                         "--tasks-dir", folder]) == 2
            assert (f"error: phase {n} runs on the replication task set (seed {seed}, doc_shift "
                    f"{shift}, docs/posthoc_plan.md), but {folder}/gemma3-12b-q4km/manifest.json "
                    f"was built with seed {found['seed']}, doc_shift {found['doc_shift']}: pass "
                    f"--tasks-dir {own}") in capsys.readouterr().err
    # a default-set phase of the model on a batch 3 set
    for n, run_id, folder in ((9, "run1", "tasks_rep3"), (16, "run_post", "tasks_rep4")):
        assert main(["run", "--phase", str(n), "--run-id", run_id, "--tasks-dir", folder]) == 2
        assert (f"error: phase {n} runs on the default task set, but {folder}/gemma3-12b-q4km/"
                "manifest.json was built with seed ") in capsys.readouterr().err
    # seed and doc_shift must both match: one of another set is refused
    _task_manifest(Path("tasks_mixed"), gemma, seed=20261210, doc_shift=3)
    assert main(["run", "--phase", "19", "--run-id", "run_rep3", "--tasks-dir", "tasks_mixed"]) == 2
    assert ("was built with seed 20261210, doc_shift 3: pass --tasks-dir tasks_rep3"
            in capsys.readouterr().err)
    assert seen == [] and not (tmp_path / "results").exists()
    # each on its own set starts
    for n, run_id, folder in ((19, "run_rep3", "tasks_rep3"), (20, "run_rep4", "tasks_rep4"),
                              (12, "run_rep2", "tasks_rep2")):
        assert main(["run", "--phase", str(n), "--run-id", run_id, "--tasks-dir", folder]) == 0
    assert [(j.out_dir, kv) for _, kv, _, j in seen] == [
        (Path(f"results/{run_id}/phase{n}"), kv) for n, run_id in
        ((19, "run_rep3"), (20, "run_rep4"), (12, "run_rep2")) for kv in ("f16-f16", "q4_0-q4_0")]
    # run --phases on one set: the other phase did not run, the list goes on
    seen.clear()
    assert main(["run", "--phases", "19,20", "--run-id", "run_x", "--tasks-dir", "tasks_rep3"]) == 2
    out, err = capsys.readouterr()
    assert ("error: phase 20 runs on the replication task set (seed 20261211, doc_shift 3, "
            "docs/posthoc_plan.md), but tasks_rep3/gemma3-12b-q4km/manifest.json was built with "
            "seed 20261210, doc_shift 2: pass --tasks-dir tasks_rep4") in err
    summary = _summary(out)
    assert summary[0] == "phase 19: ok" and len(summary) == 2
    assert summary[1].startswith("phase 20: did not run: phase 20 runs on the replication task "
                                 "set (seed 20261211, doc_shift 3")
    assert [j.out_dir for *_, j in seen] == [Path("results/run_x/phase19")] * 2


def test_new_model_phases_run_on_the_default_task_set(monkeypatch, tmp_path, capsys):
    # phases 17 (C4) and 18 (C5) are no replication phases: the default task set only
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    seen = _capture_conditions(monkeypatch)
    for combo in ("C4", "C5"):
        model = COMBOS[combo].model.id
        _task_manifest(Path(DEFAULT_TASKS_DIR), model)
        _task_manifest(Path("tasks_rep3"), model, **REP_SETS["tasks_rep3"])
    assert main(["run", "--phases", "17,18", "--run-id", "run_post3",
                 "--tasks-dir", "tasks_rep3"]) == 2
    assert _summary(capsys.readouterr().out) == [
        f"phase {n}: did not run: phase {n} runs on the default task set, but tasks_rep3/"
        f"{COMBOS[c].model.id}/manifest.json was built with seed 20261210, doc_shift 2: use the "
        "default --tasks-dir tasks" for n, c in ((17, "C4"), (18, "C5"))]
    assert seen == []
    assert main(["run", "--phases", "17,18", "--run-id", "run_post3"]) == 0
    assert [c for c, *_ in seen] == ["C4", "C4", "C5", "C5"]


def test_rotation_variable_checked_per_phase(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    seen = _capture_conditions(monkeypatch)
    # 13, 14 and 24 (batch 4, C6) run with rotation off only
    assert main(["run", "--phase", "13", "--run-id", "run_rot"]) == 2
    assert ("error: phase 13 needs LLAMA_ATTN_ROT_DISABLE=1 (rotation off, "
            "docs/posthoc_plan.md)") in capsys.readouterr().err
    assert main(["run", "--phase", "24", "--run-id", "run_rot4"]) == 2
    assert ("error: phase 24 needs LLAMA_ATTN_ROT_DISABLE=1 (rotation off, "
            "docs/posthoc_plan.md)") in capsys.readouterr().err
    monkeypatch.setenv(ROTATION_OFF_VAR, "0")
    for n, run_id in ((14, "run_rot"), (24, "run_rot4")):
        assert main(["run", "--phase", str(n), "--run-id", run_id]) == 2
        assert f"phase {n} needs LLAMA_ATTN_ROT_DISABLE=1" in capsys.readouterr().err
    assert seen == []
    # with it set, every other phase (registered or post-hoc) is refused
    monkeypatch.setenv(ROTATION_OFF_VAR, "1")
    for n, run_id in ((10, "run_post"), (1, "run1"), (17, "run_post3"), (18, "run_post3"),
                      (19, "run_rep3"), (20, "run_rep4"), (21, "run_post4"), (22, "run_post4"),
                      (23, "run_post4")):
        assert main(["run", "--phase", str(n), "--run-id", run_id]) == 2
        assert (f"error: phase {n} must run with attention rotation on: unset "
                "LLAMA_ATTN_ROT_DISABLE") in capsys.readouterr().err
    assert seen == [] and not (tmp_path / "results").exists()
    assert main(["run", "--phase", "13", "--run-id", "run_rot"]) == 0
    assert [(c, kv) for c, kv, _, _ in seen] == [("C1", "q4_0-q4_0")]
    assert seen[0][3].out_dir == Path("results") / "run_rot" / "phase13"
    assert main(["run", "--phase", "24", "--run-id", "run_rot4"]) == 0
    assert [(c, kv) for c, kv, _, _ in seen[1:]] == [("C6", "q4_0-q4_0")]
    assert seen[1][3].out_dir == Path("results") / "run_rot4" / "phase24"
    # =0 counts as unset: phase 1 runs
    seen.clear()
    monkeypatch.setenv(ROTATION_OFF_VAR, "0")
    assert main(["run", "--phase", "1"]) == 0
    assert [kv for _, kv, _, _ in seen] == ["f16-f16", "q4_0-q4_0"]


def test_batch_6_phases_need_rotation_on_and_the_default_task_set(monkeypatch, tmp_path, capsys):
    # docs/posthoc_plan.md, 6차 사후 탐색: phases 28-29 run with rotation on, on the default task
    # folder (batch 5's task files), as batch 5's 25-27 do
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    seen = _capture_conditions(monkeypatch)
    monkeypatch.setenv(ROTATION_OFF_VAR, "1")
    for n, run_id in ((25, "run_post5"), (26, "run_post5"), (27, "run_post5"), (28, "run_post6"),
                      (29, "run_post6")):
        assert main(["run", "--phase", str(n), "--run-id", run_id]) == 2
        assert (f"error: phase {n} must run with attention rotation on: unset "
                "LLAMA_ATTN_ROT_DISABLE") in capsys.readouterr().err
    assert main(["run", "--phases", "28,29", "--run-id", "run_post6"]) == 2
    assert _summary(capsys.readouterr().out) == [
        f"phase {n}: did not run: phase {n} must run with attention rotation on: unset "
        "LLAMA_ATTN_ROT_DISABLE" for n in (28, 29)]
    assert seen == [] and not (tmp_path / "results" / "run_post6" / "phase28" / ".lock").exists()
    # =0 counts as unset; a replication task set is refused
    monkeypatch.setenv(ROTATION_OFF_VAR, "0")
    gemma = COMBOS["C3"].model.id
    _task_manifest(Path(REPLICATION_TASKS_DIR), gemma, seed=REPLICATION_SEED,
                   doc_shift=REPLICATION_DOC_SHIFT)
    for n in (28, 29):
        assert main(["run", "--phase", str(n), "--run-id", "run_post6",
                     "--tasks-dir", REPLICATION_TASKS_DIR]) == 2
        assert (f"error: phase {n} runs on the default task set, but "
                "tasks_rep2/gemma3-12b-q4km/manifest.json was built with seed 20261209, "
                "doc_shift 1: use the default --tasks-dir tasks") in capsys.readouterr().err
    assert seen == []
    assert main(["run", "--phases", "28,29", "--run-id", "run_post6"]) == 0
    assert [(j.phase, c, kv) for c, kv, _, j in seen] == [(28, "C3", "q8_0-q4_0"),
                                                          (29, "C3", "q8_0-q4_0")]


def test_batch_6_phases_need_no_gen_tasks(monkeypatch, tmp_path, capsys):
    # 6차 실험: phases 28-29 reuse batch 5's Gemma S8.jsonl and S6.jsonl, built on the server for
    # phases 25-26: a task folder with only those two files and their manifest is all they need,
    # each phase reading its own scenario's file (recorded in job_meta.json's task files)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    monkeypatch.setattr(cli, "_port_free", lambda port: True)
    gemma = COMBOS["C3"].model.id
    model_dir = _write_task_files(Path(DEFAULT_TASKS_DIR), [
        _task(sc, n, d, r, model_id=gemma) for sc in (Scenario.S8, Scenario.S6) for n in LENGTHS
        for d in range(5) for r in range(5)])
    manifest = json.loads((model_dir / "manifest.json").read_text())
    loaded = []

    def condition(combo, kv, job, capture=False):     # what a condition reads first: its tasks
        tasks = job.tasks()
        loaded.append((job.phase, kv.label, {t.scenario for t in tasks}, len(tasks),
                       dict(job._task_files)))
        return "ok"

    monkeypatch.setattr(cli, "_run_one_condition", condition)
    assert main(["run", "--phases", "28,29", "--run-id", "run_post6"]) == 0
    assert _summary(capsys.readouterr().out) == ["phase 28: ok", "phase 29: ok"]
    assert loaded == [
        (28, "q8_0-q4_0", {Scenario.S8}, 200, {"S8.jsonl": manifest["S8.jsonl"]}),
        (29, "q8_0-q4_0", {Scenario.S6}, 200, {"S6.jsonl": manifest["S6.jsonl"]})]
    assert sorted(p.name for p in model_dir.iterdir()) == ["S6.jsonl", "S8.jsonl", "manifest.json"]
    # a task file missing: that phase does not run and names it (runbook step 19 sends the
    # message home rather than running gen-tasks); the other phase runs
    (model_dir / "S8.jsonl").unlink()
    loaded.clear()
    assert main(["run", "--phases", "28,29", "--run-id", "run_x"]) == 2
    out = capsys.readouterr().out
    assert _summary(out) == [
        "phase 28: did not run: tasks/gemma3-12b-q4km/S8.jsonl not found: run `python -m "
        "memcliff gen-tasks --model-id gemma3-12b-q4km ...` first", "phase 29: ok"]
    assert [x[:2] for x in loaded] == [(29, "q8_0-q4_0")]


def test_rerun_subset_needs_preregistration(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: False)
    assert main(["rerun-subset"]) != 0
    assert "preregistration" in capsys.readouterr().err


def test_run_phase_uses_full_grid(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    seen = _capture_conditions(monkeypatch)
    assert main(["run", "--phase", "1"]) == 0
    job = seen[0][3]
    assert job.out_dir == Path("results") / "run1" / "phase1" and job.phase == 1
    assert len(job.cells) == 4 * len(LENGTHS) * 5 * 5   # S1, S2, S3, S3c
    assert job.retry_oom is False and job.allow_reduced_ctx is False


def test_retry_oom_option_reaches_the_job(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    seen = _capture_conditions(monkeypatch)
    assert main(["run", "--phase", "5", "--retry-oom", "--allow-reduced-ctx"]) == 0
    assert all(job.retry_oom and job.allow_reduced_ctx for *_, job in seen)


# ---------------------------------------------------------------- copy-check
CC_ANSWERS = {S1: "smoked paprika", S2: "4817305", S3: "0123456789abcdef0123456789abcdef",
              S3C: "the quiet river runs past the old stone bridge"}


def _cc_tasks() -> list[Task]:
    return [_task(sc, 2048, d, r, answer=CC_ANSWERS[sc])
            for sc in (S1, S2, S3, S3C) for d in range(5) for r in range(5)]


def _cc_records(tasks, wrong=(), invalid=()) -> dict[str, dict]:
    recs = {}
    for t in tasks:
        key = trial_key("C1", "f16-f16", t.scenario, t.length, t.depth_idx, t.rep)
        slot = (t.scenario, t.depth_idx * 5 + t.rep)
        out = "I don't know." if slot in wrong else f"The answer is {t.answer}."
        recs[key] = {"trial": key, "valid": slot not in invalid, "output": out}
    return recs


def test_copy_check_all_correct_passes():
    tasks = _cc_tasks()
    table = cli.copy_check_table(tasks, _cc_records(tasks), "C1", F16)
    assert table == {S1: (25, 25), S2: (25, 25), S3: (25, 25), S3C: (25, 25)}
    assert cli.copy_check_verdict(table) == (True, [])


def test_copy_check_24_of_25_passes_23_fails():
    tasks = _cc_tasks()
    table = cli.copy_check_table(tasks, _cc_records(tasks, wrong={(S2, 3), (S1, 0), (S1, 9)}),
                                 "C1", F16)
    assert table[S2] == (24, 25) and table[S1] == (23, 25)
    ok, messages = cli.copy_check_verdict(table)
    assert not ok and "S1" in messages[0] and "S2" not in messages[0]


def test_copy_check_invalid_and_missing_are_not_correct():
    tasks = _cc_tasks()
    recs = _cc_records(tasks, invalid={(S2, 0), (S2, 1)})
    del recs[trial_key("C1", "f16-f16", S3C, 2048, 0, 0)]
    table = cli.copy_check_table(tasks, recs, "C1", F16)
    assert table[S2] == (23, 25) and table[S3C] == (24, 25)


def test_copy_check_s3_failure_says_hash_length():
    tasks = _cc_tasks()
    table = cli.copy_check_table(tasks, _cc_records(tasks, wrong={(S3, i) for i in range(5)}),
                                 "C1", F16)
    ok, messages = cli.copy_check_verdict(table)
    assert not ok and any("hash length" in m for m in messages)


def test_copy_check_command_end_to_end(monkeypatch, tmp_path, capsys):
    tasks = _cc_tasks()
    _write_task_files(tmp_path / "tasks", tasks)
    job_seen = []

    def fake_condition(combo, kv, job, capture=False):
        job_seen.append(job)
        job.answers_path(kv).parent.mkdir(parents=True, exist_ok=True)
        recs = _cc_records(job.tasks(), wrong={(S3, i) for i in range(3)})
        # an earlier wrong record for an S1 trial is superseded by the last one
        first = trial_key("C1", "f16-f16", S1, 2048, 0, 0)
        lines = [json.dumps({"trial": first, "valid": True, "output": "no idea"})]
        lines += [json.dumps(r) for r in recs.values()]
        job.answers_path(kv).write_text("\n".join(lines) + "\n")
        return "ok"

    monkeypatch.setattr(cli, "_run_one_condition", fake_condition)
    monkeypatch.setattr(cli, "_port_free", lambda port: True)
    rc = main(["copy-check", "--tasks-dir", str(tmp_path / "tasks"),
               "--results-dir", str(tmp_path / "results")])
    out, err = capsys.readouterr()
    assert rc != 0 and "hash length" in err
    assert len(job_seen[0].tasks()) == 100
    assert "S3" in out and "22/25" in out and "25/25" in out


# ---------------------------------------------------------------- gen-tasks
@pytest.fixture
def gen_env(monkeypatch, tmp_path, tok, essays):
    essay_dir = tmp_path / "essays"
    essay_dir.mkdir()
    for i, text in enumerate(essays):
        (essay_dir / f"{i:02d}.txt").write_text(text)
    binary = tmp_path / "llama-server"
    binary.write_text("#!/bin/sh\n")
    binary.chmod(0o755)
    model = tmp_path / "tiny.gguf"
    model.write_bytes(b"GGUF")
    w = World()
    monkeypatch.setattr(cli, "LlamaServer", w.server_cls)
    monkeypatch.setattr(cli, "ServerTokenizer", lambda base_url, **k: tok)
    monkeypatch.setattr(cli, "probe_features", lambda b: NO_FEATS)
    monkeypatch.setattr(cli, "_port_free", lambda port: True)
    args = ["gen-tasks", "--model-id", "llama31-8b-q4km", "--binary", str(binary),
            "--model-path", str(model), "--essays", str(essay_dir),
            "--tasks-dir", str(tmp_path / "tasks")]
    return w, args, tmp_path / "tasks" / "llama31-8b-q4km"


def test_gen_tasks_writes_tasks_and_manifest(gen_env):
    w, args, model_dir = gen_env
    assert main(args + ["--lengths", "2048", "--reps", "1", "--scenarios", "S1,S2"]) == 0
    manifest = json.loads((model_dir / "manifest.json").read_text())
    assert manifest.pop("generator") == tasks_mod.TASKS_GENERATOR
    assert set(manifest) == {"S1.jsonl", "S2.jsonl"}
    for name, sha in manifest.items():
        assert sha == hashlib.sha256((model_dir / name).read_bytes()).hexdigest()
    tasks = read_tasks(model_dir / "S1.jsonl")
    assert len(tasks) == 5 and {t.length for t in tasks} == {2048} and {t.rep for t in tasks} == {0}
    [srv] = w.servers
    assert srv.ctx == cli.GEN_TASKS_CTX and srv.stopped
    assert srv.cmd[srv.cmd.index("-m") + 1].endswith("tiny.gguf")


def test_gen_tasks_keeps_existing_files_unless_forced(gen_env):
    w, args, model_dir = gen_env
    small = args + ["--lengths", "2048", "--reps", "1", "--scenarios", "S1"]
    assert main(small) == 0
    before = (model_dir / "S1.jsonl").read_bytes()
    assert main(small) == 0
    assert len(w.servers) == 1  # nothing to build, no server
    assert main(small + ["--force"]) == 0
    assert len(w.servers) == 2 and (model_dir / "S1.jsonl").read_bytes() == before


def test_gen_tasks_does_not_relabel_files_of_an_older_generator(gen_env, capsys):
    # pulling a commit that bumps TASKS_GENERATOR and running gen-tasks without --force must
    # not keep the old files under a manifest that now says they are new
    w, args, model_dir = gen_env
    small = args + ["--lengths", "2048", "--reps", "1", "--scenarios", "S1"]
    assert main(small) == 0
    _rewrite_manifest(model_dir, generator=None)        # as written before the version existed
    assert main(small) == 2
    assert "older generator (version 1); rebuild: gen-tasks --force" in capsys.readouterr().err
    assert len(w.servers) == 1                          # nothing was built
    assert "generator" not in json.loads((model_dir / "manifest.json").read_text())
    assert main(small + ["--force"]) == 0
    assert json.loads((model_dir / "manifest.json").read_text())["generator"] == 2


def _rep2_args(args: list[str], tasks_dir: Path) -> list[str]:
    """`args` with --tasks-dir replaced by `tasks_dir`."""
    i = args.index("--tasks-dir")
    return args[:i + 1] + [str(tasks_dir)] + args[i + 2:]


def test_gen_tasks_manifest_records_seed_and_doc_shift_only_when_not_default(gen_env, tmp_path):
    w, args, model_dir = gen_env
    small = args + ["--lengths", "2048", "--reps", "1", "--scenarios", "S1"]
    assert main(small) == 0
    default = json.loads((model_dir / "manifest.json").read_text())
    assert set(default) == {"S1.jsonl", "generator"}
    # the defaults given explicitly: the same manifest, no new keys
    assert main(small + ["--seed", str(SEED), "--doc-shift", "0", "--force"]) == 0
    assert json.loads((model_dir / "manifest.json").read_text()) == default
    for i, (extra, seed, shift) in enumerate(((["--seed", "20261209"], 20261209, 0),
                                              (["--doc-shift", "1"], SEED, 1),
                                              (["--seed", "20261209", "--doc-shift", "1"],
                                               20261209, 1))):
        rep_dir = tmp_path / f"tasks_rep{i}"
        assert main(_rep2_args(small, rep_dir) + extra) == 0
        manifest = json.loads((rep_dir / model_dir.name / "manifest.json").read_text())
        assert manifest == {"S1.jsonl": manifest["S1.jsonl"], "generator": 2,
                            "seed": seed, "doc_shift": shift}
        assert tasks_mod.TASKS_GENERATOR == 2


@pytest.mark.parametrize("force", [False, True])
def test_gen_tasks_refuses_to_mix_task_sets(gen_env, capsys, force):
    w, args, model_dir = gen_env
    small = args + ["--lengths", "2048", "--reps", "1"]
    more = ["--force"] if force else []
    rep2 = ["--seed", "20261209", "--doc-shift", "1"]
    assert main(small + ["--scenarios", "S1"]) == 0
    before = (model_dir / "manifest.json").read_text()
    assert main(small + ["--scenarios", "S2"] + rep2 + more) == 2
    assert (f"error: {model_dir} was built with seed {SEED}, doc_shift 0; use another "
            "--tasks-dir") in capsys.readouterr().err
    assert len(w.servers) == 1 and not (model_dir / "S2.jsonl").exists()
    assert (model_dir / "manifest.json").read_text() == before
    # the other way round: a replication folder refuses the defaults (and other settings)
    shutil.rmtree(model_dir)
    assert main(small + ["--scenarios", "S1"] + rep2) == 0
    capsys.readouterr()
    for extra in ([], ["--doc-shift", "1"], ["--seed", "20261209", "--doc-shift", "2"]):
        assert main(small + ["--scenarios", "S1,S2"] + extra + more) == 2
        assert (f"error: {model_dir} was built with seed 20261209, doc_shift 1; use another "
                "--tasks-dir") in capsys.readouterr().err
    assert len(w.servers) == 2 and not (model_dir / "S2.jsonl").exists()
    # the same settings may add scenarios
    assert main(small + ["--scenarios", "S1,S2"] + rep2 + more) == 0
    manifest = json.loads((model_dir / "manifest.json").read_text())
    assert {"S1.jsonl", "S2.jsonl"} <= set(manifest) and manifest["seed"] == 20261209


def test_gen_tasks_passes_seed_and_doc_shift_to_build_tasks(gen_env, monkeypatch, tmp_path,
                                                            capsys):
    w, args, model_dir = gen_env
    seen = []
    real = cli.build_tasks

    def spy(*a, **k):
        seen.append((k["seed"], k["doc_shift"]))
        return real(*a, **k)

    monkeypatch.setattr(cli, "build_tasks", spy)
    small = args + ["--lengths", "2048", "--reps", "1", "--scenarios", "S1"]
    assert main(small) == 0
    assert main(_rep2_args(small, tmp_path / "tasks_rep2")
                + ["--seed", "20261209", "--doc-shift", "1"]) == 0
    assert seen == [(SEED, 0), (20261209, 1)]
    assert main(small + ["--doc-shift", "-1"]) == 2
    assert "--doc-shift must be 0 or more" in capsys.readouterr().err
    assert len(seen) == 2


def test_gen_tasks_s7_adds_only_its_file(gen_env):
    # post-hoc phases 15-16: gen-tasks --scenarios S7 into a task folder in use adds S7.jsonl
    # and its manifest entry; the other task files and manifest entries stay byte for byte
    w, args, model_dir = gen_env
    small = args + ["--lengths", "2048", "--reps", "1"]
    assert main(small + ["--scenarios", "S1,S2"]) == 0
    before = {p.name: p.read_bytes() for p in model_dir.glob("*.jsonl")}
    manifest = json.loads((model_dir / "manifest.json").read_text())
    assert main(small + ["--scenarios", "S7"]) == 0
    assert {p.name: p.read_bytes() for p in model_dir.glob("*.jsonl")
            if p.name != "S7.jsonl"} == before
    sha = hashlib.sha256((model_dir / "S7.jsonl").read_bytes()).hexdigest()
    assert json.loads((model_dir / "manifest.json").read_text()) == {**manifest,
                                                                       "S7.jsonl": sha}
    s7 = read_tasks(model_dir / "S7.jsonl")
    assert len(s7) == 5 and all(t.scenario is Scenario.S7 and len(t.distractors) == 7
                                for t in s7)


def test_gen_tasks_s7h_adds_only_its_file(gen_env):
    # post-hoc phases 21-22: gen-tasks --scenarios S7h into a task folder in use (S1, S7)
    # adds S7h.jsonl and its manifest entry; the other task files and entries stay byte for byte
    w, args, model_dir = gen_env
    small = args + ["--lengths", "2048", "--reps", "1"]
    assert main(small + ["--scenarios", "S1,S7"]) == 0
    before = {p.name: p.read_bytes() for p in model_dir.glob("*.jsonl")}
    manifest = json.loads((model_dir / "manifest.json").read_text())
    assert main(small + ["--scenarios", "S7h"]) == 0
    assert {p.name: p.read_bytes() for p in model_dir.glob("*.jsonl")
            if p.name != "S7h.jsonl"} == before
    sha = hashlib.sha256((model_dir / "S7h.jsonl").read_bytes()).hexdigest()
    assert json.loads((model_dir / "manifest.json").read_text()) == {**manifest,
                                                                       "S7h.jsonl": sha}
    s7h = read_tasks(model_dir / "S7h.jsonl")
    s7 = {(t.depth_idx, t.rep): t for t in read_tasks(model_dir / "S7.jsonl")}
    assert len(s7h) == 5 and all(t.scenario is Scenario.S7H and len(t.distractors) == 7
                                 for t in s7h)
    for t in s7h:
        same = s7[t.depth_idx, t.rep]
        assert re.fullmatch(r"[0-9a-f]{32}", t.answer) and t.answer not in same.prompt
        # the same question (the text after the document)
        assert t.prompt.rsplit("\n\n", 1)[1] == same.prompt.rsplit("\n\n", 1)[1]


def _option(args: list[str], name: str) -> str:
    return args[args.index(name) + 1]


def test_phases_23_24_run_on_the_qwen_tasks_up_to_16k(gen_env, monkeypatch, tmp_path, capsys):
    # post-hoc batch 4 (docs/posthoc_plan.md): gen-tasks --model-id qwen25-7b-q4km --scenarios
    # S2,S7 --lengths 2048,4096,8192,16384 builds what phases 23 and 24 need; no longer task
    w, args, _ = gen_env
    qwen = COMBOS["C6"].model.id
    args = [qwen if a == "llama31-8b-q4km" else a for a in args]
    assert main(args + ["--scenarios", "S2,S7", "--lengths", "2048,4096,8192,16384"]) == 0
    model_dir = Path(_option(args, "--tasks-dir")) / qwen
    assert sorted(json.loads((model_dir / "manifest.json").read_text())) == [
        "S2.jsonl", "S7.jsonl", "generator"]
    for sc in ("S2", "S7"):
        built = read_tasks(model_dir / f"{sc}.jsonl")
        assert len(built) == 4 * 25 and {t.length for t in built} == set(QWEN_LENGTHS)
    monkeypatch.setattr(cli, "run_condition", w.run_condition)
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    w.slot_cap = QWEN_CTX       # llama.cpp caps the slot at Qwen2.5-7B's training context
    common = ["--binary", _option(args, "--binary"), "--model-path", _option(args, "--model-path"),
              "--tasks-dir", _option(args, "--tasks-dir"),
              "--results-dir", str(tmp_path / "results")]
    labels = ["f16-f16", "q4_0-q4_0", "q4_0-f16", "f16-q4_0"]
    assert main(["run", "--phase", "23", "--run-id", "run_post4", *common]) == 0
    # phase 24 only with rotation off
    assert main(["run", "--phase", "24", "--run-id", "run_rot4", *common]) == 2
    assert "phase 24 needs LLAMA_ATTN_ROT_DISABLE=1" in capsys.readouterr().err
    monkeypatch.setenv(ROTATION_OFF_VAR, "1")
    assert main(["run", "--phase", "24", "--run-id", "run_rot4", *common]) == 0
    for run_id, n, kvs in (("run_post4", 23, labels), ("run_rot4", 24, ["q4_0-q4_0"])):
        folder = tmp_path / "results" / run_id / f"phase{n}"
        assert [(s["phase"], s["combo"], s["kv"], s["status"], s["ctx_used"], s["oom_lengths"])
                for s in map(json.loads, (folder / "status.jsonl").read_text().splitlines())
                ] == [(n, "C6", kv, "ok", QWEN_CTX, []) for kv in kvs]
        meta = json.loads((folder / "job_meta.json").read_text())
        assert meta["tasks"] == {"model_id": qwen, "files": {
            name: sha for name, sha in json.loads((model_dir / "manifest.json").read_text())
            .items() if name != "generator"}}
        for kv in kvs:
            recs = cli._last_records(folder / f"answers_C6_{kv}.jsonl")
            assert len(recs) == 200 and all(r["valid"] for r in recs.values())
            assert {int(k.split("|")[3]) for k in recs} == set(QWEN_LENGTHS)
            assert {r["ctx"] for r in recs.values()} == {QWEN_CTX}
    # each condition sent the 200 tasks of 2K-16K, at C6's server ctx (its training context)
    assert sorted(len(call) for call in w.calls) == [200] * 5
    assert {n for call in w.calls for n in call} == set(QWEN_LENGTHS)
    assert {s.ctx for s in w.servers[1:]} == {QWEN_CTX} and w.tried[1:] == [QWEN_CTX] * 5
    # run --phases: complete phases are skipped with their trial counts
    monkeypatch.delenv(ROTATION_OFF_VAR)
    capsys.readouterr()
    assert main(["run", "--phases", "23", "--run-id", "run_post4", *common]) == 0
    assert "phase 23: already complete (800 trials recorded in" in capsys.readouterr().out
    monkeypatch.setenv(ROTATION_OFF_VAR, "1")
    assert main(["run", "--phases", "24", "--run-id", "run_rot4", *common]) == 0
    assert "phase 24: already complete (200 trials recorded in" in capsys.readouterr().out
    assert len(w.servers) == 6                      # gen-tasks, then one per condition


def test_phase_lengths_decide_the_tasks_a_phase_needs(world, monkeypatch, tmp_path, capsys):
    # phase 23 needs its 4 lengths, and only those; a phase of all lengths (18, C5) still needs
    # every one of them
    w = world()
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    monkeypatch.setattr(cli, "probe_features", lambda b: NO_FEATS)
    files = _job(tmp_path, [_task(S1, 2048)])            # for its binary and model files
    common = ["--binary", str(files.binary), "--model-path", str(files.model_path),
              "--tasks-dir", str(tmp_path / "tasks"), "--results-dir", str(tmp_path / "results")]
    qwen, llama3b = COMBOS["C6"].model.id, COMBOS["C5"].model.id
    _write_task_files(tmp_path / "tasks", [
        _task(sc, n, d, r, model_id=qwen) for sc in (S2, Scenario.S7) for n in (2048, 4096, 8192)
        for d in range(5) for r in range(5)])
    _write_task_files(tmp_path / "tasks", [
        _task(sc, n, d, r, model_id=llama3b) for sc in (S1, Scenario.S7) for n in QWEN_LENGTHS
        for d in range(5) for r in range(5)])
    assert main(["run", "--phase", "23", "--run-id", "run_post4", *common]) == 2
    assert ("50 of the 200 tasks this command needs are not in "
            f"{tmp_path / 'tasks' / qwen} (e.g. S2 length 16384 depth_idx 0 rep 0)"
            ) in capsys.readouterr().err
    assert main(["run", "--phase", "18", "--run-id", "run_post3", *common]) == 2
    assert ("200 of the 400 tasks this command needs are not in "
            f"{tmp_path / 'tasks' / llama3b} (e.g. S1 length 32768 depth_idx 0 rep 0)"
            ) in capsys.readouterr().err
    assert w.servers == []


def _qwen_setup(monkeypatch, tmp_path) -> list[str]:
    """C6 task files (S2, S7 x QWEN_LENGTHS x every depth and rep) and the options of a
    command on them."""
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    monkeypatch.setattr(cli, "probe_features", lambda b: NO_FEATS)
    files = _job(tmp_path, [_task(S1, 2048)])            # for its binary and model files
    _write_task_files(tmp_path / "tasks", [
        _task(sc, n, d, r, model_id=COMBOS["C6"].model.id) for sc in (S2, Scenario.S7)
        for n in QWEN_LENGTHS for d in range(5) for r in range(5)])
    return ["--binary", str(files.binary), "--model-path", str(files.model_path),
            "--tasks-dir", str(tmp_path / "tasks"), "--results-dir", str(tmp_path / "results")]


def _job_status(tmp_path: Path, run_id: str, job: str) -> list[dict]:
    path = tmp_path / "results" / run_id / job / "status.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_c6_conditions_start_the_server_at_the_combos_ctx(world, monkeypatch, tmp_path):
    # llama.cpp caps Qwen2.5-7B's slot at its training context: C6's conditions (dry-run and
    # phases) request that ctx (config.Combo.ctx = QWEN_CTX), so the slot check passes
    w = world(slot_cap=QWEN_CTX)
    common = _qwen_setup(monkeypatch, tmp_path)
    assert main(["dry-run", "--combo", "C6", "--run-id", "run_post4", *common]) == 0
    assert main(["run", "--phase", "23", "--run-id", "run_post4", *common]) == 0
    assert w.tried == [QWEN_CTX] * 8
    for job in ("dry_run_C6", "phase23"):
        assert [(s["status"], s["ctx_used"]) for s in _job_status(tmp_path, "run_post4", job)
                ] == [("ok", QWEN_CTX)] * 4
    # at CTX_SIZE the capped slot would fail the check (what C6 got before Combo.ctx)
    monkeypatch.setitem(cli.COMBOS, "C6", replace(COMBOS["C6"], ctx=cli.CTX_SIZE))
    assert main(["run", "--phase", "23", "--run-id", "run_x", *common]) == 1
    lines = _job_status(tmp_path, "run_x", "phase23")
    assert [s["status"] for s in lines] == ["error"] * 4
    assert all(s["detail"].startswith("n_ctx mismatch: requested ctx 131072, the server slot "
                                      "holds only 32768 tokens") for s in lines)


def test_c6_out_of_memory_at_its_ctx_and_its_ladder(world, monkeypatch, tmp_path):
    # the ladder of --allow-reduced-ctx starts at the combo's ctx (for CTX_SIZE combos it is
    # config.ctx_ladder() as before)
    assert cli._combo_ladder(COMBOS["C1"]) == list(ctx_ladder())
    assert cli._combo_ladder(COMBOS["C6"]) == [QWEN_CTX, 18432, 10240, 6144, 4096]
    w = world(max_ctx=20000, slot_cap=QWEN_CTX)
    common = _qwen_setup(monkeypatch, tmp_path)
    assert main(["run", "--phase", "23", "--run-id", "run_post4", *common]) == 1
    assert w.tried == [QWEN_CTX] * 4                     # nothing at a smaller ctx
    lines = _job_status(tmp_path, "run_post4", "phase23")
    assert {(s["status"], s["ctx_used"]) for s in lines} == {("oom", None)}
    assert all(s["detail"].startswith("out of memory at ctx 32768: llama-server did not start")
               for s in lines)
    w.tried.clear()
    assert main(["run", "--phase", "23", "--run-id", "run_x", "--allow-reduced-ctx",
                 *common]) == 0
    assert w.tried == [QWEN_CTX, 18432] * 4               # 18432 holds 16384 + CTX_HEADROOM
    assert {(s["status"], s["ctx_used"], tuple(s["oom_lengths"]))
            for s in _job_status(tmp_path, "run_x", "phase23")} == {("ok", 18432, ())}


def test_a_document_longer_than_the_combos_ctx_is_refused(monkeypatch, tmp_path, capsys):
    # a command whose cells do not fit the combo's server ctx stops before anything is written
    # (placement-check --combo C6 at its default 129024 tokens, say); CTX_SIZE fits all lengths
    monkeypatch.chdir(tmp_path)
    args = cli._parser().parse_args(["dry-run", "--combo", "C6"])
    with pytest.raises(cli.SetupError, match=re.escape(
            "C6 runs at server ctx 32768 (config.Combo.ctx), which holds documents of at most "
            "30720 tokens; this command needs 32768, 129024")):
        cli._make_job(args, "x", "x", COMBOS["C6"], (S2,),
                      cli._cells((S2,), (16384, 32768, 129024), (2,), (0,)))
    assert cli._make_job(args, "x", "x", C1, (S1,), cli._cells((S1,), LENGTHS, (2,), (0,)))
    seen = _capture_conditions(monkeypatch)
    monkeypatch.setattr(cli, "DRY_RUN_LENGTHS", (2048, 65536))
    assert main(["dry-run", "--combo", "C6", "--run-id", "run_post4"]) == 2
    assert "error: C6 runs at server ctx 32768" in capsys.readouterr().err
    assert seen == [] and not (tmp_path / "results").exists()


def test_gen_tasks_s6_needs_log_file(gen_env, tmp_path, capsys):
    w, args, _ = gen_env
    rc = main(args + ["--lengths", "2048", "--reps", "1", "--logs", str(tmp_path / "none.log")])
    assert rc != 0 and "S6" in capsys.readouterr().err and w.servers == []


def test_gen_tasks_prints_the_s6_tasks_fitted_by_cutting_an_edge_line(gen_env, monkeypatch,
                                                                      tmp_path, log_lines,
                                                                      capsys):
    # docs/posthoc_plan.md, 5차 실험: the keys of the S6 tasks _refit_log_prompt fitted are
    # printed after the file line, so the runbook can have them written down
    w, args, model_dir = gen_env
    logs = tmp_path / "openssh.log"
    logs.write_text("\n".join(log_lines) + "\n")
    real = cli.build_tasks

    def spy(*a, **k):
        k["on_refit"]("llama31-8b-q4km|S6|2048|3|0")
        return real(*a, **k)

    monkeypatch.setattr(cli, "build_tasks", spy)
    assert main(args + ["--lengths", "2048", "--reps", "1", "--scenarios", "S6",
                        "--logs", str(logs)]) == 0
    out = capsys.readouterr().out
    assert ("  S6: 1 of 5 tasks fitted by cutting an edge line: llama31-8b-q4km|S6|2048|3|0"
            in out.splitlines())
    monkeypatch.setattr(cli, "build_tasks", real)
    assert main(args + ["--lengths", "2048", "--reps", "1", "--scenarios", "S6", "--force",
                        "--logs", str(logs)]) == 0
    assert "fitted by cutting" not in capsys.readouterr().out


def test_gen_tasks_sysmon_option(capsys):
    g = cli._parser().parse_args(["gen-tasks", "--model-id", "llama31-8b-q4km"])
    assert g.sysmon == "data/sysmon/evtx_data.csv" == sysmon.SYSMON_PATH
    assert cli._parser().parse_args(["gen-tasks", "--model-id", "llama31-8b-q4km",
                                     "--sysmon", "x.csv"]).sysmon == "x.csv"
    assert main(["gen-tasks", "--help"]) == 0
    out = capsys.readouterr().out
    assert "--sysmon" in out and "Sysmon CSV for S8" in out


def test_gen_tasks_s8_needs_the_sysmon_file(gen_env, tmp_path, capsys):
    w, args, model_dir = gen_env
    missing = tmp_path / "none.csv"
    rc = main(args + ["--lengths", "2048", "--reps", "1", "--scenarios", "S8",
                      "--sysmon", str(missing)])
    err = capsys.readouterr().err
    assert rc == 2 and "S8" in err and str(missing) in err
    assert "run scripts/fetch_data.sh sysmon" in err and "Traceback" not in err
    assert w.servers == [] and not (model_dir / "S8.jsonl").exists()


def test_gen_tasks_s8_refuses_a_sysmon_file_of_another_sha256(gen_env, capsys):
    w, args, model_dir = gen_env
    rc = main(args + ["--lengths", "2048", "--reps", "1", "--scenarios", "S8",
                      "--sysmon", str(SYSMON_TINY)])
    err = capsys.readouterr().err
    assert rc == 2 and err.startswith("error: ") and "Traceback" not in err
    assert hashlib.sha256(SYSMON_TINY.read_bytes()).hexdigest() in err
    assert sysmon.SYSMON_SHA256 in err and "scripts/fetch_data.sh sysmon" in err
    assert w.servers == [] and not (model_dir / "S8.jsonl").exists()


def test_gen_tasks_s8_builds_from_the_sysmon_file(gen_env, monkeypatch, tmp_path, capsys):
    # post-hoc batch 5: gen-tasks --scenarios S8 adds S8.jsonl (here from a synthetic log,
    # accepted as the pinned file)
    w, args, model_dir = gen_env
    path = tmp_path / "evtx_data.csv"
    path.write_bytes(synthetic_sysmon_csv(400).encode("utf-8"))
    monkeypatch.setattr(sysmon, "SYSMON_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    assert main(args + ["--lengths", "2048", "--reps", "1", "--scenarios", "S8",
                        "--sysmon", str(path)]) == 0
    tasks = read_tasks(model_dir / "S8.jsonl")
    assert len(tasks) == 5 and {t.scenario for t in tasks} == {Scenario.S8}
    assert all(re.fullmatch(r"[0-9a-f]{64}", t.answer) and t.distractors for t in tasks)
    sha = hashlib.sha256((model_dir / "S8.jsonl").read_bytes()).hexdigest()
    assert f"{model_dir / 'S8.jsonl'}: 5 tasks, sha256 {sha[:16]}, " in capsys.readouterr().out
    assert json.loads((model_dir / "manifest.json").read_text())["S8.jsonl"] == sha


def test_gen_tasks_always_builds_s1(gen_env, monkeypatch):
    # the memory curve's long request is an S1 task of every model (design 12-B), so gen-tasks
    # builds S1 besides the scenarios of the model's phases (design 12-D: C2 runs only S3).
    # S4 is in no phase since design 12-C: gen-tasks no longer builds it
    assert cli.MEMORY_LONG_SCENARIO == S1
    # (S7: post-hoc phases 15 on C1 and 16 on C3)
    # (batch 5: S8 on C1, phase 27)
    assert cli._model_scenarios("llama31-8b-q4km") == (S1, S2, S3, S3C, Scenario.S6,
                                                       Scenario.S7, Scenario.S8)
    assert cli._model_scenarios("llama31-8b-q8") == (S1, S3)
    # post-hoc batch 3: C4 and C5 (phases 17, 18) S1 and S7; the replication phases 19, 20
    # add nothing to C3; batch 4: S7h on C3 and C5 (phases 21, 22); batch 5: S6 and S8 on C3
    # (phases 25, 26)
    assert cli._model_scenarios("gemma3-12b-q4km") == (S1, S2, S3, Scenario.S6, Scenario.S7,
                                                       Scenario.S7H, Scenario.S8)
    assert cli._model_scenarios("gemma3-4b-q4km") == (S1, Scenario.S7)
    assert cli._model_scenarios("llama32-3b-q4km") == (S1, Scenario.S7, Scenario.S7H)
    # C6 (phases 23-24): S2 and S7 (the plan builds only these, --lengths up to 16384)
    assert cli._model_scenarios("qwen25-7b-q4km") == (S1, S2, Scenario.S7)
    # also for a model none of whose phases runs S1 (here: only phase 3 of C3, S3)
    with monkeypatch.context() as m:
        m.setattr(cli, "PHASES", tuple(p for p in cli.PHASES if p.number == 4))
        assert cli._model_scenarios("gemma3-12b-q4km") == (S1, S3)
    # through the command: C2 gets S1 and S3 task files, nothing else
    w, args, _ = gen_env
    args = [("llama31-8b-q8" if a == "llama31-8b-q4km" else a) for a in args]
    model_dir = Path(args[args.index("--tasks-dir") + 1]) / "llama31-8b-q8"
    assert main(args + ["--lengths", "2048", "--reps", "1"]) == 0
    manifest = json.loads((model_dir / "manifest.json").read_text())
    assert sorted(k for k in manifest if k != "generator") == ["S1.jsonl", "S3.jsonl"]
    assert len(w.servers) == 1


def test_load_log_lines(tmp_path):
    p = tmp_path / "a.log"
    p.write_text("one\n\n  \ntwo\r\nthree\n")
    assert cli.load_log_lines(p) == ["one", "two", "three"]
    assert cli.load_log_lines(p, max_lines=2) == ["one", "two"]


# ---------------------------------------------------------------- memory-curve
def test_memory_curve_needs_nvidia_smi(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    monkeypatch.setattr(memory, "nvidia_smi_available", lambda: False)
    called = []
    monkeypatch.setattr(cli, "measure_memory_curve", lambda *a, **k: called.append(a) or [])
    assert main(["memory-curve", "--combo", "C1"]) != 0
    assert "nvidia-smi" in capsys.readouterr().err and called == []


def test_memory_curve_refuses_c6(monkeypatch, tmp_path, capsys):
    # its points go up to CTX_SIZE, above C6's server ctx (QWEN_CTX); docs/posthoc_plan.md plans
    # no C6 curve. Refused before anything is checked or written
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    monkeypatch.setattr(cli, "measure_memory_curve", lambda *a, **k: pytest.fail("must not start"))
    assert main(["memory-curve", "--combo", "C6", "--allow-no-gpu"]) == 2
    assert ("error: memory-curve measures at server ctx up to 131072, but C6 runs at 32768 "
            "(config.Combo.ctx: llama.cpp caps a larger ctx at the model's training context); "
            "docs/posthoc_plan.md plans no C6 curve") in capsys.readouterr().err
    assert not (tmp_path / "results").exists()


def _memory_tasks(tasks_dir: Path, combo_id: str, lengths=LENGTHS) -> list[Task]:
    """S1 task files of the combo's model holding the task memory-curve sends at each ctx
    (depth_idx 2, rep 0, length ctx - 2048)."""
    tasks = [_task(S1, n, 2, 0, model_id=COMBOS[combo_id].model.id) for n in lengths]
    _write_task_files(tasks_dir, tasks)
    return tasks


# design 12-D: C2 and C3 run f16-f16 and q4_0-q4_0 only (no 8-bit KV), so their curves too;
# C4 and C5 (post-hoc batch 3, no registered phase) those of their post-hoc phase, the same two
@pytest.mark.parametrize("combo, n_kvs", [("C1", 6), ("C2", 2), ("C3", 2), ("C4", 2), ("C5", 2)])
def test_memory_curve_kvs_and_ctxs(monkeypatch, tmp_path, combo, n_kvs):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    monkeypatch.setattr(memory, "nvidia_smi_available", lambda: False)
    monkeypatch.setattr(cli, "probe_features", lambda b: NO_FEATS)
    monkeypatch.setattr(cli, "_port_free", lambda port: True)
    calls = []
    monkeypatch.setattr(cli, "measure_memory_curve", lambda *a, **k: calls.append((a, k)) or [])
    job = _job(tmp_path, [_task(S1, 2048)])
    _memory_tasks(tmp_path / "tasks", combo)
    assert main(["memory-curve", "--combo", combo, "--allow-no-gpu", "--binary", str(job.binary),
                 "--model-path", str(job.model_path)]) == 0
    [(a, k)] = calls
    binary, combo_id, model, kvs, ctxs, out = a
    assert combo_id == combo and len(kvs) == n_kvs and tuple(ctxs) == MEMORY_CURVE_CTXS
    if n_kvs == 2:
        assert [kv.label for kv in kvs] == ["f16-f16", "q4_0-q4_0"]
    assert out == Path("results") / "run1" / "memory" / f"{combo}.jsonl"
    assert k["used_mib"]() == 0
    assert k["gpus"] == (0,)                    # --gpu defaults to 0
    assert set(k["long_prompts"]) == set(MEMORY_CURVE_CTXS)
    meta = json.loads((tmp_path / "results" / "run1" / "memory" / f"job_meta_{combo}.json").read_text())
    assert {"repo", "llama_server_version", "build_options", "model", "tasks", "created"} <= set(meta)


def _memory_curve_env(monkeypatch, tmp_path, procs_seq, tasks: bool = True):
    """memory-curve of C2 with nvidia-smi present; other_gpu_processes returns procs_seq in
    turn. With `tasks`, the C2 task files memory-curve reads are written."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    _gpus_visible(monkeypatch, 1)
    monkeypatch.setattr(cli, "probe_features", lambda b: NO_FEATS)
    monkeypatch.setattr(cli, "_port_free", lambda port: True)
    found = iter(procs_seq)
    monkeypatch.setattr(memory, "other_gpu_processes", lambda own_pids, indices=None: next(found))
    job = _job(tmp_path, [_task(S1, 2048)])
    if tasks:
        _memory_tasks(tmp_path / "tasks", "C2")
    return ["memory-curve", "--combo", "C2", "--binary", str(job.binary),
            "--model-path", str(job.model_path)]


def test_cli_memory_curve_builds_prompts_from_tasks(monkeypatch, tmp_path):
    args = _memory_curve_env(monkeypatch, tmp_path, [[], []])
    # every depth and two reps of S1, and S2 too: only S1 at depth_idx 2, rep 0 is sent
    tasks_dir, model_id = tmp_path / "tasks", COMBOS["C2"].model.id
    _write_task_files(tasks_dir, [_task(sc, n, d, r, model_id=model_id) for sc in (S1, S2)
                                  for n in LENGTHS for d in range(5) for r in range(2)])
    calls = []
    monkeypatch.setattr(cli, "measure_memory_curve", lambda *a, **k: calls.append(k) or [])
    assert main(args) == 0
    [k] = calls
    assert k["long_prompts"] == {ctx: (f"prompt S1 {ctx - 2048} 2 0", ctx - 2048)
                                 for ctx in MEMORY_CURVE_CTXS}
    meta = json.loads((tmp_path / "results" / "run1" / "memory" / "job_meta_C2.json").read_text())
    manifest = json.loads((tasks_dir / model_id / "manifest.json").read_text())
    assert meta["tasks"] == {"model_id": model_id, "files": {"S1.jsonl": manifest["S1.jsonl"]}}


def test_cli_memory_curve_without_tasks_says_gen_tasks(monkeypatch, tmp_path, capsys):
    args = _memory_curve_env(monkeypatch, tmp_path, [[], []], tasks=False)
    monkeypatch.setattr(cli, "measure_memory_curve", lambda *a, **k: pytest.fail("must not start"))
    assert main(args) == 2
    err = capsys.readouterr().err
    assert "run `python -m memcliff gen-tasks --model-id llama31-8b-q8 ...` first" in err
    assert not (tmp_path / "results").exists()
    # task files built with fewer lengths (a home check): the first missing one is named
    _memory_tasks(tmp_path / "tasks", "C2", lengths=(2048, 8192))
    assert main(args) == 2
    err = capsys.readouterr().err
    assert "S1 length 4096 depth_idx 2 rep 0" in err and "gen-tasks" in err
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize("long_status, code", [("ok", 0), ("oom", 0), ("error", 1),
                                               ("kv_mismatch", 1)])
def test_memory_curve_exit_code_counts_the_long_request(monkeypatch, tmp_path, capsys,
                                                        long_status, code):
    # a long request out of memory is a result; one that failed otherwise is not
    args = _memory_curve_env(monkeypatch, tmp_path, [[], []])
    point = memory.MemPoint("C2", "f16-f16", 4096, 500, 6000, 512.0, 300.0, "ok", 0.0, False,
                            peak_mib=7300, long_status=long_status, long_tokens=2049,
                            long_seconds=1.5)
    monkeypatch.setattr(cli, "measure_memory_curve", lambda *a, **k: [point])
    assert main(args) == code
    out = capsys.readouterr().out
    assert "peak MiB" in out and "7300" in out and long_status in out


def test_memory_curve_allow_shared_leaves_a_trace(monkeypatch, tmp_path, capsys):
    args = _memory_curve_env(monkeypatch, tmp_path,
                             [[(5, "jupyter", 2000)], [], [(5, "jupyter", 2100)], []])
    seen = []

    def fake_curve(*a, gpu_procs=None, **k):
        seen.append([gpu_procs(), gpu_procs()])   # the per-point checks (two points)
        return []

    monkeypatch.setattr(cli, "measure_memory_curve", fake_curve)
    assert main(args + ["--allow-shared"]) == 0
    assert seen == [[[], [(5, "jupyter", 2100)]]]
    meta = json.loads((tmp_path / "results" / "run1" / "memory" / "job_meta_C2.json").read_text())
    assert meta["allow_shared"] is True
    assert meta["gpu_processes_before"] == [{"pid": 5, "name": "jupyter", "used_mib": 2000}]
    assert meta["gpu_processes_after"] == []
    assert "jupyter" in capsys.readouterr().err


def test_memory_curve_records_processes_after_an_interrupted_curve(monkeypatch, tmp_path):
    args = _memory_curve_env(monkeypatch, tmp_path, [[], [(9, "python", 100)]])

    def interrupted(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "measure_memory_curve", interrupted)
    assert main(args) == 130
    meta = json.loads((tmp_path / "results" / "run1" / "memory" / "job_meta_C2.json").read_text())
    assert (meta["allow_shared"], meta["gpu_processes_before"]) == (False, [])
    assert meta["gpu_processes_after"] == [{"pid": 9, "name": "python", "used_mib": 100}]


def test_memory_curve_resumes_in_the_same_run(monkeypatch, tmp_path, capsys):
    # an interrupted curve (or one with error points) is measured further by the same command:
    # job_meta keeps the first start and records the resume; a changed build is refused
    args = _memory_curve_env(monkeypatch, tmp_path, [[]] * 8)
    calls = []
    monkeypatch.setattr(cli, "measure_memory_curve", lambda *a, **k: calls.append((a, k)) or [])
    assert main(args) == 0
    mem = tmp_path / "results" / "run1" / "memory"
    point = memory.MemPoint("C2", "f16-f16", 4096, 500, 6000, 512.0, 300.0, "ok", 0.0, False)
    (mem / "C2.jsonl").write_text(json.dumps(asdict(point)) + "\n")
    first = json.loads((mem / "job_meta_C2.json").read_text())
    assert main(args) == 0                                  # resumed, not refused
    assert len(calls) == 2 and calls[1][0][5] == Path("results") / "run1" / "memory" / "C2.jsonl"
    assert calls[1][1]["on_error"] is cli._warn             # a point that fails says so
    meta = json.loads((mem / "job_meta_C2.json").read_text())
    assert {k: meta[k] for k in first} == first             # the first start is kept
    [resume] = meta["resumes"]
    assert resume["points_before"] == 1 and resume["repo"] == first["repo"]
    assert resume["gpu_processes_before"] == [] and resume["gpu_processes_after"] == []
    out, err = capsys.readouterr()
    assert "warning" not in err
    # the message says what memory._settled keeps (kv_mismatch points too; an "ok" point
    # whose long request ended in "error" is measured again)
    assert ('points recorded "ok", "oom" or "kv_mismatch" whose long request did not end in '
            '"error" are kept; the others are measured') in out
    # another commit (git pull): a warning, the curve goes on
    changed = {**meta, "repo": {"commit": "0" * 40, "dirty": False}}
    (mem / "job_meta_C2.json").write_text(json.dumps(changed))
    assert main(args) == 0 and len(calls) == 3
    assert "0000000" in capsys.readouterr().err
    # another llama-server: refused, with the commands that start the curve again
    changed["llama_server_version"] = "version: 1 (0000000)"
    (mem / "job_meta_C2.json").write_text(json.dumps(changed))
    assert main(args) == 2 and len(calls) == 3
    err = capsys.readouterr().err
    assert "llama_server_version" in err and "mkdir -p" in err and "mv" in err
    assert "job_meta_C2.json" in err and "step 10" in err


def test_memory_curve_refuses_shared_gpu(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    _gpus_visible(monkeypatch, 1)
    monkeypatch.setattr(memory, "other_gpu_processes", lambda own_pids, indices=None: [(5, "jupyter", 2000)])
    monkeypatch.setattr(cli, "measure_memory_curve", lambda *a, **k: [])
    assert main(["memory-curve", "--combo", "C2"]) != 0
    assert "jupyter" in capsys.readouterr().err


# ---------------------------------------------------------------- bundle
def test_bundle_has_results_and_manifests_only(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    phase = tmp_path / "results" / "run1" / "phase1"
    phase.mkdir(parents=True)
    (phase / "status.jsonl").write_text("{}\n")
    (tmp_path / "results" / "run1" / "env.json").write_text("{}\n")
    (tmp_path / "results" / "other").mkdir()
    (tmp_path / "results" / "other" / "x.txt").write_text("x")
    model_dir = tmp_path / "tasks" / "llama31-8b-q4km"
    model_dir.mkdir(parents=True)
    (model_dir / "manifest.json").write_text("{}\n")
    (model_dir / "S1.jsonl").write_text("{}\n")
    assert main(["bundle"]) == 0
    with tarfile.open(tmp_path / "memcliff_run1.tar.gz") as tar:
        names = set(tar.getnames())
    assert {"results/run1/env.json", "results/run1/phase1/status.jsonl",
            "tasks/llama31-8b-q4km/manifest.json"} <= names
    assert not any("other" in n or n.endswith("S1.jsonl") for n in names)


def test_bundle_with_tasks(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "results" / "run1").mkdir(parents=True)
    model_dir = tmp_path / "tasks" / "gemma3-12b-q4km"
    model_dir.mkdir(parents=True)
    (model_dir / "manifest.json").write_text("{}\n")
    (model_dir / "S1.jsonl").write_text("{}\n")
    assert main(["bundle", "--with-tasks", "--out", "out"]) == 0
    with tarfile.open(tmp_path / "out" / "memcliff_run1.tar.gz") as tar:
        names = set(tar.getnames())
    assert {"tasks/gemma3-12b-q4km/manifest.json", "tasks/gemma3-12b-q4km/S1.jsonl"} <= names


def test_bundle_missing_run_dir(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert main(["bundle", "--run-id", "nope"]) != 0


# ---------------------------------------------------------------- signals, errors
@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP], ids=["TERM", "HUP"])
def test_sigterm_and_sighup_stop_like_ctrl_c(monkeypatch, capsys, sig):
    before = signal.getsignal(sig)
    during = []

    def fake_command(args):
        during.append(signal.getsignal(sig))
        os.kill(os.getpid(), sig)
        time.sleep(5)                     # interrupted long before this ends
        return 0

    monkeypatch.setattr(cli, "cmd_bundle", fake_command)
    t0 = time.monotonic()
    assert main(["bundle"]) == 130
    assert time.monotonic() - t0 < 4
    assert during == [cli._raise_interrupt]
    assert "interrupted" in capsys.readouterr().err
    assert signal.getsignal(sig) is before            # restored when main returns


def test_ignored_sighup_stays_ignored(monkeypatch):
    # nohup starts the command with SIGHUP ignored: a closed terminal must not stop it
    old = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        during = []
        monkeypatch.setattr(cli, "cmd_bundle",
                            lambda args: during.append(signal.getsignal(signal.SIGHUP)) or 0)
        assert main(["bundle"]) == 0
        assert during == [signal.SIG_IGN]
    finally:
        signal.signal(signal.SIGHUP, old)


def test_sigterm_during_a_condition_stops_server_and_sampler(world, tmp_path, monkeypatch):
    w = world()
    monkeypatch.setattr(memory, "nvidia_smi_available", lambda: True)
    monkeypatch.setattr(memory, "other_gpu_processes", lambda own_pids, indices=None: [])
    samplers = []

    class Sampler(_FakeSampler):
        stopped = False

        def __init__(self, out_csv, interval_ms=1000, gpus=()):
            super().__init__(out_csv, interval_ms, gpus)
            samplers.append(self)

        def stop(self):
            self.stopped = True

    def killed(*a, **k):
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(5)

    monkeypatch.setattr(cli, "GpuSampler", Sampler)
    monkeypatch.setattr(cli, "run_condition", killed)
    job = _job(tmp_path, [_task(S1, 2048)])
    previous = cli._install_signal_handlers()
    try:
        with pytest.raises(KeyboardInterrupt):
            cli._run_one_condition(C1, F16, job)
    finally:
        cli._restore_signal_handlers(previous)
    assert w.servers and all(s.stopped for s in w.servers) and samplers[0].stopped


@pytest.mark.parametrize("exc, needle", [
    (ValueError("prompt for llama31-8b-q4km|S6|2048|0|0 has 2080 tokens, outside 2048±16"),
     "outside 2048±16"),
    (json.JSONDecodeError("Expecting value", "{", 1), "JSON"),
    (FileNotFoundError(2, "No such file or directory", "results/run1/phase1/x.jsonl"),
     "results/run1/phase1/x.jsonl"),
], ids=["value", "json", "oserror"])
def test_unexpected_errors_are_one_friendly_paragraph(monkeypatch, capsys, exc, needle):
    def boom(args):
        raise exc

    monkeypatch.setattr(cli, "cmd_gen_tasks", boom)
    assert main(["gen-tasks", "--model-id", "llama31-8b-q4km"]) == 2
    err = capsys.readouterr().err
    assert needle in err and "gen-tasks stopped" in err and "Traceback" not in err
    assert err.count("\n") == 1 and "run the same command again" in err


def test_broken_job_meta_names_the_file(tmp_path):
    path = tmp_path / "phase1" / "job_meta.json"
    path.parent.mkdir()
    path.write_text('{"repo": ')
    with pytest.raises(cli.SetupError, match="job_meta.json") as e:
        cli._ensure_job_meta(path, {"repo": {}})
    assert "aside" in str(e.value)
    path.write_text("[1, 2]")
    with pytest.raises(cli.SetupError, match="job_meta.json"):
        cli._ensure_job_meta(path, {"repo": {}})


def test_broken_manifest_through_main_is_a_message(monkeypatch, tmp_path, capsys):
    model_dir = tmp_path / "tasks" / C1.model.id
    model_dir.mkdir(parents=True)
    (model_dir / "manifest.json").write_text("{cut off")
    job = _job(tmp_path, [_task(S1, 2048)])
    monkeypatch.setattr(cli, "_port_free", lambda port: True)
    assert main(["copy-check", "--tasks-dir", str(tmp_path / "tasks"), "--results-dir",
                 str(tmp_path / "results"), "--binary", str(job.binary),
                 "--model-path", str(job.model_path)]) == 2
    err = capsys.readouterr().err
    assert str(model_dir / "manifest.json") in err and "gen-tasks" in err and "Traceback" not in err


def test_unreadable_status_file_names_the_file(tmp_path):
    path = tmp_path / "status.jsonl"
    path.write_bytes(b'{"kv": "\xff\xfe"}\n')
    with pytest.raises(cli.SetupError, match="status.jsonl"):
        cli._read_jsonl(path)


# ---------------------------------------------------------------- check / env.json
@pytest.fixture
def lab(tmp_path):
    """A fake llama.cpp build dir, models dir and essays dir."""
    build = tmp_path / "llama.cpp" / "build"
    (build / "bin").mkdir(parents=True)
    binary = build / "bin" / "llama-server"
    binary.write_text("#!/bin/sh\n"
                      'if [ "$1" = "--version" ]; then echo "version: 9 (abc1234)" >&2; exit 0; fi\n'
                      f'cat "{FIXTURES / "llama_server_help.txt"}"\n')
    binary.chmod(0o755)
    (build / "CMakeCache.txt").write_text(
        "# comment\nCMAKE_BUILD_TYPE:STRING=Release\nGGML_CUDA:BOOL=OFF\n"
        "GGML_CUDA_FA:BOOL=ON\nGGML_CUDA_FA_ALL_QUANTS:BOOL=OFF\n"
        "GGML_CUDA_FA_QUANTS:STRING=q4_0-q4_0;q8_0-q8_0;f16-f16\n")
    models = tmp_path / "models"
    models.mkdir()
    for combo in COMBOS.values():
        (models / combo.model.gguf_file).write_bytes(combo.id.encode())
    essays = tmp_path / "essays"
    essays.mkdir()
    (essays / "a.txt").write_text("An essay.")
    return {"binary": binary, "models": models, "essays": essays, "results": tmp_path / "results"}


def _check_args(lab, *extra):
    return ["check", "--binary", str(lab["binary"]), "--models", str(lab["models"]),
            "--essays", str(lab["essays"]), "--results-dir", str(lab["results"]), *extra]


def test_check_writes_env_json_without_gpu(monkeypatch, lab):
    monkeypatch.setattr(memory, "nvidia_smi_available", lambda: False)
    monkeypatch.setenv("LLAMA_ARG_CTX_SIZE", "512")
    monkeypatch.setenv("GGML_CUDA_FORCE_MMQ", "1")
    assert main(_check_args(lab)) == 0
    env = json.loads((lab["results"] / "run1" / "env.json").read_text())
    assert {"gpu", "gpu_processes", "shared_gpu", "llama_server_version", "llama_cpp_version",
            "build_options", "server_features", "models", "essays", "python", "packages",
            "repo", "disk_free_gib", "env_vars", "nvidia_smi_available", "problems"} <= set(env)
    assert env["gpu"] is None and env["problems"] == []
    # without nvidia-smi the GPU state is unknown: null, not "alone"
    assert env["shared_gpu"] is None and env["gpu_processes"] is None
    assert env["nvidia_smi_available"] is False
    assert env["gpus"] == [] and env["gpu_names"] == []     # no GPU selected (CPU at home)
    assert {"LLAMA_ARG_CTX_SIZE": "512", "GGML_CUDA_FORCE_MMQ": "1"}.items() <= env["env_vars"].items()
    assert "PATH" not in env["env_vars"]
    assert "version: 9" in env["llama_server_version"]
    assert env["llama_cpp_version"] == (Path(cli.__file__).parent / "LLAMA_CPP_VERSION").read_text().strip()
    assert env["build_options"]["GGML_CUDA_FA_QUANTS"] == "q4_0-q4_0;q8_0-q8_0;f16-f16"
    assert env["build_options"]["GGML_CUDA"] == "OFF"
    assert env["build_options"]["CMAKE_BUILD_TYPE"] == "Release"
    assert (env["build_options"]["GGML_CUDA_FA"], env["build_options"]["GGML_CUDA_FA_ALL_QUANTS"]) == (
        "ON", "OFF")
    for combo in COMBOS.values():
        m = env["models"][combo.model.gguf_file]
        assert m["sha256"] == hashlib.sha256(combo.id.encode()).hexdigest()
    assert env["essays"]["files"] == 1
    assert "requests" in env["packages"]
    assert len(env["repo"]["commit"]) == 40 and isinstance(env["repo"]["dirty"], bool)


def test_check_keeps_every_env_file(monkeypatch, lab):
    monkeypatch.setattr(memory, "nvidia_smi_available", lambda: False)
    stamps = iter(["20261113T010000Z", "20261113T020000Z", "20261113T020000Z"])
    monkeypatch.setattr(cli, "_utc_stamp", lambda: next(stamps))
    for _ in range(3):
        assert main(_check_args(lab)) == 0
    run_dir = lab["results"] / "run1"
    names = sorted(p.name for p in run_dir.glob("env-*.json"))
    assert names == ["env-20261113T010000Z.json", "env-20261113T020000Z.1.json",
                     "env-20261113T020000Z.json"]
    latest = run_dir / "env-20261113T020000Z.1.json"
    assert (run_dir / "env.json").read_text() == latest.read_text()


def test_check_fails_on_missing_inputs(monkeypatch, lab, capsys):
    monkeypatch.setattr(memory, "nvidia_smi_available", lambda: False)
    (lab["models"] / COMBOS["C3"].model.gguf_file).unlink()
    assert main(_check_args(lab)) != 0
    assert COMBOS["C3"].model.gguf_file in capsys.readouterr().err


def test_check_without_git_names_conda_activate(monkeypatch, lab, capsys):
    # a server shell without the conda env: git (only in the env there) is missing, and the
    # preregistration and repository records need it
    monkeypatch.setattr(memory, "nvidia_smi_available", lambda: False)
    which = shutil.which
    monkeypatch.setattr(cli.shutil, "which",
                        lambda name, *a, **k: None if name == "git" else which(name, *a, **k))
    assert main(_check_args(lab)) == 1
    err = capsys.readouterr().err
    assert ('error: git is not on PATH: activate the conda env first '
            '(conda activate "$PWD/.venv")') in err
    assert "check FAILED" in err
    env = json.loads((lab["results"] / "run1" / "env.json").read_text())
    assert any("conda activate" in p for p in env["problems"])


def test_check_model_path_override(monkeypatch, lab, tmp_path):
    monkeypatch.setattr(memory, "nvidia_smi_available", lambda: False)
    tiny = tmp_path / "tiny.gguf"
    tiny.write_bytes(b"tiny")
    assert main(_check_args(lab, "--models", str(tmp_path / "nowhere"), "--model-path", str(tiny))) == 0
    env = json.loads((lab["results"] / "run1" / "env.json").read_text())
    assert set(env["models"]) == {"tiny.gguf"}


def test_check_allow_shared(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_missing_inputs", lambda args: [])
    monkeypatch.setattr(cli, "_collect_env", lambda args: {})
    monkeypatch.setattr(cli, "_env_problems", lambda env: [])
    _gpus_visible(monkeypatch, 1)
    monkeypatch.setattr(memory, "other_gpu_processes", lambda own_pids, indices=None: [(42, "python", 3000)])
    assert main(["check", "--allow-shared"]) == 0
    env = json.loads((tmp_path / "results" / "run1" / "env.json").read_text())
    assert env["shared_gpu"] is True and env["gpu_processes"][0]["name"] == "python"


def test_env_problems_cuda_build_without_mixed_fa_quants():
    env = {"llama_server_version": "v", "server_features": {}, "llama_cpp_version": "b1",
           "build_options": {"GGML_CUDA": "ON",
                             "GGML_CUDA_FA_QUANTS": "q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16"}}
    [problem] = cli._env_problems(env)
    assert "q4_0-f16" in problem and "f16-q4_0" in problem and "q8_0-q4_0" in problem
    assert "build_llamacpp.sh" in problem
    env["build_options"]["GGML_CUDA_FA_QUANTS"] = ";".join(cli.REQUIRED_FA_QUANTS)
    assert cli._env_problems(env) == []
    env["build_options"]["GGML_CUDA_FA_QUANTS"] = "all"
    assert cli._env_problems(env) == []


CUDA_OK = {"GGML_CUDA": "ON", "GGML_CUDA_FA": "ON", "GGML_CUDA_FA_ALL_QUANTS": "OFF",
           "GGML_CUDA_FA_QUANTS": "f16-f16;q8_0-q8_0;q4_0-q4_0;q4_0-f16;f16-q4_0;q8_0-q4_0"}


def _env(**kw) -> dict:
    return {"llama_server_version": "v", "server_features": {}, "llama_cpp_version": "b1",
            "build_options": dict(CUDA_OK), "nvidia_smi_available": True, **kw}


def test_env_problems_cuda_build_without_flash_attention():
    assert cli._env_problems(_env()) == []
    env = _env()
    env["build_options"]["GGML_CUDA_FA"] = "OFF"
    [problem] = cli._env_problems(env)
    assert "GGML_CUDA_FA=OFF" in problem and "build_llamacpp.sh" in problem
    env["build_options"]["GGML_CUDA_FA"] = None          # not in CMakeCache.txt: nothing to judge
    assert cli._env_problems(env) == []


def test_env_problems_fa_all_quants_covers_the_combinations():
    env = _env()
    env["build_options"].update(GGML_CUDA_FA_QUANTS="f16-f16", GGML_CUDA_FA_ALL_QUANTS="ON")
    assert cli._env_problems(env) == []


def test_env_problems_cuda_build_without_nvidia_smi():
    [problem] = cli._env_problems(_env(nvidia_smi_available=False))
    assert "nvidia-smi" in problem and "GGML_CUDA=ON" in problem
    cpu = _env(nvidia_smi_available=False)
    cpu["build_options"] = {"GGML_CUDA": "OFF"}
    assert cli._env_problems(cpu) == []                 # CPU build (home check): fine


def test_check_with_two_gpus_needs_the_gpus_option(monkeypatch, lab, capsys):
    _gpus_visible(monkeypatch, 2)
    monkeypatch.setattr(memory, "other_gpu_processes", lambda own_pids, indices=None: [])
    monkeypatch.setattr(cli, "_gpu_info", lambda: [{"index": "0"}, {"index": "1"}])
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert main(_check_args(lab)) == 2
    assert "several GPUs are visible: pass --gpus, e.g. --gpus 0,1" in capsys.readouterr().err
    assert not (lab["results"] / "run1").exists()
    # CUDA_VISIBLE_DEVICES in the shell does not stand in for --gpus (nvidia-smi ignores it)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert main(_check_args(lab)) == 2
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert main(_check_args(lab, "--gpus", "0,1")) == 0
    env = json.loads((lab["results"] / "run1" / "env.json").read_text())
    assert env["shared_gpu"] is False and env["gpu_processes"] == []
    assert env["gpus"] == [0, 1] and env["gpu_names"] == [V100, V100]
    assert len(env["gpu"]) == 2                         # every GPU is still recorded


def test_env_problems_wrong_llama_cpp_tag():
    env = {"llama_server_version": "v", "server_features": {}, "llama_cpp_version": "b12342",
           "build_options": {"GGML_CUDA": "OFF"},
           "llama_cpp_source": {"commit": "x", "describe": "b12000"}}
    [problem] = cli._env_problems(env)
    assert "b12000" in problem and "b12342" in problem


# ---------------------------------------------------------------- GPU selection (design 12-A)
GPUS_COMMANDS = [["check"], ["run", "--phase", "1"], ["dry-run"], ["copy-check"],
                 ["rerun-subset"], ["gen-tasks", "--model-id", "llama31-8b-q4km"]]


def test_multi_gpu_without_gpus_option_refused(monkeypatch, tmp_path, capsys):   # 4 GPUs visible
    monkeypatch.chdir(tmp_path)
    _gpus_visible(monkeypatch, 4)
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    monkeypatch.setattr(cli, "_run_one_condition", lambda *a, **k: pytest.fail("must not run"))
    assert main(["run", "--phase", "1"]) == 2 and "--gpus" in capsys.readouterr().err


@pytest.mark.parametrize("command", GPUS_COMMANDS, ids=lambda c: c[0])
def test_every_gpu_command_refuses_several_gpus_without_option(monkeypatch, tmp_path, capsys,
                                                               command):
    monkeypatch.chdir(tmp_path)
    _gpus_visible(monkeypatch, 4)
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    seen = _capture_conditions(monkeypatch)
    monkeypatch.setattr(cli, "_collect_env", lambda args: pytest.fail("check must not start"))
    monkeypatch.setattr(cli, "LlamaServer", lambda *a, **k: pytest.fail("no server may start"))
    assert main(command) == 2
    err = capsys.readouterr().err
    assert "several GPUs are visible: pass --gpus, e.g. --gpus 0,1" in err
    assert "0, 1, 2, 3" in err                  # what nvidia-smi lists
    assert seen == [] and not (tmp_path / "results").exists() and not (tmp_path / "tasks").exists()


def test_memory_curve_with_several_gpus_needs_the_gpu_option(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    _gpus_visible(monkeypatch, 4)
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    monkeypatch.setattr(cli, "measure_memory_curve", lambda *a, **k: pytest.fail("must not start"))
    assert main(["memory-curve", "--combo", "C1"]) == 2
    assert "several GPUs are visible: pass --gpu, e.g. --gpu 0" in capsys.readouterr().err
    assert not (tmp_path / "results").exists()
    assert main(["memory-curve", "--combo", "C1", "--gpu", "4"]) == 2      # not listed
    assert "no GPU 4" in capsys.readouterr().err


@pytest.mark.parametrize("visible, option, expected", [
    (None, [], ()),                      # no nvidia-smi (CPU at home): nothing selected
    (None, ["--gpus", "0,1"], (0, 1)),   # ... unless asked (cannot be checked)
    (1, [], (0,)),                       # the only GPU
    (1, ["--gpus", "0"], (0,)),
    (4, ["--gpus", "2,3"], (2, 3)),
    (4, ["--gpus", " 1 "], (1,)),
], ids=["no-smi", "no-smi-gpus", "one", "one-gpus", "four-pair", "four-single"])
def test_selected_gpus_reach_the_job(monkeypatch, tmp_path, visible, option, expected):
    monkeypatch.chdir(tmp_path)
    if visible is None:
        monkeypatch.setattr(memory, "nvidia_smi_available", lambda: False)
    else:
        _gpus_visible(monkeypatch, visible)
    seen = _capture_conditions(monkeypatch)
    assert main(["dry-run", "--kvs", "f16-f16", *option]) == 0
    [(_, _, _, job)] = seen
    assert job.gpus == expected


@pytest.mark.parametrize("option", [["--gpus", "0,4"], ["--gpus", "4"]])
def test_gpus_nvidia_smi_does_not_list_are_refused(monkeypatch, tmp_path, capsys, option):
    monkeypatch.chdir(tmp_path)
    _gpus_visible(monkeypatch, 4)
    seen = _capture_conditions(monkeypatch)
    assert main(["dry-run", *option]) == 2
    err = capsys.readouterr().err
    assert "no GPU 4" in err and "0, 1, 2, 3" in err and seen == []


@pytest.mark.parametrize("bad", ["", "0,0", "a", "-1", "0,,1", "1.5"])
def test_bad_gpu_list_rejected(monkeypatch, tmp_path, bad):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(memory, "nvidia_smi_available", lambda: False)
    seen = _capture_conditions(monkeypatch)
    assert main(["dry-run", f"--gpus={bad}"]) == 2 and seen == []


def test_failing_nvidia_smi_stops_before_anything_runs(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(memory, "nvidia_smi_available", lambda: True)

    def broken():
        raise subprocess.CalledProcessError(9, ["nvidia-smi"], stderr="NVIDIA-SMI has failed")

    monkeypatch.setattr(memory, "visible_gpus", broken)
    seen = _capture_conditions(monkeypatch)
    assert main(["dry-run", "--gpus", "0,1"]) == 2
    err = capsys.readouterr().err
    assert "nvidia-smi" in err and "Traceback" not in err and seen == []


def test_condition_runs_the_server_on_the_selected_pair(world, tmp_path, monkeypatch):
    w = world()
    _gpus_visible(monkeypatch, 4)
    asked = []
    monkeypatch.setattr(memory, "other_gpu_processes",
                        lambda own_pids, indices=None: asked.append(indices) or [])
    samplers = []

    def sampler(out_csv, interval_ms=1000, gpus=()):
        samplers.append(gpus)
        return _FakeSampler(out_csv, interval_ms, gpus)

    monkeypatch.setattr(cli, "GpuSampler", sampler)
    job = _job(tmp_path, [_task(S1, 2048)])
    job.gpus = (2, 3)
    assert cli._run_one_condition(C1, F16, job) == "ok"
    [srv] = w.servers
    assert srv.env["CUDA_VISIBLE_DEVICES"] == "2,3" and srv.env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert srv.cmd[srv.cmd.index("-sm") + 1] == "layer" and srv.cmd[srv.cmd.index("-ts") + 1] == "1,1"
    assert srv.cmd[srv.cmd.index("--main-gpu") + 1] == "0"
    assert asked == [(2, 3), (2, 3)]            # before and after the condition, the pair only
    assert samplers == [(2, 3)]
    [rec] = _status_lines(job)
    assert rec["gpus"] == [2, 3] and rec["shared_gpu"] is False
    meta = json.loads((job.out_dir / "job_meta.json").read_text())
    assert meta["gpus"] == [2, 3] and meta["gpu_names"] == [V100, V100]


def test_condition_without_gpus_runs_the_server_unrestricted(world, tmp_path):
    w = world()
    job = _job(tmp_path, [_task(S1, 2048)])
    assert cli._run_one_condition(C1, F16, job) == "ok"
    [srv] = w.servers
    # the shell's environment minus LLAMA_ARG_*, nothing added: as before GPU selection existed
    assert srv.env == {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_ARG_")}
    assert "-sm" not in srv.cmd
    meta = json.loads((job.out_dir / "job_meta.json").read_text())
    assert meta["gpus"] == [] and meta["gpu_names"] == []


def test_other_users_process_on_the_other_pair_does_not_share_ours(world, tmp_path, monkeypatch):
    # review focus 3: the real process filter with nvidia-smi output of a 4-GPU server where
    # another user's process runs on GPU 3
    world()
    monkeypatch.setattr(memory, "nvidia_smi_available", lambda: True)
    outputs = {"--query-gpu=index,uuid": (FIXTURES / "nvidia_smi_gpus_uuid.csv").read_text(),
               "--query-gpu=index,name": "".join(f"{i}, {V100}\n" for i in range(4)),
               memory.APPS_QUERY: (FIXTURES / "nvidia_smi_apps_uuid.csv").read_text()}
    monkeypatch.setattr(memory, "_run_smi", lambda args: outputs[args[0]])
    monkeypatch.setattr(cli, "GpuSampler", _FakeSampler)
    ours = _job(tmp_path, [_task(S1, 2048)], name="phase1", phase=1)
    ours.gpus = (0, 1)
    theirs = _job(tmp_path, [_task(S1, 2048)], name="phase2", phase=2)
    theirs.gpus = (2, 3)
    assert cli._run_one_condition(C1, F16, ours) == "ok"
    assert cli._run_one_condition(C1, F16, theirs) == "ok"
    assert _status_lines(ours)[0]["shared_gpu"] is False
    assert _status_lines(theirs)[0]["shared_gpu"] is True


def test_two_pairs_write_separate_job_folders(world, tmp_path, monkeypatch, capsys):
    # phase 1 on 0,1 and phase 2 on 2,3 in one run-id: each phase folder has its own
    # job_meta.json (gpus recorded) and status.jsonl; env.json untouched by run
    w = world()
    _gpus_visible(monkeypatch, 4)
    monkeypatch.setattr(memory, "other_gpu_processes", lambda own_pids, indices=None: [])
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    monkeypatch.setattr(cli, "probe_features", lambda b: NO_FEATS)
    _small_phases(monkeypatch)                           # a small grid: 1 length, 1 rep
    samplers = []

    class Sampler(_FakeSampler):
        def start(self):                                 # writes its CSV like the real one
            samplers.append(self.gpus)
            self.out_csv.parent.mkdir(parents=True, exist_ok=True)
            self.out_csv.write_text("")

    monkeypatch.setattr(cli, "GpuSampler", Sampler)
    _write_task_files(tmp_path / "tasks", _grid((S1, S2, S3, S3C), (2048,), reps=range(1)))
    files = _job(tmp_path, [_task(S1, 2048)])            # for its binary and model files
    run_dir = tmp_path / "results" / "run1"
    run_dir.mkdir(parents=True)
    (run_dir / "env.json").write_text('{"written by": "check"}\n')
    (run_dir / "env-20261116T000000Z.json").write_text('{"written by": "check"}\n')
    common = ["--binary", str(files.binary), "--model-path", str(files.model_path),
              "--tasks-dir", str(tmp_path / "tasks"), "--results-dir", str(tmp_path / "results")]

    def snapshot() -> dict:
        return {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in run_dir.rglob("*") if p.is_file()}

    def written(old: dict, new: dict) -> set:
        assert set(old) <= set(new)                      # nothing removed
        return {p for p in new if old.get(p) != new[p]}

    before = snapshot()
    assert main(["run", "--phase", "1", "--gpus", "0,1", *common]) == 0
    after_a = snapshot()
    assert main(["run", "--phase", "2", "--gpus", "2,3", "--port", "8091", *common]) == 0
    after_b = snapshot()
    by_a, by_b = written(before, after_a), written(after_a, after_b)
    assert by_a and all(run_dir / "phase1" in p.parents for p in by_a)
    assert by_b and all(run_dir / "phase2" in p.parents for p in by_b)
    assert (run_dir / "env.json").read_text() == '{"written by": "check"}\n'
    assert sorted(p.name for p in run_dir.iterdir()) == [
        "env-20261116T000000Z.json", "env.json", "phase1", "phase2"]
    for name, gpus, n in (("phase1", [0, 1], 2), ("phase2", [2, 3], 1)):
        meta = json.loads((run_dir / name / "job_meta.json").read_text())
        assert meta["gpus"] == gpus and meta["gpu_names"] == [V100, V100]
        lines = [json.loads(x) for x in (run_dir / name / "status.jsonl").read_text().splitlines()]
        assert len(lines) == n and all(x["gpus"] == gpus and x["status"] == "ok" for x in lines)
    envs: dict = {}
    for s in w.servers:
        envs.setdefault(s.port, set()).add(s.env["CUDA_VISIBLE_DEVICES"])
        assert s.cmd[s.cmd.index("-ts") + 1] == "1,1"
    assert envs == {8090: {f"{_uuid(0)},{_uuid(1)}"}, 8091: {f"{_uuid(2)},{_uuid(3)}"}}
    assert samplers == [(0, 1)] * 2 + [(2, 3)] * 1
    # phase 1 resumed on the other pair (same GPU model): allowed, nothing left to run
    n_servers = len(w.servers)
    assert main(["run", "--phase", "1", "--gpus", "2,3", "--port", "8091", *common]) == 0
    assert len(w.servers) == n_servers
    # ... but not on one GPU
    capsys.readouterr()
    assert main(["run", "--phase", "1", "--gpus", "0", *common]) == 2
    assert "gpus: [0, 1] -> [0]" in capsys.readouterr().err


def test_resume_on_other_pair_allowed_same_model(world, tmp_path, monkeypatch):
    # start phase on (0,1), resume on (2,3), same gpu_names -> ok
    w = world()
    monkeypatch.setattr(memory, "gpu_names", lambda indices: [V100] * len(indices))
    job = _job(tmp_path, [_task(S1, 2048), _task(S1, 8192)])
    job.gpus = (0, 1)
    assert cli._run_one_condition(C1, F16, job) == "ok"
    other = _fresh_job(job)
    other.gpus = (2, 3)
    assert cli._run_one_condition(C1, KVSpec("q8_0", "q8_0"), other) == "ok"
    assert [x["gpus"] for x in _status_lines(job)] == [[0, 1], [2, 3]]
    assert w.servers[-1].env["CUDA_VISIBLE_DEVICES"] == "2,3"
    # job_meta keeps what the folder was started with
    assert json.loads((job.out_dir / "job_meta.json").read_text())["gpus"] == [0, 1]


def test_resume_with_different_gpu_count_refused(world, tmp_path, monkeypatch):
    # start on (0,1), resume on (0,) -> SetupError naming gpus
    world()
    monkeypatch.setattr(memory, "gpu_names", lambda indices: [V100] * len(indices))
    job = _job(tmp_path, [_task(S1, 2048)])
    job.gpus = (0, 1)
    cli._run_one_condition(C1, F16, job)
    single = _fresh_job(job)
    single.gpus = (0,)
    with pytest.raises(cli.SetupError, match="gpus") as e:
        cli._run_one_condition(C1, KVSpec("q8_0", "q8_0"), single)
    assert "[0, 1] -> [0]" in str(e.value) and "--run-id" in str(e.value)


def test_resume_on_another_gpu_model_refused(world, tmp_path, monkeypatch):
    world()
    model = {"name": V100}
    monkeypatch.setattr(memory, "gpu_names", lambda indices: [model["name"]] * len(indices))
    job = _job(tmp_path, [_task(S1, 2048)])
    job.gpus = (0, 1)
    cli._run_one_condition(C1, F16, job)
    model["name"] = "Tesla P100-PCIE-16GB"
    other = _fresh_job(job)
    other.gpus = (2, 3)
    with pytest.raises(cli.SetupError, match="gpu_names") as e:
        cli._run_one_condition(C1, KVSpec("q8_0", "q8_0"), other)
    assert "P100" in str(e.value)


def test_job_meta_compares_gpus_by_count_only():
    meta = {"repo": {"commit": "c"}, "gpus": [0, 1], "gpu_names": [V100, V100]}
    assert cli._job_meta_changes(meta, {**meta, "gpus": [2, 3]}) == []
    assert cli._job_meta_changes(meta, {**meta, "gpus": [0]}) == ["gpus"]
    assert cli._job_meta_changes(meta, {**meta, "gpu_names": [V100, "Tesla P100"]}) == ["gpu_names"]
    assert cli._job_meta_changes(meta, {**meta, "repo": {"commit": "d"}}) == []   # warned only
    # a folder started before GPU selection existed has no gpus entry: not the same
    old = {"repo": {"commit": "c"}}
    assert cli._job_meta_changes(old, meta) == ["gpus", "gpu_names"]


class _OkResponse:
    def raise_for_status(self):
        pass


class _JsonResponse(_OkResponse):
    def __init__(self, body):
        self.body = body

    def json(self):
        return self.body


def test_memory_curve_uses_one_gpu(monkeypatch, tmp_path):
    # --gpu 1 -> server env CUDA_VISIBLE_DEVICES == "1", _used_mib called with (1,)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    _gpus_visible(monkeypatch, 4)
    monkeypatch.setattr(cli, "probe_features", lambda b: NO_FEATS)
    monkeypatch.setattr(cli, "_port_free", lambda port: True)
    asked = []
    monkeypatch.setattr(memory, "other_gpu_processes",
                        lambda own_pids, indices=None: asked.append(indices) or [])
    w = World()
    monkeypatch.setattr(memory, "LlamaServer", w.server_cls)
    reads = []
    monkeypatch.setattr(memory, "_used_mib",
                        lambda indices=(0,): reads.append(tuple(indices)) or 5000)
    samplers = []
    monkeypatch.setattr(memory, "GpuSampler", lambda out_csv, interval_ms=1000, gpus=(): (
        samplers.append((tuple(gpus), interval_ms)) or contextlib.nullcontext()))
    tokens = {t.prompt: t.prompt_tokens for t in _memory_tasks(tmp_path / "tasks", "C2")}

    def post(url, json, timeout):       # the warm-up and the long request of each point
        return _JsonResponse({"truncated": False, "tokens_evaluated": tokens.get(json["prompt"])})

    real = memory.measure_memory_curve
    monkeypatch.setattr(cli, "measure_memory_curve", lambda *a, **k: real(
        *a, post=post, sleep=lambda s: None, **k))
    job = _job(tmp_path, [_task(S1, 2048)])
    assert main(["memory-curve", "--combo", "C2", "--gpu", "1", "--binary", str(job.binary),
                 "--model-path", str(job.model_path)]) == 0
    assert len(w.servers) == 2 * len(MEMORY_CURVE_CTXS)        # C2: f16-f16, q4_0-q4_0
    assert {s.env["CUDA_VISIBLE_DEVICES"] for s in w.servers} == {_uuid(1)}    # by uuid (12-B)
    assert all("-sm" not in s.cmd and "-ts" not in s.cmd for s in w.servers)
    assert set(reads) == {(1,)}
    assert set(asked) == {(1,)}                 # before, every point, after: GPU 1 only
    assert samplers == [((1,), 200)] * len(w.servers)     # the long request of every point
    points = [json.loads(line) for line in
              (tmp_path / "results" / "run1" / "memory" / "C2.jsonl").read_text().splitlines()]
    assert {(p["long_status"], p["peak_mib"]) for p in points} == {("ok", 5000)}
    meta = json.loads((tmp_path / "results" / "run1" / "memory" / "job_meta_C2.json").read_text())
    assert meta["gpus"] == [1] and meta["gpu_names"] == [V100] and meta["gpu_uuids"] == [_uuid(1)]


def test_check_with_gpus_looks_only_at_the_selected_gpus(monkeypatch, lab, capsys):
    _gpus_visible(monkeypatch, 4)
    monkeypatch.setattr(cli, "_gpu_info", lambda: [{"index": str(i)} for i in range(4)])

    def procs(own_pids, indices=None):          # another user's job on GPU 3
        return [(8811, "python", 9000)] if indices is None or 3 in indices else []

    monkeypatch.setattr(memory, "other_gpu_processes", procs)
    assert main(_check_args(lab, "--gpus", "0,1")) == 0
    env = json.loads((lab["results"] / "run1" / "env.json").read_text())
    assert env["gpus"] == [0, 1] and env["shared_gpu"] is False and env["problems"] == []
    assert main(_check_args(lab, "--gpus", "2,3")) == 1
    assert "python" in capsys.readouterr().err
    env = json.loads((lab["results"] / "run1" / "env.json").read_text())
    assert env["gpus"] == [2, 3] and env["shared_gpu"] is True


def test_gen_tasks_runs_its_server_on_the_selected_gpus(gen_env, monkeypatch):
    w, args, _ = gen_env
    monkeypatch.setattr(memory, "nvidia_smi_available", lambda: False)
    assert main(args + ["--lengths", "2048", "--reps", "1", "--scenarios", "S1",
                        "--gpus", "0,1"]) == 0
    [srv] = w.servers
    assert srv.env["CUDA_VISIBLE_DEVICES"] == "0,1" and srv.cmd[srv.cmd.index("-ts") + 1] == "1,1"


# ---------------------------------------------------------------- GPU uuids (design 12-B)
def _small_phases(monkeypatch) -> None:
    """Every phase on a grid of one length (Phase.lengths) and one rep."""
    monkeypatch.setattr(cli, "PHASES", tuple(replace(p, lengths=(2048,)) for p in cli.PHASES))
    monkeypatch.setattr(cli, "REPS", 1)


def _small_phase_setup(monkeypatch, tmp_path) -> list[str]:
    """`run --phase N` through main on a grid of one length and one rep (phases 1 and 2 of
    C1); returns the options that point it at this test's files."""
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    monkeypatch.setattr(cli, "probe_features", lambda b: NO_FEATS)
    _small_phases(monkeypatch)
    monkeypatch.setattr(cli, "GpuSampler", _FakeSampler)
    _write_task_files(tmp_path / "tasks", _grid((S1, S2, S3, S3C), (2048,), reps=range(1)))
    files = _job(tmp_path, [_task(S1, 2048)])            # for its binary and model files
    return ["--binary", str(files.binary), "--model-path", str(files.model_path),
            "--tasks-dir", str(tmp_path / "tasks"), "--results-dir", str(tmp_path / "results")]


def test_run_passes_uuids_and_records_them(world, tmp_path, monkeypatch):
    # llama-server gets the selected GPUs by uuid, read from nvidia-smi; job_meta records the
    # uuids, and a phase still resumes on the other pair (uuids are not compared on resume)
    w = world()
    _smi_four_v100(monkeypatch)
    common = _small_phase_setup(monkeypatch, tmp_path)
    assert main(["run", "--phase", "1", "--gpus", "0,1", *common]) == 0
    assert len(w.servers) == 2
    assert {s.env["CUDA_VISIBLE_DEVICES"] for s in w.servers} == {f"{_uuid(0)},{_uuid(1)}"}
    assert {s.env["CUDA_DEVICE_ORDER"] for s in w.servers} == {"PCI_BUS_ID"}
    phase1 = tmp_path / "results" / "run1" / "phase1"
    meta = json.loads((phase1 / "job_meta.json").read_text())
    assert meta["gpus"] == [0, 1] and meta["gpu_uuids"] == [_uuid(0), _uuid(1)]
    # resume on (2, 3): allowed; the condition left to run gets the other pair's uuids
    (phase1 / "answers_C1_q4_0-q4_0.jsonl").unlink()
    assert main(["run", "--phase", "1", "--gpus", "2,3", "--port", "8091", *common]) == 0
    assert [s.env["CUDA_VISIBLE_DEVICES"] for s in w.servers[2:]] == [f"{_uuid(2)},{_uuid(3)}"]
    assert json.loads((phase1 / "job_meta.json").read_text())["gpu_uuids"] == [_uuid(0), _uuid(1)]


def test_gen_tasks_server_gets_the_gpu_uuids(gen_env, monkeypatch):
    w, args, _ = gen_env
    _gpus_visible(monkeypatch, 4)
    assert main(args + ["--lengths", "2048", "--reps", "1", "--scenarios", "S1",
                        "--gpus", "2,3"]) == 0
    [srv] = w.servers
    assert srv.env["CUDA_VISIBLE_DEVICES"] == f"{_uuid(2)},{_uuid(3)}"


# ---------------------------------------------------------------- placement-check (design 12-B)
def _placement_job(tmp_path, gpus=(0, 1), length=2048) -> cli.Job:
    tasks = [_task(sc, length, d=2, answer=CC_ANSWERS[sc]) for sc in (S1, S2, S3)]
    job = _job(tmp_path, tasks, name=f"placement_C1_gpus{'-'.join(map(str, gpus))}",
               phase="placement")
    job.gpus, job.gpu_uuids = tuple(gpus), tuple(_uuid(g) for g in gpus)
    job.ensure_meta()                     # as _run_one_condition does before any trial
    return job


def _write_gpu_csv(path: Path, used: dict[int, list[int]], total: int = 16384,
                   tail: str = "") -> None:
    """A GpuSampler file of a pair: one row per GPU per sample, `used` MiB in turn, then
    `tail` (e.g. a row cut off when the sampler was stopped)."""
    rows = [f"2026/11/20 10:00:{step:02d}.000, {gpu}, {values[step]}, {total}, 50"
            for step in range(max(map(len, used.values()), default=0))
            for gpu, values in used.items() if step < len(values)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(row + "\n" for row in rows) + tail)


def _write_placement_answers(job: cli.Job, kv: KVSpec, invalid=()) -> None:
    job.answers_path(kv).parent.mkdir(parents=True, exist_ok=True)
    with open(job.answers_path(kv), "w") as f:
        for t in job.tasks():
            bad = t.scenario in invalid
            f.write(json.dumps({"trial": cli._trial(job.combo, kv, t), "valid": not bad,
                                "failure": "invalid" if bad else None,
                                "error": "truncated response" if bad else None,
                                "output": f"The answer is {t.answer}.",
                                "tokens_evaluated": t.prompt_tokens,
                                "prompt_per_second": 512.0}) + "\n")


def test_placement_report_flags_low_headroom(tmp_path, monkeypatch):
    # review focus 6: -ts 1,1 splits the layers, not the memory: one card nearly full
    _gpus_visible(monkeypatch, 4)
    job = _placement_job(tmp_path)
    _write_placement_answers(job, F16)
    csv = job.out_dir / "gpu" / "C1_f16-f16.csv"
    _write_gpu_csv(csv, {0: [900, 11000, 12000], 1: [800, 14000, 16384 - 500]})
    report = cli.placement_report(job, F16, "ok")
    assert report["ok"] is False
    assert report["gpus"] == [
        {"index": 0, "uuid": _uuid(0), "name": V100, "total_mib": 16384, "first_mib": 900,
         "peak_mib": 12000, "headroom_mib": 4384},
        {"index": 1, "uuid": _uuid(1), "name": V100, "total_mib": 16384, "first_mib": 800,
         "peak_mib": 15884, "headroom_mib": 500}]
    [problem] = report["problems"]
    assert "GPU 1" in problem and "GPU 0" not in problem and "500 MiB" in problem
    assert report["trials"] == [
        {"scenario": sc, "prompt_tokens": 2048, "prompt_per_second": 512.0, "seconds": 4.0,
         "valid": True, "correct": True} for sc in ("S1", "S2", "S3")]
    # exactly PLACEMENT_MIN_HEADROOM_MIB (1024) left on every card is enough
    assert cli.PLACEMENT_MIN_HEADROOM_MIB == 1024
    _write_gpu_csv(csv, {0: [900, 12000], 1: [800, 16384 - 1024]})
    report = cli.placement_report(job, F16, "ok")
    assert report["ok"] is True and report["problems"] == []


def test_placement_report_needs_valid_trials_and_readings(tmp_path, monkeypatch):
    _gpus_visible(monkeypatch, 4)
    job = _placement_job(tmp_path)
    _write_placement_answers(job, F16, invalid=(S2,))
    # a resumed check: the peak over every GPU file of the condition, "first" from the first
    _write_gpu_csv(job.out_dir / "gpu" / "C1_f16-f16.csv", {0: [700, 15500], 1: [600, 9000]})
    _write_gpu_csv(job.out_dir / "gpu" / "C1_f16-f16.1.csv", {0: [800, 9000], 1: [650, 9100]})
    report = cli.placement_report(job, F16, "ok")
    assert [(g["first_mib"], g["peak_mib"]) for g in report["gpus"]] == [(700, 15500), (600, 9100)]
    assert report["ok"] is False
    assert [t["valid"] for t in report["trials"]] == [True, False, True]
    assert report["trials"][1]["correct"] is False
    assert any("S2" in p and "truncated" in p for p in report["problems"])
    assert any("GPU 0" in p for p in report["problems"])          # 884 MiB left
    # a GPU without readings is not taken as fine; a condition that did not end "ok" neither
    (job.out_dir / "gpu" / "C1_f16-f16.1.csv").unlink()
    _write_gpu_csv(job.out_dir / "gpu" / "C1_f16-f16.csv", {0: [700, 9000]})
    _write_placement_answers(job, F16)
    report = cli.placement_report(job, F16, "kv_mismatch")
    assert report["gpus"][1]["peak_mib"] is None and report["gpus"][1]["headroom_mib"] is None
    assert report["ok"] is False
    assert any("GPU 1" in p and "no memory reading" in p for p in report["problems"])
    assert any("kv_mismatch" in p for p in report["problems"])


def test_placement_report_gpu_with_only_unreadable_rows(tmp_path, monkeypatch):
    # every row of GPU 1 is cut off or garbage: counted as bad rows; GPU 1 has no reading
    _gpus_visible(monkeypatch, 4)
    job = _placement_job(tmp_path)
    _write_placement_answers(job, F16)
    csv = job.out_dir / "gpu" / "C1_f16-f16.csv"
    _write_gpu_csv(csv, {0: [700, 9000]},
                   tail="2026/11/20 10:00:00.000, 1, 8\n\x00\x00garbage\n2026/11/20 10:00:01.0")
    report = cli.placement_report(job, F16, "ok")
    assert report["bad_rows"] == 3
    assert report["gpu_files"] == [{"file": "C1_f16-f16.csv", "rows": 2, "bad_rows": 3}]
    assert report["gpus"][0]["headroom_mib"] == 16384 - 9000
    assert report["ok"] is False
    [problem] = report["problems"]
    assert "GPU 1" in problem and "no memory reading" in problem


def test_placement_report_takes_gpu_names_and_uuids_from_job_meta(tmp_path, monkeypatch):
    # after the long trials nvidia-smi is not asked again: a failure then cannot lose the report
    _gpus_visible(monkeypatch, 4)
    job = _placement_job(tmp_path)
    _write_placement_answers(job, F16)
    _write_gpu_csv(job.out_dir / "gpu" / "C1_f16-f16.csv", {0: [700, 9000], 1: [600, 9100]})

    def broken(*a, **k):
        raise subprocess.CalledProcessError(9, ["nvidia-smi"], stderr="NVIDIA-SMI has failed")

    for name in ("gpu_names", "gpu_uuids", "visible_gpus", "_run_smi"):
        monkeypatch.setattr(memory, name, broken)
    job.gpu_uuids = ()                    # not from this invocation either: from job_meta
    report = cli.placement_report(job, F16, "ok")
    assert [(g["uuid"], g["name"]) for g in report["gpus"]] == [(_uuid(0), V100), (_uuid(1), V100)]
    assert report["ok"] is True


def _placement_setup(world, monkeypatch, tmp_path, peaks: dict[int, int], tail: str = "",
                     **world_kw):
    """placement-check through main: 4 V100s, C2 task files at 129024 tokens (S1 and S3, as
    gen-tasks builds them for C2, design 12-D), a sampler that writes the idle 500 MiB and then
    `peaks[gpu]` for each selected GPU, then `tail`."""
    w = world(**world_kw)
    _gpus_visible(monkeypatch, 4)
    monkeypatch.setattr(memory, "other_gpu_processes", lambda own_pids, indices=None: [])
    monkeypatch.setattr(cli, "probe_features", lambda b: NO_FEATS)
    model_id = COMBOS["C2"].model.id
    _write_task_files(tmp_path / "tasks", [
        _task(sc, 129024, d=2, answer=CC_ANSWERS[sc], model_id=model_id) for sc in (S1, S3)])
    samplers = []

    class Sampler(_FakeSampler):
        def start(self):
            samplers.append((self.gpus, self.interval_ms))
            _write_gpu_csv(self.out_csv, {g: [500, peaks[g]] for g in self.gpus}, tail=tail)

    monkeypatch.setattr(cli, "GpuSampler", Sampler)
    files = _job(tmp_path, [_task(S1, 2048)])
    common = ["--binary", str(files.binary), "--model-path", str(files.model_path),
              "--tasks-dir", str(tmp_path / "tasks"), "--results-dir", str(tmp_path / "results")]
    return w, samplers, common


def test_placement_check_cli_trials_on_pair(world, tmp_path, monkeypatch, capsys):
    peaks = {0: 14000, 1: 13500, 2: 12000, 3: 16384 - 300}
    w, samplers, common = _placement_setup(world, monkeypatch, tmp_path, peaks)
    assert main(["placement-check", "--gpus", "0,1", *common]) == 0
    folder = tmp_path / "results" / "run1" / "placement_C2_gpus0-1"
    report = json.loads((folder / "placement.json").read_text())
    assert (report["combo"], report["kv"], report["length"], report["ok"]) == (
        "C2", "f16-f16", 129024, True)
    assert [(t["scenario"], t["prompt_tokens"], t["valid"], t["correct"], t["seconds"])
            for t in report["trials"]] == [(sc, 129024, True, True, 252.0) for sc in ("S1", "S3")]
    assert [(g["index"], g["uuid"], g["name"], g["peak_mib"], g["headroom_mib"])
            for g in report["gpus"]] == [(0, _uuid(0), V100, 14000, 2384),
                                          (1, _uuid(1), V100, 13500, 2884)]
    assert samplers == [((0, 1), 200)]                  # GPU memory every 200 ms
    [srv] = w.servers                                   # the experiment's server for 129024
    assert srv.ctx == 131072 and srv.cmd[srv.cmd.index("-ctk") + 1] == "f16"
    assert srv.cmd[srv.cmd.index("-ts") + 1] == "1,1"
    assert srv.env["CUDA_VISIBLE_DEVICES"] == f"{_uuid(0)},{_uuid(1)}"
    assert srv.cmd[srv.cmd.index("-m") + 1].endswith("model.gguf")
    assert w.calls == [[129024] * 2]                   # C2: its S1 and S3 tasks (design 12-D)
    [line] = [json.loads(x) for x in (folder / "status.jsonl").read_text().splitlines()]
    assert (line["phase"], line["combo"], line["status"], line["gpus"]) == (
        "placement", "C2", "ok", [0, 1])
    meta = json.loads((folder / "job_meta.json").read_text())
    assert meta["gpus"] == [0, 1] and meta["gpu_uuids"] == [_uuid(0), _uuid(1)]
    assert meta["tasks"]["model_id"] == COMBOS["C2"].model.id
    out = capsys.readouterr().out
    assert "placement.json" in out and "send" in out
    # the other pair, side by side: its own folder; a card left with 300 MiB fails the check
    assert main(["placement-check", "--gpus", "2,3", "--port", "8091", *common]) == 1
    err = capsys.readouterr().err
    assert "GPU 3" in err and "GPU 2" not in err and "send placement.json home" in err
    other = json.loads((tmp_path / "results" / "run1" / "placement_C2_gpus2-3" / "placement.json"
                        ).read_text())
    assert other["ok"] is False and [g["headroom_mib"] for g in other["gpus"]] == [4384, 300]
    assert w.servers[-1].port == 8091


def test_placement_check_survives_a_cut_off_sampler_row(world, tmp_path, monkeypatch, capsys):
    # nvidia-smi stopped mid-write: placement.json is still written; the other rows decide
    peaks = {0: 14000, 1: 13500}
    _, _, common = _placement_setup(world, monkeypatch, tmp_path, peaks,
                                    tail="2026/11/20 10:00:02.000, 0, 91")
    assert main(["placement-check", "--gpus", "0,1", *common]) == 0
    report = json.loads((tmp_path / "results" / "run1" / "placement_C2_gpus0-1" / "placement.json"
                         ).read_text())
    assert report["ok"] is True and report["bad_rows"] == 1
    assert report["gpu_files"] == [{"file": "C2_f16-f16.csv", "rows": 4, "bad_rows": 1}]
    assert [g["peak_mib"] for g in report["gpus"]] == [14000, 13500]
    assert "1 GPU memory row" in capsys.readouterr().err          # a warning, not a failure


def test_placement_check_names_out_of_memory(world, tmp_path, monkeypatch, capsys):
    # llama-server starts at 131072 but runs out of memory on the first 129024-token request
    _, _, common = _placement_setup(world, monkeypatch, tmp_path, {0: 15000, 1: 15000},
                                    crash_at=129024)
    assert main(["placement-check", "--gpus", "0,1", *common]) == 1
    report = json.loads((tmp_path / "results" / "run1" / "placement_C2_gpus0-1" / "placement.json"
                         ).read_text())
    assert report["status"] == "oom" and report["oom_lengths"] == [129024]
    assert report["ok"] is False and not any(t["valid"] for t in report["trials"])
    err = capsys.readouterr().err
    assert "out of memory at 129024 tokens" in err and "not recorded" not in err


def test_reversed_gpus_reach_the_server_in_that_order(world, tmp_path, monkeypatch):
    # --gpus 1,0: CUDA numbers the visible devices in the order given, so GPU 1 is device 0
    w = world()
    _smi_four_v100(monkeypatch)
    common = _small_phase_setup(monkeypatch, tmp_path)
    assert main(["run", "--phase", "1", "--gpus", "1,0", *common]) == 0
    assert {s.env["CUDA_VISIBLE_DEVICES"] for s in w.servers} == {f"{_uuid(1)},{_uuid(0)}"}
    meta = json.loads((tmp_path / "results" / "run1" / "phase1" / "job_meta.json").read_text())
    assert meta["gpus"] == [1, 0] and meta["gpu_uuids"] == [_uuid(1), _uuid(0)]


def test_placement_check_options(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(memory, "nvidia_smi_available", lambda: False)
    seen = _capture_conditions(monkeypatch)
    monkeypatch.setattr(cli, "placement_report",
                        lambda job, kv, status: {"ok": True, "problems": [], "gpus": [], "trials": []})
    assert main(["placement-check"]) == 2                    # --gpus is required
    assert main(["placement-check", "--gpus", "0,1", "--length", "1000"]) == 2   # not a length
    assert seen == []
    assert main(["placement-check", "--combo", "C3", "--kv", "q4_0-q4_0", "--length", "65536",
                 "--gpus", "1"]) == 0
    [(combo, kv, capture, job)] = seen
    assert (combo, kv, capture) == ("C3", "q4_0-q4_0", False)
    assert job.cells == cli._cells((S1, S2, S3), (65536,), (2,), (0,))
    assert job.out_dir == Path("results") / "run1" / "placement_C3_gpus1"
    assert job.sample_ms == 200 and job.phase == "placement"
    # the default, C2 f16-f16 at 129024: the S1 and S3 tasks C2 has (design 12-D)
    seen.clear()
    assert main(["placement-check", "--gpus", "0,1"]) == 0
    [(combo, kv, _, job)] = seen
    assert (combo, kv, job.scenarios) == ("C2", "f16-f16", (S1, S3))
    assert job.cells == cli._cells((S1, S3), (129024,), (2,), (0,))


# ---------------------------------------------------------------- one writer per job folder
SHELL_GPU_COMMANDS = [["check", "--gpus", "0,1"],
                      ["gen-tasks", "--model-id", "llama31-8b-q4km", "--gpus", "0,1"],
                      ["run", "--phase", "1", "--gpus", "0,1"], ["dry-run", "--gpus", "0,1"],
                      ["copy-check", "--gpus", "0,1"], ["rerun-subset", "--gpus", "0,1"],
                      ["placement-check", "--gpus", "0,1"],
                      ["memory-curve", "--combo", "C1", "--gpu", "0"]]


@pytest.mark.parametrize("command", SHELL_GPU_COMMANDS, ids=lambda c: c[0])
def test_shell_cuda_visible_devices_with_gpus_refused(monkeypatch, tmp_path, capsys, command):
    # a shell value would be recorded in job_meta env_vars and block a resume on the other pair
    monkeypatch.chdir(tmp_path)
    _gpus_visible(monkeypatch, 4)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    seen = _capture_conditions(monkeypatch)
    monkeypatch.setattr(cli, "_collect_env", lambda args: pytest.fail("check must not start"))
    monkeypatch.setattr(cli, "measure_memory_curve", lambda *a, **k: pytest.fail("must not start"))
    monkeypatch.setattr(cli, "LlamaServer", lambda *a, **k: pytest.fail("no server may start"))
    assert main(command) == 2
    err = capsys.readouterr().err
    if command[0] == "memory-curve":
        assert "CUDA_VISIBLE_DEVICES is set in this shell; unset it: --gpu selects the GPU" in err
    else:
        assert "CUDA_VISIBLE_DEVICES is set in this shell; unset it: --gpus selects the GPUs" in err
    assert seen == [] and not (tmp_path / "results").exists() and not (tmp_path / "tasks").exists()


def test_shell_cuda_visible_devices_and_a_resolved_selection(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    seen = _capture_conditions(monkeypatch)
    _gpus_visible(monkeypatch, 1)                 # the only GPU is selected without --gpus
    assert main(["dry-run", "--kvs", "f16-f16"]) == 2
    assert "CUDA_VISIBLE_DEVICES is set in this shell" in capsys.readouterr().err and seen == []
    # no nvidia-smi (CPU at home) and no --gpus: no selection, nothing to contradict
    monkeypatch.setattr(memory, "nvidia_smi_available", lambda: False)
    assert main(["dry-run", "--kvs", "f16-f16"]) == 0 and len(seen) == 1


def test_env_problems_leave_gpu_selection_to_the_gpus_option():
    # several visible GPUs are refused by --gpus resolution before check runs; a shell
    # CUDA_VISIBLE_DEVICES is no selection
    two = [{"index": "0", "name": V100}, {"index": "1", "name": V100}]
    assert cli._env_problems(_env(gpu=two, env_vars={})) == []
    assert cli._env_problems(_env(gpu=two, env_vars={"CUDA_VISIBLE_DEVICES": "0"})) == []


def test_second_command_on_same_job_folder_refused(world, tmp_path, monkeypatch, capsys):
    w = world()
    common = _small_phase_setup(monkeypatch, tmp_path)
    phase1 = tmp_path / "results" / "run1" / "phase1"
    phase1.mkdir(parents=True)
    with open(phase1 / ".lock", "w") as held:     # the same phase running on the other pair
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert main(["run", "--phase", "1", "--gpus", "2,3", "--port", "8091", *common]) == 2
        err = capsys.readouterr().err
        assert f"another memcliff command is writing {phase1}" in err
        assert "the same phase on both pairs?" in err
        assert w.servers == [] and [p.name for p in phase1.iterdir()] == [".lock"]
        # another phase is another folder: it runs side by side
        assert main(["run", "--phase", "2", *common]) == 0
    # the command holds the lock while it runs ...
    held_while_running = []
    real = w.run_condition

    def probing(*a, **k):
        with open(phase1 / ".lock") as probe:
            try:
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                held_while_running.append(False)
            except BlockingIOError:
                held_while_running.append(True)
        return real(*a, **k)

    monkeypatch.setattr(cli, "run_condition", probing)
    assert main(["run", "--phase", "1", *common]) == 0
    assert held_while_running == [True, True]

    def lock_is_free() -> bool:
        with open(phase1 / ".lock") as probe:
            try:
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
        return True

    # ... and releases it when it ends, also when it is interrupted
    assert lock_is_free()

    def interrupted(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "run_condition", interrupted)
    (phase1 / "answers_C1_q4_0-q4_0.jsonl").unlink()
    assert main(["run", "--phase", "1", *common]) == 130
    assert lock_is_free()


JOB_COMMANDS = [["run", "--phase", "1"], ["dry-run"], ["copy-check"], ["rerun-subset"],
                ["placement-check", "--gpus", "0,1"]]


@pytest.mark.parametrize("command", JOB_COMMANDS, ids=lambda c: c[0])
def test_port_in_use_refused_at_start(monkeypatch, tmp_path, capsys, command):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(memory, "nvidia_smi_available", lambda: False)
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    seen = _capture_conditions(monkeypatch)
    monkeypatch.setattr(cli, "_port_free", lambda port: port != 8090)
    monkeypatch.setattr(cli, "LlamaServer", lambda *a, **k: pytest.fail("no server may start"))
    assert main(command) == 2
    assert "port 8090 is in use (pair B uses --port 8091)" in capsys.readouterr().err
    assert seen == [] and not (tmp_path / "results").exists()


def test_bundle_while_a_command_holds_a_job_folder(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    phase = tmp_path / "results" / "run1" / "phase2"
    phase.mkdir(parents=True)
    (phase / "status.jsonl").write_text("{}\n")
    with open(phase / ".lock", "w") as held:      # pair B still running phase 2
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert main(["bundle"]) == 0
    with tarfile.open(tmp_path / "memcliff_run1.tar.gz") as tar:
        assert "results/run1/phase2/status.jsonl" in tar.getnames()


# ---------------------------------------------------------------- code review fixes (Task 20)
def test_run_oom_at_full_ctx_records_nothing_and_resume_retries(world, tmp_path, capsys):
    # another user's process holds GPU memory overnight: llama-server does not start at
    # 131072. Nothing is measured at a smaller ctx (such trials pair with nothing: H2/H3); the
    # condition ends "oom", the next one runs, and the same command tries it again
    w = world(max_ctx=100352)
    q4 = KVSpec("q4_0", "q4_0")
    job = _job(tmp_path, [_task(S1, 2048), _task(S1, 129024)])
    assert cli._run_job(job, (F16, q4)) == 1
    assert w.tried == [131072, 131072] and w.calls == []
    assert not job.answers_path(F16).exists() and not job.answers_path(q4).exists()
    lines = _status_lines(job)
    assert [(r["kv"], r["status"], r["ctx_used"], r["oom_lengths"]) for r in lines] == [
        ("f16-f16", "oom", None, [2048, 129024]), ("q4_0-q4_0", "oom", None, [2048, 129024])]
    assert "131072" in lines[0]["detail"] and "--allow-reduced-ctx" in lines[0]["detail"]
    assert "trying the next smaller size" not in capsys.readouterr().out
    # the memory is free again: the same command runs every trial at 131072
    w.max_ctx = 131072
    assert cli._run_job(_fresh_job(job), (F16, q4)) == 0
    assert w.tried[2:] == [131072, 131072] and w.calls == [[2048, 129024]] * 2
    assert [(r["status"], r["ctx_used"], r["oom_lengths"]) for r in _status_lines(job)[2:]] == [
        ("ok", 131072, []), ("ok", 131072, [])]
    # out of memory during the run: the answers before it stay (all at 131072), no smaller
    # server is started, and a resume runs only what is left
    (tmp_path / "b").mkdir()
    w2 = world(crash_at=129024)
    job2 = _job(tmp_path / "b", [_task(S1, 2048), _task(S1, 129024)])
    assert cli._run_one_condition(C1, F16, job2) == "oom"
    [rec] = _status_lines(job2)
    assert (rec["ctx_used"], rec["oom_lengths"]) == (131072, [129024])
    assert "ran out of memory during the run at ctx 131072" in rec["detail"]
    assert w2.tried == [131072] and w2.calls == [[2048, 129024]]
    assert cli._run_one_condition(C1, F16, _fresh_job(job2)) == "ok"
    assert w2.tried == [131072, 131072] and w2.calls[-1] == [129024]
    recs = [json.loads(x) for x in job2.answers_path(F16).read_text().splitlines()]
    assert {r["ctx"] for r in recs} == {131072}


def test_allow_reduced_ctx_keeps_ladder(world, tmp_path, monkeypatch, capsys):
    # the old behaviour stays available, only with --allow-reduced-ctx: start smaller and
    # record the lengths that do not fit (the runbook never uses it)
    w = world(max_ctx=100352)
    job = _job(tmp_path, [_task(S1, 2048), _task(S1, 129024)])
    job.allow_reduced_ctx = True
    assert cli._run_one_condition(C1, F16, job) == "ok"
    assert w.tried == [131072, 100352] and w.calls == [[2048]]
    [rec] = _status_lines(job)
    assert (rec["status"], rec["ctx_used"], rec["oom_lengths"]) == ("ok", 100352, [129024])
    assert "trying the next smaller size" in capsys.readouterr().out
    # the option reaches the job of every condition command; without it, no ladder
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    monkeypatch.setattr(cli, "placement_report",
                        lambda job, kv, status: {"ok": True, "problems": [], "gpus": [], "trials": []})
    seen = _capture_conditions(monkeypatch)
    monkeypatch.setattr(cli, "_copy_check", lambda combo, job: [cli._run_one_condition(
        combo, F16, job), 0][1])                         # its table needs task files
    for command in (["run", "--phase", "1"], ["dry-run"], ["copy-check"], ["rerun-subset"],
                    ["placement-check", "--gpus", "0,1"]):
        for extra, expected in (([], False), (["--allow-reduced-ctx"], True)):
            seen.clear()
            assert main(command + extra) == 0, command + extra
            assert seen and all(job.allow_reduced_ctx is expected for *_, job in seen)
    # --retry-oom (lengths an earlier ladder run left out) goes only with the ladder
    seen.clear()
    assert main(["run", "--phase", "5", "--retry-oom"]) == 2 and seen == []
    assert "--retry-oom goes only with --allow-reduced-ctx" in capsys.readouterr().err


def test_resume_after_code_change_warns_and_continues(world, tmp_path, monkeypatch, capsys):
    # a git pull mid-phase (the only repair path on the server) must not make the phase
    # unresumable: the commit is recorded and warned about, not compared
    w = world()
    states = iter([{"commit": "a" * 40, "dirty": False}, {"commit": "b" * 40, "dirty": True}])
    monkeypatch.setattr(cli, "_repo_state", lambda: next(states))
    job = _job(tmp_path, [_task(S1, 2048)])
    assert cli._run_one_condition(C1, F16, job) == "ok"
    assert "warning" not in capsys.readouterr().err
    assert cli._run_one_condition(C1, KVSpec("q4_0", "q4_0"), _fresh_job(job)) == "ok"
    warnings = [x for x in capsys.readouterr().err.splitlines() if x.startswith("warning:")]
    assert len(warnings) == 1 and "aaaaaaa" in warnings[0] and "bbbbbbb-dirty" in warnings[0]
    assert len(w.servers) == 2
    meta = json.loads((job.out_dir / "job_meta.json").read_text())
    assert meta["repo"] == {"commit": "a" * 40, "dirty": False}       # the folder's first start
    assert [r["repo_commit"] for r in _status_lines(job)] == ["aaaaaaa", "bbbbbbb-dirty"]


def test_trial_records_carry_repo_commit(world, tmp_path, monkeypatch):
    w = world()
    monkeypatch.setattr(cli, "_repo_state",
                        lambda: {"commit": "0123456789abcdef" + "0" * 24, "dirty": False})
    job = _job(tmp_path, [_task(S1, 2048), _task(S1, 8192)])
    assert cli._run_one_condition(C1, F16, job) == "ok"
    assert w.stamps == [{"ctx": 131072, "repo_commit": "0123456"}]
    recs = [json.loads(x) for x in job.answers_path(F16).read_text().splitlines()]
    assert [(r["ctx"], r["repo_commit"]) for r in recs] == [(131072, "0123456")] * 2
    assert _status_lines(job)[0]["repo_commit"] == "0123456"
    # git could not tell: null, never a guess
    assert cli._commit_label({"commit": None, "dirty": None}) is None
    assert cli._commit_label({"commit": "f" * 40, "dirty": None}) == "fffffff"


def test_lock_the_file_system_cannot_take_warns_and_goes_on(world, tmp_path, monkeypatch, capsys):
    # e.g. NFS without lock support (ENOLCK): every command would be blocked; warn and run
    w = world()
    common = _small_phase_setup(monkeypatch, tmp_path)

    def no_locks(fd, operation):
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(cli.fcntl, "flock", no_locks)
    assert main(["run", "--phase", "1", *common]) == 0
    warnings = [x for x in capsys.readouterr().err.splitlines() if x.startswith("warning:")]
    assert len(warnings) == 1 and "No locks available" in warnings[0]
    assert "going on without the lock" in warnings[0]
    assert len(w.servers) == 2


def test_phase_1_runs_the_confirmatory_conditions_first(monkeypatch, tmp_path):
    # phase 1 holds the confirmatory f16-f16 and q4_0-q4_0 (H2, H3), q8_0-q8_0 is phase 2 (the other
    # pair); the other phases keep their order
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    seen = _capture_conditions(monkeypatch)
    order = {}
    for n in REGISTERED_PHASES:
        seen.clear()
        assert main(["run", "--phase", str(n)]) == 0
        order[n] = [kv for _, kv, _, _ in seen]
    assert order[1] == ["f16-f16", "q4_0-q4_0"] and order[2] == ["q8_0-q8_0"]
    assert order[3] == order[8] == ["q4_0-f16", "f16-q4_0"]
    assert order[4] == order[5] == order[6] == order[9] == ["f16-f16", "q4_0-q4_0"]
    assert order[7] == ["q8_0-q4_0"]


def test_request_timeout_reaches_the_runner_and_job_meta(world, tmp_path, monkeypatch, capsys):
    # a 129K trial slower than the default limit on these GPUs: the option raises it
    w = world()
    common = _small_phase_setup(monkeypatch, tmp_path)
    assert main(["run", "--phase", "1", "--request-timeout", "3600", *common]) == 0
    assert w.timeouts == [3600.0] * 2
    phase1 = tmp_path / "results" / "run1" / "phase1"
    assert json.loads((phase1 / "job_meta.json").read_text())["request_timeout_s"] == 3600.0
    # recorded, not compared: the folder resumes with another value (here the default)
    (phase1 / "answers_C1_q4_0-q4_0.jsonl").unlink()
    assert main(["run", "--phase", "1", *common]) == 0
    assert w.timeouts[2:] == [runner.REQUEST_TIMEOUT_S]
    for bad in ("0", "-5", "soon"):
        assert main(["run", "--phase", "1", "--request-timeout", bad, *common]) == 2
        assert "--request-timeout" in capsys.readouterr().err
    parser = cli._parser()
    for command in (["dry-run"], ["copy-check"], ["rerun-subset"],
                    ["placement-check", "--gpus", "0,1"]):
        assert parser.parse_args(command + ["--request-timeout", "900"]).request_timeout == 900.0
        assert parser.parse_args(command).request_timeout == runner.REQUEST_TIMEOUT_S


class _LocalLlama(http.server.BaseHTTPRequestHandler):
    """A stand-in llama-server on 127.0.0.1: /health (503 once, then 200), /tokenize and
    /completion (the prompt's third word is its token count, as in _task prompts; else 1)."""
    health_calls = 0

    def _send(self, body: dict, status: int = 200) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        type(self).health_calls += 1
        self._send({"status": "ok"}, 503 if type(self).health_calls == 1 else 200)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            self._send({"tokens": [1, 2]})
            return
        try:
            n = int(body["prompt"].split()[2])
        except (IndexError, ValueError):
            n = 1
        self._send({"content": "ans", "truncated": False, "tokens_evaluated": n,
                    "timings": {"prompt_per_second": 500.0, "predicted_per_second": 50.0}})

    def log_message(self, *args):
        pass


def test_local_calls_ignore_http_proxy(monkeypatch, tmp_path):
    # an http_proxy in the shell sent the calls to 127.0.0.1 to the proxy, so llama-server
    # never looked ready ("not ready after 600s"). Every local call must go direct
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _LocalLlama)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    with socket.socket() as s:                          # a proxy port nothing listens on
        s.bind(("127.0.0.1", 0))
        proxy = f"http://127.0.0.1:{s.getsockname()[1]}"
    for name in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy",
                 "ALL_PROXY"):
        monkeypatch.setenv(name, proxy)
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    base = f"http://127.0.0.1:{port}"
    try:
        with pytest.raises(requests.exceptions.ProxyError):     # what the environment does
            requests.get(f"{base}/health", timeout=5)
        # the readiness check of llama-server
        fake = tmp_path / "llama-server"
        fake.write_text(f'#!/bin/sh\ncat "{FIXTURES / "server_log_cpu_q4_0_f16.txt"}"\n'
                        "exec sleep 60\n")
        fake.chmod(0o755)
        with LlamaServer([str(fake)], tmp_path / "server.log", port) as srv:
            assert srv.start(timeout_s=10).k_type == "q4_0"
        # the tokenizer (gen-tasks), the trials, the memory curve's requests, the CLI's post
        assert ServerTokenizer(base).tokenize("a b") == [1, 2]
        task = _task(S1, 2048)
        summary = runner.run_condition(base, [task], "C1", F16, tmp_path / "answers.jsonl")
        assert (summary.done, summary.invalid) == (1, 0)
        monkeypatch.setattr(memory, "LlamaServer", World().server_cls)
        [point] = memory.measure_memory_curve(
            tmp_path / "bin", "C1", tmp_path / "m.gguf", (F16,), (4096,), tmp_path / "mem.jsonl",
            feats=NO_FEATS, port=port, log_dir=tmp_path / "logs", used_mib=lambda: 0,
            sleep=lambda s: None, long_prompts={4096: (task.prompt, task.prompt_tokens)})
        assert (point.status, point.long_status) == ("ok", "ok")
        post = cli._progress_post("C1 f16-f16", 1)
        assert post(f"{base}/completion", json={"prompt": "x"}, timeout=5).status_code == 200
    finally:
        httpd.shutdown()
        httpd.server_close()


# ---------------------------------------------------------------- run --phases (design 12-D)
def _fake_phases(monkeypatch, result=lambda phase, kv: "ok"):
    """_run_one_condition replaced: records (phase, kv) and returns result(phase, kv)."""
    seen = []
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    monkeypatch.setattr(cli, "_port_free", lambda port: True)

    def fake(combo, kv, job, capture=False):
        seen.append((job.phase, kv.label))
        return result(job.phase, kv.label)

    monkeypatch.setattr(cli, "_run_one_condition", fake)
    return seen


def _summary(out: str) -> list[str]:
    """The per-phase lines after "summary of run --phases ..."."""
    tail = out.split("summary of run --phases", 1)[1].splitlines()[1:]
    return [line.strip() for line in tail if line.startswith("  phase ")]


def test_run_phases_runs_in_order_and_continues_after_error(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    seen = _fake_phases(monkeypatch, lambda phase, kv: "error" if (phase, kv) == (4, "f16-f16")
                        else "ok")
    assert main(["run", "--phases", "6,4,1"]) == 1          # the order given, not 1, 4, 6
    assert seen == [(6, "f16-f16"), (6, "q4_0-q4_0"), (4, "f16-f16"), (4, "q4_0-q4_0"),
                    (1, "f16-f16"), (1, "q4_0-q4_0")]
    out = capsys.readouterr().out
    assert _summary(out) == ["phase 6: ok", "phase 4: not ok: C3 f16-f16 error", "phase 1: ok"]
    # each phase as `run --phase N`: its own folder and lock
    run_dir = tmp_path / "results" / "run1"
    assert sorted(p.name for p in run_dir.iterdir()) == ["phase1", "phase4", "phase6"]
    assert all((run_dir / f"phase{n}" / ".lock").exists() for n in (1, 4, 6))
    # a phase that cannot start (another command writes its folder) does not stop the list:
    # pair B's core list goes on with phase 3
    seen.clear()
    phase2 = run_dir / "phase2"
    phase2.mkdir()
    with open(phase2 / ".lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert main(["run", "--phases", "2,3", "--port", "8091"]) == 2
    assert seen == [(3, "q4_0-f16"), (3, "f16-q4_0")]
    out, err = capsys.readouterr()
    assert f"another memcliff command is writing {Path('results') / 'run1' / 'phase2'}" in err
    lines = _summary(out)
    assert lines[0].startswith("phase 2: did not run: another memcliff command is writing")
    assert lines[1:] == ["phase 3: ok"]


def test_run_phases_skips_complete_phase(world, tmp_path, monkeypatch, capsys):
    w = world()
    common = _small_phase_setup(monkeypatch, tmp_path)      # C1 tasks, one length, one rep
    run_dir = tmp_path / "results" / "run1"
    assert main(["run", "--phases", "3,2", *common]) == 0
    assert [f"{s.cmd[s.cmd.index('-ctk') + 1]}-{s.cmd[s.cmd.index('-ctv') + 1]}"
            for s in w.servers] == ["q4_0-f16", "f16-q4_0", "q8_0-q8_0"]
    for name, n in (("phase3", 2), ("phase2", 1)):          # its own job_meta and status lines
        meta = json.loads((run_dir / name / "job_meta.json").read_text())
        assert meta["tasks"]["model_id"] == C1.model.id
        assert len((run_dir / name / "status.jsonl").read_text().splitlines()) == n
    assert _summary(capsys.readouterr().out) == ["phase 3: ok", "phase 2: ok"]
    # the same command again: nothing to run, no server, no new status line
    assert main(["run", "--phases", "3,2", *common]) == 0
    assert len(w.servers) == 3
    out = capsys.readouterr().out
    assert _summary(out) == ["phase 3: already complete", "phase 2: already complete"]
    assert "phase 3: already complete (10 trials recorded in" in out
    assert len((run_dir / "phase2" / "status.jsonl").read_text().splitlines()) == 1
    # one trial left (interrupted before its record): phase 2 is not complete and runs it
    answers = run_dir / "phase2" / "answers_C1_q8_0-q8_0.jsonl"
    *kept, cut = answers.read_text().splitlines(keepends=True)
    last = json.loads(cut)
    answers.write_text("".join(kept))
    assert main(["run", "--phases", "3,2", *common]) == 0
    assert len(w.servers) == 4 and w.calls[-1] == [int(last["trial"].split("|")[3])]
    assert _summary(capsys.readouterr().out) == ["phase 3: already complete", "phase 2: ok"]
    # every trial recorded, but a kv_mismatch found at the end of a condition: not "complete";
    # the phase is reported as it is (nothing is run again in that folder)
    with open(run_dir / "phase3" / "status.jsonl", "a") as f:
        f.write(json.dumps({"phase": 3, "combo": "C1", "kv": "q4_0-f16",
                            "status": "kv_mismatch"}) + "\n")
    assert main(["run", "--phases", "3,2", *common]) == 1
    assert len(w.servers) == 4
    out, err = capsys.readouterr()
    assert _summary(out) == ["phase 3: not ok: C1 q4_0-f16 kv_mismatch",
                             "phase 2: already complete"]
    assert "STOP: kv_mismatch in q4_0-f16" in err


def test_run_phases_stopped_mid_phase_is_not_did_not_run(monkeypatch, tmp_path, capsys):
    # a phase that stops after some of its conditions ran is "stopped:", not "did not run:";
    # one that stops before its first condition is "did not run:"; the list goes on
    monkeypatch.chdir(tmp_path)

    def result(phase, kv):
        if (phase, kv) in ((1, "q4_0-q4_0"), (4, "f16-f16")):
            raise ServerStartError("port 8090 is in use")
        return "ok"

    seen = _fake_phases(monkeypatch, result)
    assert main(["run", "--phases", "1,4,6"]) == 2
    assert seen == [(1, "f16-f16"), (1, "q4_0-q4_0"), (4, "f16-f16"),
                    (6, "f16-f16"), (6, "q4_0-q4_0")]
    assert _summary(capsys.readouterr().out) == [
        "phase 1: stopped: port 8090 is in use", "phase 4: did not run: port 8090 is in use",
        "phase 6: ok"]


def test_run_phases_unreadable_completeness_check(monkeypatch, tmp_path, capsys):
    # an OSError while checking whether a phase is complete: that phase is "could not
    # check:" and not run; the next phase runs
    monkeypatch.chdir(tmp_path)
    seen = _fake_phases(monkeypatch)
    real = cli._phase_complete

    def check(job, kvs):
        if job.phase == 4:
            raise PermissionError(13, "Permission denied", str(job.status_path))
        return real(job, kvs)

    monkeypatch.setattr(cli, "_phase_complete", check)
    assert main(["run", "--phases", "4,6"]) == 2
    assert seen == [(6, "f16-f16"), (6, "q4_0-q4_0")]
    out, err = capsys.readouterr()
    lines = _summary(out)
    assert lines[0].startswith("phase 4: could not check: ") and "Permission denied" in lines[0]
    assert lines[1:] == ["phase 6: ok"]
    assert "phase 4: could not check whether it is complete" in err


def test_run_phases_refused_phase_did_not_run(monkeypatch, tmp_path, capsys):
    # a phase refused for the run-id or the rotation variable is "did not run:" and the list
    # goes on, as with any phase that cannot start
    monkeypatch.chdir(tmp_path)
    seen = _fake_phases(monkeypatch)
    monkeypatch.setenv(ROTATION_OFF_VAR, "1")
    assert main(["run", "--phases", "10,13,14", "--run-id", "run_rot"]) == 2
    assert seen == [(13, "q4_0-q4_0"), (14, "q4_0-q4_0")]
    out, err = capsys.readouterr()
    assert _summary(out) == [
        "phase 10: did not run: phase 10 must run with attention rotation on: unset "
        "LLAMA_ATTN_ROT_DISABLE", "phase 13: ok", "phase 14: ok"]
    assert "error: phase 10 must run with attention rotation on" in err
    assert not (tmp_path / "results" / "run_rot" / "phase10").exists()
    monkeypatch.delenv(ROTATION_OFF_VAR)
    seen.clear()
    assert main(["run", "--phases", "12,9"]) == 2
    assert seen == [(9, "f16-f16"), (9, "q4_0-q4_0")]
    assert _summary(capsys.readouterr().out) == [
        "phase 12: did not run: phase 12 is a post-hoc phase (docs/posthoc_plan.md): run it "
        "under its own --run-id, not run1", "phase 9: ok"]


def test_run_phases_interrupt_stops_the_list(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)

    def result(phase, kv):
        if phase == 4:
            raise KeyboardInterrupt        # Ctrl-C, or SIGTERM through the signal handler
        return "ok"

    seen = _fake_phases(monkeypatch, result)
    assert main(["run", "--phases", "1,4,6"]) == 130
    assert seen == [(1, "f16-f16"), (1, "q4_0-q4_0"), (4, "f16-f16")]
    out, err = capsys.readouterr()
    assert _summary(out) == ["phase 1: ok", "phase 4: interrupted", "phase 6: not started"]
    assert "interrupted; run the same command again to resume" in err


def test_run_phase_and_phases_exclusive(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    seen = _fake_phases(monkeypatch)
    assert main(["run", "--phase", "1", "--phases", "2,3"]) == 2
    assert "not allowed with argument" in capsys.readouterr().err
    assert main(["run"]) == 2
    assert "one of the arguments --phase --phases is required" in capsys.readouterr().err
    for bad in ("1,1", "99", "0,2", "2,,3", "two", ""):
        assert main(["run", "--phases", bad]) == 2
        assert "--phases" in capsys.readouterr().err
    assert seen == [] and not (tmp_path / "results").exists()
    assert main(["run", "--phases", "7"]) == 0 and seen == [(7, "q8_0-q4_0")]
    assert cli._parser().parse_args(["run", "--phases", "2, 3,4"]).phases == (2, 3, 4)
