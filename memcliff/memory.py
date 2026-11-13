"""GPU memory recording (nvidia-smi) and the memory curve (design 6-4).

`GpuSampler` logs GPU memory every second while trials run. `measure_memory_curve`
starts llama-server at several max-context sizes per KV condition and records GPU
memory before/after loading plus the KV and compute buffer sizes from the server log
(device compute buffers in `compute_mib`, host ones in `host_compute_mib`).
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import IO, Callable, Iterable, Sequence

import requests

from memcliff.config import KVSpec
from memcliff.server import (
    KVMismatch,
    LlamaServer,
    LogInfo,
    LogParseError,
    ServerFeatures,
    ServerOOM,
    ServerStartError,
    check_kv,
    parse_server_log,
    probe_features,
    server_command,
)

SMI = "nvidia-smi"
GPU_QUERY = "--query-gpu=timestamp,memory.used,memory.total,utilization.gpu"
APPS_QUERY = "--query-compute-apps=pid,process_name,used_memory"
CSV_FORMAT = "--format=csv,noheader,nounits"


@dataclass(frozen=True)
class GpuSample:
    ts: str
    used_mib: int
    total_mib: int
    util_pct: int


@dataclass(frozen=True)
class MemPoint:
    combo_id: str
    kv: str            # KVSpec.label
    ctx: int
    idle_mib: int      # GPU used before starting the server
    loaded_mib: int    # GPU used after the server is ready (= idle_mib unless status "ok")
    kv_mib: float      # from the server log
    compute_mib: float  # device (GPU) compute buffers from the server log
    status: str        # "ok" | "kv_mismatch" | "oom" | "error"
    host_compute_mib: float | None = None   # host compute buffers (CUDA_Host, CPU); None: older file
    # other GPU processes right before this point: True / False, None = unknown. Keep last.
    shared_gpu: bool | None = None


def _data_lines(text: str) -> list[str]:
    return [ln.strip() for ln in text.splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")]


def _int_or_zero(value: str) -> int:
    value = value.strip()
    try:
        return int(value)
    except ValueError:  # "[N/A]", "[Not Supported]"
        return 0


def parse_gpu_csv(text: str) -> list[GpuSample]:
    samples = []
    for line in _data_lines(text):
        ts, used, total, util = [f.strip() for f in line.rsplit(",", 3)]
        samples.append(GpuSample(ts, _int_or_zero(used), _int_or_zero(total), _int_or_zero(util)))
    return samples


def nvidia_smi_available() -> bool:
    return shutil.which(SMI) is not None


def _run_smi(args: list[str]) -> str:
    out = subprocess.run([SMI, *args], capture_output=True, text=True, timeout=30, check=True)
    return out.stdout


def _run_smi_apps() -> str:
    return _run_smi([APPS_QUERY, CSV_FORMAT])


def _used_mib() -> int:
    """Total used memory of GPU 0 in MiB."""
    lines = _data_lines(_run_smi(["--query-gpu=memory.used", CSV_FORMAT]))
    if not lines:
        raise RuntimeError("nvidia-smi returned no GPU memory reading")
    return int(lines[0])


def other_gpu_processes(own_pids: set[int]) -> list[tuple[int, str, int]]:
    """(pid, name, used_mib) of compute processes on the GPU that are not ours."""
    procs = []
    for line in _data_lines(_run_smi_apps()):
        pid_s, rest = line.split(",", 1)          # names may contain commas:
        name, mem_s = rest.rsplit(",", 1)         # pid from the left, memory from the right
        pid = int(pid_s.strip())
        if pid in own_pids:
            continue
        procs.append((pid, name.strip(), _int_or_zero(mem_s)))
    return procs


class GpuSampler:
    """Run `nvidia-smi ... -lms <interval>` writing CSV rows to `out_csv`; a context manager."""

    def __init__(self, out_csv: Path, interval_ms: int = 1000, kill_after_s: float = 5.0):
        self.out_csv = Path(out_csv)
        self.interval_ms = interval_ms
        self.kill_after_s = kill_after_s
        self.proc: subprocess.Popen | None = None
        self._file: IO[bytes] | None = None

    def command(self) -> list[str]:
        return [SMI, GPU_QUERY, CSV_FORMAT, "-lms", str(self.interval_ms)]

    def start(self) -> None:
        if not nvidia_smi_available():
            raise RuntimeError("nvidia-smi not found on PATH; cannot sample GPU memory "
                               "(check nvidia_smi_available() first)")
        self.out_csv.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.out_csv, "wb")
        self.proc = subprocess.Popen(self.command(), stdout=self._file,
                                     stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                                     start_new_session=True)

    def _signal(self, sig: int) -> None:
        try:
            os.killpg(self.proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self._signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=self.kill_after_s)
            except subprocess.TimeoutExpired:
                self._signal(signal.SIGKILL)
                self.proc.wait()
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> GpuSampler:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()


WARMUP_BODY = {"prompt": "Hello", "n_predict": 1, "temperature": 0.0, "cache_prompt": False}
WARMUP_TIMEOUT_S = 600
LOADED_READINGS = 3
LOADED_READING_GAP_S = 0.5


def _kv_status(info: LogInfo, kv: KVSpec) -> str:
    try:
        check_kv(info, kv)
    except KVMismatch:
        return "kv_mismatch"
    return "ok"


def _warm_and_read(server: LlamaServer, info: LogInfo, kv: KVSpec, port: int,
                   post: Callable, sleep: Callable[[float], None],
                   read_used: Callable[[], int]) -> tuple[int, LogInfo, str]:
    """Check K/V types, run one tiny completion, re-check, then read GPU memory.

    The warm-up matters twice: some CUDA allocations (cuBLAS workspace, graphs, pools)
    happen only on the first decode, and the FlashAttention K/V-type substitution warning
    is printed only at the first kernel call.
    """
    status = _kv_status(info, kv)
    resp = post(f"http://127.0.0.1:{port}/completion", json=WARMUP_BODY,
                timeout=WARMUP_TIMEOUT_S)
    resp.raise_for_status()
    info = parse_server_log(server.read_log())
    if status == "ok":
        status = _kv_status(info, kv)
    readings = []
    for i in range(LOADED_READINGS):
        if i:
            sleep(LOADED_READING_GAP_S)
        readings.append(read_used())
    return max(readings), info, status


def _shared_now(gpu_procs: Callable[[], Sequence | None] | None) -> bool | None:
    if gpu_procs is None:
        return None
    procs = gpu_procs()
    return None if procs is None else bool(procs)


def measure_memory_curve(binary: Path, combo: str, model_path: Path, kvs: Iterable[KVSpec],
                         ctxs: Iterable[int], out_path: Path, *,
                         feats: ServerFeatures | None = None, port: int = 8090,
                         log_dir: Path | None = None, post: Callable = requests.post,
                         sleep: Callable[[float], None] = time.sleep,
                         used_mib: Callable[[], int] | None = None,
                         gpu_procs: Callable[[], Sequence | None] | None = None) -> list[MemPoint]:
    """Start the server for each kv × ctx and record GPU memory; appends JSON lines to out_path.

    Status: "ok"; "kv_mismatch" (K/V types differ from `kv` or a fallback warning was logged,
    at startup or after warm-up — the measured MiB values are kept but describe the
    configuration llama.cpp actually used); "oom"; "error" (start failure, unparsable log or
    failed warm-up request — MiB values 0.0, loaded_mib = idle_mib).

    `used_mib` replaces the nvidia-smi GPU-memory reading; only for sanity runs on a
    machine without an NVIDIA GPU (the MiB columns are then meaningless).
    `gpu_procs` lists the other GPU processes (None: unknown); it is called right before
    each point and sets the point's shared_gpu. Without it every shared_gpu is None.
    """
    if feats is None:
        feats = probe_features(binary)
    read_used = used_mib if used_mib is not None else _used_mib
    out_path = Path(out_path)
    log_dir = Path(log_dir) if log_dir is not None else out_path.parent / "memory_logs"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ctxs = tuple(ctxs)
    points: list[MemPoint] = []
    with open(out_path, "a") as out:
        for kv in kvs:
            for ctx in ctxs:
                shared = _shared_now(gpu_procs)
                idle = read_used()
                cmd = server_command(binary, model_path, kv, ctx, port, feats)
                server = LlamaServer(cmd, log_dir / f"{combo}_{kv.label}_{ctx}.log", port)
                try:
                    info = server.start()
                    loaded, info, status = _warm_and_read(server, info, kv, port, post, sleep,
                                                          read_used)
                    point = MemPoint(combo, kv.label, ctx, idle, loaded, info.kv_mib,
                                     info.compute_mib, status, info.host_compute_mib, shared)
                except ServerOOM:
                    point = MemPoint(combo, kv.label, ctx, idle, idle, 0.0, 0.0, "oom", 0.0, shared)
                except (ServerStartError, LogParseError, requests.RequestException):
                    point = MemPoint(combo, kv.label, ctx, idle, idle, 0.0, 0.0, "error", 0.0,
                                     shared)
                finally:
                    server.stop()
                out.write(json.dumps(asdict(point)) + "\n")
                out.flush()
                points.append(point)
    return points
