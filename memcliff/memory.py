"""GPU memory recording (nvidia-smi) and the memory curve (design 6-4).

`GpuSampler` logs GPU memory every second (placement-check: every 200 ms) while trials
run; `read_gpu_csv` reads such a log (counting rows cut off when the sampler stopped) and
`gpu_peaks` sums it up per GPU. `measure_memory_curve` starts llama-server at
several max-context sizes per KV condition and records GPU memory before/after loading
plus the KV and compute buffer sizes from the server log (device compute buffers in
`compute_mib`, host ones in `host_compute_mib`); then it sends one real long request and
records the peak GPU memory while that document is processed (design 12-B: the peak, not
the memory after loading, decides whether a document fits).

GPUs are named by the numbers nvidia-smi shows (`index`, PCI bus order). Given the
selected GPUs, memory readings, the sampler and the check for other processes cover only
them (design 12-A: a process on another GPU does not share our pair); the memory curve
is measured on one GPU. llama-server itself is given its GPUs by uuid (`gpu_uuids`,
design 12-B).

A memory curve resumes: run again on the same file, it measures only the points not yet
settled (measure_memory_curve). A GPU memory reading that fails is retried; one that keeps
failing makes that point "error", not the whole curve.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import IO, Callable, ContextManager, Iterable, Mapping, Sequence

import requests

from memcliff.config import MEMORY_LONG_N_PREDICT, PEAK_SAMPLE_MS, KVSpec
from memcliff.server import (
    LOCAL_HTTP,
    KVMismatch,
    LlamaServer,
    LogInfo,
    LogParseError,
    ServerFeatures,
    ServerOOM,
    ServerStartError,
    _is_oom,
    check_kv,
    parse_server_log,
    probe_features,
    server_command,
    server_env,
)
from memcliff.runner import REQUEST_TIMEOUT_S, TOKEN_TOLERANCE

SMI = "nvidia-smi"
GPU_QUERY = "--query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu"
APPS_QUERY = "--query-compute-apps=gpu_uuid,pid,process_name,used_memory"
CSV_FORMAT = "--format=csv,noheader,nounits"


@dataclass(frozen=True)
class GpuSample:
    ts: str
    used_mib: int
    total_mib: int
    util_pct: int
    gpu_index: int | None = None   # nvidia-smi GPU number; None in files without it. Keep last.


@dataclass(frozen=True)
class MemPoint:
    combo_id: str
    kv: str            # KVSpec.label
    ctx: int
    idle_mib: int | None    # GPU used before starting the server (None: could not be read)
    loaded_mib: int | None  # GPU used after the server is ready (= idle_mib unless status "ok")
    kv_mib: float      # from the server log
    compute_mib: float  # device (GPU) compute buffers from the server log
    status: str        # "ok" | "kv_mismatch" | "oom" | "error"
    host_compute_mib: float | None = None   # host compute buffers (CUDA_Host, CPU); None: older file
    # other GPU processes right before this point: True / False, None = unknown
    shared_gpu: bool | None = None
    # The point's real long request (design 12-B); all None without one (the server did not
    # start, no prompt for this ctx, or a file written before it). Keep these last.
    peak_mib: int | None = None       # GPU used at most during the request and right after it
    long_status: str | None = None    # "ok" | "oom" | "error" | "kv_mismatch"
    long_tokens: int | None = None    # tokens_evaluated of its answer
    long_seconds: float | None = None  # wall time of the request


def _data_lines(text: str) -> list[str]:
    return [ln.strip() for ln in text.splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")]


def _int_or_zero(value: str) -> int:
    value = value.strip()
    try:
        return int(value)
    except ValueError:  # "[N/A]", "[Not Supported]"
        return 0


def _gpu_row(line: str) -> GpuSample:
    """One GpuSampler CSV row; ValueError when it has neither 5 nor 4 fields or a bad index."""
    fields = [f.strip() for f in line.rsplit(",", 4)]
    if len(fields) == 5:
        ts, index, used, total, util = fields
        gpu: int | None = int(index)
    else:
        ts, used, total, util = fields      # ValueError for any other number of fields
        gpu = None
    return GpuSample(ts, _int_or_zero(used), _int_or_zero(total), _int_or_zero(util), gpu)


def parse_gpu_csv(text: str) -> list[GpuSample]:
    """Rows of a GpuSampler CSV: "ts, index, used, total, util" (GPU_QUERY: one row per GPU
    per sample), or "ts, used, total, util" of files written before the index column.
    Strict: ValueError for a row that does not parse (read_gpu_csv counts them instead)."""
    return [_gpu_row(line) for line in _data_lines(text)]


def read_gpu_csv(path: Path) -> tuple[list[GpuSample], int]:
    """(samples, number of bad rows) of a GpuSampler CSV file. A row that does not parse is
    left out and counted, not raised: nvidia-smi stopped mid-write (GpuSampler.stop, its
    SIGKILL fallback) leaves a cut-off last row. In a file whose rows carry the GPU number,
    a row without it is such a cut-off row too (e.g. "ts, 0, 9100, 163")."""
    lines = _data_lines(Path(path).read_text(encoding="utf-8", errors="replace"))
    numbered = any(len(line.rsplit(",", 4)) == 5 for line in lines)
    samples: list[GpuSample] = []
    bad = 0
    for line in lines:
        try:
            sample = _gpu_row(line)
        except ValueError:
            bad += 1
            continue
        if numbered and sample.gpu_index is None:
            bad += 1
            continue
        samples.append(sample)
    return samples, bad


def gpu_peaks(samples: Sequence[GpuSample]) -> dict[int, tuple[int, int, int]]:
    """GPU number -> (first used, largest used, total) MiB over `samples` in their order;
    rows without a GPU number (files written before the index column) are left out."""
    peaks: dict[int, tuple[int, int, int]] = {}
    for s in samples:
        if s.gpu_index is None:
            continue
        first, peak, total = peaks.get(s.gpu_index, (s.used_mib, s.used_mib, s.total_mib))
        peaks[s.gpu_index] = (first, max(peak, s.used_mib), max(total, s.total_mib))
    return dict(sorted(peaks.items()))


def nvidia_smi_available() -> bool:
    return shutil.which(SMI) is not None


def _run_smi(args: list[str]) -> str:
    out = subprocess.run([SMI, *args], capture_output=True, text=True, timeout=30, check=True)
    return out.stdout


def _run_smi_apps() -> str:
    return _run_smi([APPS_QUERY, CSV_FORMAT])


def _gpu_column(field: str) -> dict[int, str]:
    """GPU number -> `field` for every GPU nvidia-smi lists (`--query-gpu=index,<field>`)."""
    column: dict[int, str] = {}
    for line in _data_lines(_run_smi([f"--query-gpu=index,{field}", CSV_FORMAT])):
        index, value = line.split(",", 1)
        column[int(index)] = value.strip()
    return column


def visible_gpus() -> list[int]:
    """Numbers of the GPUs nvidia-smi lists, in order."""
    return sorted(_gpu_column("uuid"))


def gpu_uuid_map() -> dict[str, int]:
    """GPU uuid -> GPU number (`--query-compute-apps` names a process's GPU by its uuid)."""
    return {uuid: index for index, uuid in _gpu_column("uuid").items()}


def _selected(field: str, indices: Sequence[int]) -> list[str]:
    """`field` of the GPUs `indices`, in that order; [] when none is given or without
    nvidia-smi (CPU at home). ValueError for a number nvidia-smi does not list."""
    if not indices or not nvidia_smi_available():
        return []
    column = _gpu_column(field)
    missing = [i for i in indices if i not in column]
    if missing:
        raise ValueError(f"nvidia-smi lists no GPU {', '.join(map(str, missing))}")
    return [column[i] for i in indices]


def gpu_names(indices: Sequence[int]) -> list[str]:
    """Names of the GPUs `indices`, in that order (see _selected)."""
    return _selected("name", indices)


def gpu_uuids(indices: Sequence[int]) -> list[str]:
    """UUIDs of the GPUs `indices`, in that order (see _selected): llama-server is given its
    GPUs by uuid (design 12-B)."""
    return _selected("uuid", indices)


def _used_mib(indices: Sequence[int] = (0,)) -> int:
    """Used memory in MiB of the GPUs `indices` together (default: GPU 0)."""
    used = _gpu_column("memory.used")
    missing = [i for i in indices if i not in used]
    if missing:
        raise RuntimeError(f"nvidia-smi returned no memory reading for GPU "
                           f"{', '.join(map(str, missing))}")
    return sum(int(used[i]) for i in indices)


def other_gpu_processes(own_pids: set[int], indices: Sequence[int] | None = None
                        ) -> list[tuple[int, str, int]]:
    """(pid, name, used_mib) of compute processes that are not ours, on any GPU or, with
    `indices`, only on those GPUs. A process on several of these GPUs is one entry (memory
    summed). A process on a GPU whose uuid nvidia-smi does not list is kept: it cannot be
    ruled out."""
    uuid_index = gpu_uuid_map() if indices is not None else {}
    procs: dict[int, tuple[str, int]] = {}
    for line in _data_lines(_run_smi_apps()):
        uuid, pid_s, rest = line.split(",", 2)    # names may contain commas: uuid and pid
        name, mem_s = rest.rsplit(",", 1)         # from the left, memory from the right
        pid = int(pid_s.strip())
        if pid in own_pids:
            continue
        gpu = uuid_index.get(uuid.strip())
        if indices is not None and gpu is not None and gpu not in indices:
            continue
        old_name, old_mib = procs.get(pid, (name.strip(), 0))
        procs[pid] = (old_name, old_mib + _int_or_zero(mem_s))
    return [(pid, name, mib) for pid, (name, mib) in procs.items()]


class GpuSampler:
    """Run `nvidia-smi ... -lms <interval>` writing CSV rows to `out_csv` (one row per GPU
    per sample; with `gpus` only those GPUs); a context manager."""

    def __init__(self, out_csv: Path, interval_ms: int = 1000, kill_after_s: float = 5.0,
                 gpus: tuple[int, ...] = ()):
        self.out_csv = Path(out_csv)
        self.interval_ms = interval_ms
        self.kill_after_s = kill_after_s
        self.gpus = tuple(gpus)
        self.proc: subprocess.Popen | None = None
        self._file: IO[bytes] | None = None

    def command(self) -> list[str]:
        select = ["-i", ",".join(map(str, self.gpus))] if self.gpus else []
        return [SMI, GPU_QUERY, CSV_FORMAT, *select, "-lms", str(self.interval_ms)]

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
GPU_READ_RETRIES = 3          # a failed or timed-out GPU memory reading is tried again ...
GPU_READ_RETRY_GAP_S = 1.0    # ... this long after each failure
# a point whose last record has one of these statuses is not measured again on resume
SETTLED = frozenset({"ok", "oom", "kv_mismatch"})


class GpuReadError(RuntimeError):
    """GPU memory could not be read, also after GPU_READ_RETRIES retries."""


def _retrying(read_used: Callable[[], int], sleep: Callable[[float], None]) -> Callable[[], int]:
    """`read_used`, tried again up to GPU_READ_RETRIES times GPU_READ_RETRY_GAP_S apart when
    it fails (nvidia-smi error, timeout, unreadable output); then GpuReadError."""
    def read() -> int:
        for attempt in range(GPU_READ_RETRIES + 1):
            if attempt:
                sleep(GPU_READ_RETRY_GAP_S)
            try:
                return read_used()
            except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as e:
                last = e
        raise GpuReadError(f"nvidia-smi could not read the GPU memory, also after "
                           f"{GPU_READ_RETRIES} retries {GPU_READ_RETRY_GAP_S:g} s apart: "
                           f"{type(last).__name__}: {last}")
    return read


def _settled(p: MemPoint) -> bool:
    """A recorded point that a resumed curve keeps: it started ("ok", or "kv_mismatch",
    which a new --run-id re-measures) or ran out of memory, and its long request, if any,
    did not end in "error"."""
    return p.status in SETTLED and p.long_status != "error"


def _recorded_points(path: Path) -> list[MemPoint]:
    """The points already in a curve file, in order. A last line without its newline (a
    write cut off by an interruption) is removed from the file; any other line that is not a
    point is a ValueError naming the file."""
    if not path.exists():
        return []
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        with path.open("r+b") as f:
            f.truncate(data.rfind(b"\n") + 1)
        data = data[:data.rfind(b"\n") + 1]
    points = []
    for i, line in enumerate(data.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            points.append(MemPoint(**json.loads(line)))
        except (ValueError, TypeError):
            raise ValueError(f"{path}: line {i} is not a memory point; the curve file is not "
                             "edited by hand: send it home") from None
    return points


def _point_files(log_dir: Path, name: str) -> tuple[Path, Path]:
    """(server log, GPU samples) of a point: <name>.log and <name>.gpu.csv, or <name>.<n>.*
    with the first n that keeps the files of an earlier measurement of the point."""
    n = 0
    while True:
        stem = name if n == 0 else f"{name}.{n}"
        log, csv = log_dir / f"{stem}.log", log_dir / f"{stem}.gpu.csv"
        if not (log.exists() or csv.exists()):
            return log, csv
        n += 1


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


# "CUDA error: <message>" (ggml-cuda) logged since the long request was sent
_CUDA_ERROR_RE = re.compile(r"\bCUDA error\b", re.IGNORECASE)


def _failed_long_status(log_since: str, exited: bool) -> str:
    """long_status of a long request that got no 2xx answer, from the server log written
    since it was sent: "oom" with an out-of-memory message (OOM_MARKERS); "error" with a
    CUDA error line that is not one (e.g. an illegal memory access); "oom" when the process
    has ended with neither (the logger can lose its last lines when the process aborts);
    else "error" (e.g. a timeout while the server still runs)."""
    if _is_oom(log_since):
        return "oom"
    if any(_CUDA_ERROR_RE.search(line) for line in log_since.splitlines()):
        return "error"
    return "oom" if exited else "error"


def _sampled_mib(path: Path, gpu: int) -> list[int]:
    """Used MiB of GPU `gpu` in a GpuSampler file, read with read_gpu_csv (rows cut off when
    the sampler stopped are left out); [] without the file (no sampler) or a row of `gpu`."""
    if not path.is_file():
        return []
    samples, _bad = read_gpu_csv(path)
    return [s.used_mib for s in samples if s.gpu_index == gpu]


def _long_request(server: LlamaServer, kv: KVSpec, port: int, prompt: str, prompt_tokens: int,
                  post: Callable, read_used: Callable[[], int],
                  sampler: Callable[[Path], ContextManager], csv_path: Path,
                  gpu: int) -> tuple[int, str, int | None, float]:
    """Send one real long request while `sampler` records `csv_path`, then read GPU memory
    once; returns (peak_mib, long_status, long_tokens, long_seconds) as measure_memory_curve
    describes them."""
    body = {"prompt": prompt, "n_predict": MEMORY_LONG_N_PREDICT, "temperature": 0.0,
            "cache_prompt": False}
    started = len(server.read_log())
    csv_path.unlink(missing_ok=True)        # only rows written during this request count
    failed, answer = False, None
    with sampler(csv_path):
        t0 = time.monotonic()
        try:
            resp = post(f"http://127.0.0.1:{port}/completion", json=body,
                        timeout=REQUEST_TIMEOUT_S)
            resp.raise_for_status()
        except requests.RequestException:
            failed = True
        else:
            try:
                answer = resp.json()
            except ValueError:
                answer = None
        seconds = round(time.monotonic() - t0, 1)     # the request alone, not the sampler
    peak = max([read_used(), *_sampled_mib(csv_path, gpu)])
    if failed:
        status = _failed_long_status(server.read_log()[started:], server.exited())
        return peak, status, None, seconds
    answer = answer if isinstance(answer, dict) else {}
    tokens = answer.get("tokens_evaluated")
    tokens = tokens if isinstance(tokens, int) else None
    try:
        status = _kv_status(parse_server_log(server.read_log()), kv)
    except LogParseError:
        status = "error"
    valid = (not answer.get("truncated") and tokens is not None
             and abs(tokens - prompt_tokens) <= TOKEN_TOLERANCE)    # as for a trial
    if status == "ok" and not valid:
        status = "error"
    return peak, status, tokens, seconds


def _shared_now(gpu_procs: Callable[[], Sequence | None] | None) -> bool | None:
    if gpu_procs is None:
        return None
    procs = gpu_procs()
    return None if procs is None else bool(procs)


def measure_memory_curve(binary: Path, combo: str, model_path: Path, kvs: Iterable[KVSpec],
                         ctxs: Iterable[int], out_path: Path, *,
                         feats: ServerFeatures | None = None, port: int = 8090,
                         log_dir: Path | None = None, post: Callable = LOCAL_HTTP.post,
                         sleep: Callable[[float], None] = time.sleep,
                         used_mib: Callable[[], int] | None = None,
                         gpu_procs: Callable[[], Sequence | None] | None = None,
                         gpus: tuple[int, ...] = (0,),
                         uuids: Sequence[str] = (),
                         long_prompts: Mapping[int, tuple[str, int]] | None = None,
                         sampler: Callable[[Path], ContextManager[GpuSampler]] | None = None,
                         on_error: Callable[[str], None] | None = None
                         ) -> list[MemPoint]:
    """Start the server for each kv × ctx and record GPU memory; appends JSON lines to out_path.

    Status: "ok"; "kv_mismatch" (K/V types differ from `kv` or a fallback warning was logged,
    at startup or after warm-up — the measured MiB values are kept but describe the
    configuration llama.cpp actually used); "oom"; "error" (start failure, unparsable log,
    failed warm-up request, or a GPU memory reading that failed also after GPU_READ_RETRIES
    retries GPU_READ_RETRY_GAP_S apart — MiB values 0.0, loaded_mib = idle_mib, and idle_mib
    None when it was that reading). A failed reading ends only its point: `on_error` gets one
    line saying which point and why, and the next point is measured.

    Resume: points already in `out_path` (a file of an earlier, interrupted or failed run of
    the same curve) are not measured again when their last record is settled (_settled:
    status "ok", "oom" or "kv_mismatch" and a long request, if any, not "error"); the others
    are measured and appended. A last line cut off by an interruption is removed first. A
    re-measured point's server log and GPU samples go to <name>.<n>.log / .gpu.csv
    (_point_files), so the earlier ones are kept. Returns one point per kv × ctx, in that
    order: the settled point recorded before, or the one measured now.

    The long request (design 12-B): at a point with status "ok" whose ctx has a prompt in
    `long_prompts` (ctx -> (prompt, prompt_tokens)), after the loaded readings the sampler
    records <log_dir>/<combo>_<kv>_<ctx>.gpu.csv while one /completion of that prompt
    (n_predict MEMORY_LONG_N_PREDICT, temperature 0, cache_prompt false) runs; then GPU
    memory is read once more. peak_mib is the larger of that reading and the largest sampled
    row of the curve GPU (read_gpu_csv; without such a row, e.g. no sampler, the reading
    alone). long_status: "ok" (2xx, not truncated, tokens_evaluated within prompt_tokens ±
    TOKEN_TOLERANCE, as for a trial); "oom" (the request failed and the server log written
    since it was sent has an out-of-memory message, or the server process has ended with no
    CUDA error line in that log); "kv_mismatch" (it was answered, but the K/V re-check of
    the log fails, e.g. a fallback warning first logged at the long batch); "error"
    otherwise, e.g. a failure with a CUDA error that is not out of memory
    (_failed_long_status). The request's timeout is REQUEST_TIMEOUT_S, as for a trial.
    long_tokens is the answer's tokens_evaluated,
    long_seconds the request's wall time. The point's status is not changed; without a long
    request the four fields are None.
    `sampler` (path -> context manager recording GPU memory to path) defaults to
    GpuSampler(path, PEAK_SAMPLE_MS, gpus), or to no sampling when `used_mib` is given.

    `gpus` is the GPU the curve is measured on (design 12-A: one GPU, default GPU 0):
    llama-server sees only it (server_env; by its uuid when `uuids` gives it, design 12-B)
    and the readings are its memory alone. ValueError for `long_prompts` with other than
    one GPU.
    `used_mib` replaces the nvidia-smi GPU-memory reading; only for sanity runs on a
    machine without an NVIDIA GPU (the MiB columns are then meaningless).
    `gpu_procs` lists the other GPU processes (None: unknown); it is called right before
    each point and sets the point's shared_gpu. Without it every shared_gpu is None.
    """
    gpus = tuple(gpus)
    long_prompts = dict(long_prompts or {})
    if long_prompts and len(gpus) != 1:
        raise ValueError(f"the long request's peak is read on one GPU, not on GPUs {gpus}")
    if feats is None:
        feats = probe_features(binary)
    read_used = _retrying(used_mib if used_mib is not None else (lambda: _used_mib(gpus)), sleep)
    if sampler is None:
        sampler = ((lambda path: nullcontext()) if used_mib is not None else
                   (lambda path: GpuSampler(path, interval_ms=PEAK_SAMPLE_MS, gpus=gpus)))
    env = server_env(gpus=gpus, uuids=tuple(uuids))
    out_path = Path(out_path)
    log_dir = Path(log_dir) if log_dir is not None else out_path.parent / "memory_logs"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ctxs = tuple(ctxs)
    last = {(p.kv, p.ctx): p for p in _recorded_points(out_path) if p.combo_id == combo}
    points: list[MemPoint] = []
    with open(out_path, "a") as out:
        for kv in kvs:
            for ctx in ctxs:
                recorded = last.get((kv.label, ctx))
                if recorded is not None and _settled(recorded):
                    points.append(recorded)
                    continue
                shared = _shared_now(gpu_procs)
                log_path, csv_path = _point_files(log_dir, f"{combo}_{kv.label}_{ctx}")
                failed: GpuReadError | None = None
                try:
                    idle = read_used()
                except GpuReadError as e:       # no server is started for this point
                    point = MemPoint(combo, kv.label, ctx, None, None, 0.0, 0.0, "error", 0.0,
                                     shared)
                    failed = e
                else:
                    cmd = server_command(binary, model_path, kv, ctx, port, feats, gpus=gpus)
                    server = LlamaServer(cmd, log_path, port, env=env)
                    try:
                        info = server.start()
                        loaded, info, status = _warm_and_read(server, info, kv, port, post,
                                                              sleep, read_used)
                        long: tuple = (None, None, None, None)
                        if status == "ok" and ctx in long_prompts:
                            prompt, prompt_tokens = long_prompts[ctx]
                            long = _long_request(server, kv, port, prompt, prompt_tokens, post,
                                                 read_used, sampler, csv_path, gpus[0])
                        point = MemPoint(combo, kv.label, ctx, idle, loaded, info.kv_mib,
                                         info.compute_mib, status, info.host_compute_mib,
                                         shared, *long)
                    except ServerOOM:
                        point = MemPoint(combo, kv.label, ctx, idle, idle, 0.0, 0.0, "oom", 0.0,
                                         shared)
                    except (ServerStartError, LogParseError, requests.RequestException,
                            GpuReadError) as e:
                        point = MemPoint(combo, kv.label, ctx, idle, idle, 0.0, 0.0, "error",
                                         0.0, shared)
                        failed = e if isinstance(e, GpuReadError) else None
                    finally:
                        server.stop()
                out.write(json.dumps(asdict(point)) + "\n")
                out.flush()
                points.append(point)
                if failed is not None and on_error is not None:
                    on_error(f"{combo} {kv.label} ctx {ctx}: {failed}; this point is recorded "
                             "as \"error\" and the curve goes on (run the same command again "
                             "to measure the point again)")
    return points
