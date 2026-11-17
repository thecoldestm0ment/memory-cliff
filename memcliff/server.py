"""Start/stop llama-server for one condition and check its startup log.

Log formats are those of the pinned llama.cpp tag (see LLAMA_CPP_VERSION).
KV-cache and buffer lines are only printed at log verbosity 4 (`-lv 4`) in that
version, so `server_command` adds it whenever `--help` lists the flag.

llama-server runs with the caller's environment minus every `LLAMA_ARG_*` variable
(`server_env`): llama.cpp reads those as defaults for its command-line options, so
one left in the shell would silently change the configuration.

GPU selection (design 12-A): with `gpus` (GPU numbers as nvidia-smi shows them)
`server_env` lets llama-server see only those GPUs, numbered in PCI bus order as
nvidia-smi numbers them, and `server_command` splits the model by layers evenly over two
or more of them (`-sm layer -ts 1,1 --main-gpu 0`): each layer is computed on one GPU,
as with a single GPU. Without `gpus` both are as before (no CUDA variable set, no split).
Given their `uuids` as well (design 12-B, read from nvidia-smi), CUDA_VISIBLE_DEVICES names
the GPUs by uuid, so a different reading of the numbers cannot pick other GPUs.

The effective context is read from the log as well: llama.cpp caps the server slot
(e.g. at the model's training context) without failing, so `check_ctx` compares the
slot context with the requested `-c`.

Every HTTP call to llama-server on 127.0.0.1 (readiness check here, trials, tokenizer,
memory curve) goes through `local_session()`, which ignores the proxy variables of the
environment (`http_proxy`, `HTTP_PROXY`, `all_proxy`, ...): with one set, requests would
send them to the proxy and llama-server would never look ready.
"""
from __future__ import annotations

import os
import re
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Mapping, Sequence

import requests

from memcliff.config import KVSpec


def local_session() -> requests.Session:
    """A requests session for llama-server on 127.0.0.1 that ignores the environment's proxy
    variables (and .netrc): trust_env False."""
    session = requests.Session()
    session.trust_env = False
    return session


# the session of every call to the local llama-server (calls are sequential in one process)
LOCAL_HTTP = local_session()


class ServerStartError(RuntimeError):
    """llama-server did not become ready."""


class ServerOOM(ServerStartError):
    """llama-server exited before ready and its log shows a memory failure."""


class KVMismatch(RuntimeError):
    """The KV cache is not the requested K/V type combination (or a fallback was logged)."""


class LogParseError(ValueError):
    """The startup log lacks the KV-cache lines (e.g. log verbosity too low)."""


class CtxMismatch(ServerStartError):
    """The server's slot context is smaller than the requested ctx (or not in the log)."""


# Interim rule (design 6-5). The second alternative is the CUDA warning format string in
# ggml/src/ggml-cuda/fattn.cu at the pinned tag ("... converting K and V to f16 instead (slow)").
# Task 9's dry-run on the lab GPU must capture the real line and narrow this pattern.
FALLBACK_RE = re.compile(r"fall(?:s|ing)?.?back|converting K and V to f16", re.IGNORECASE)

OOM_MARKERS = ("out of memory", "failed to allocate", "cudamalloc failed", "unable to allocate",
               "cuda error: out of memory")

LOG_VERBOSITY = 4

_KV_SIZE_RE = re.compile(
    r"llama_kv_cache: size =\s*([\d.]+) MiB \([^)]*\), K \((\w+)\):\s*[\d.]+ MiB, V \((\w+)\):")
_COMPUTE_RE = re.compile(r"(\S+) compute buffer size =\s*([\d.]+) MiB")
# "llama_context: n_ctx                 = 4096" / "llama_context: n_ctx_seq             = 4096"
_N_CTX_RE = re.compile(r"llama_context: n_ctx\s+=\s*(\d+)")
_N_CTX_SEQ_RE = re.compile(r"llama_context: n_ctx_seq\s+=\s*(\d+)")
# server slot: "initializing, n_slots = 1, n_ctx_slot = 4096, ..." and
# "new slot, n_ctx = 4096" (both after llama.cpp capped it, e.g. at n_ctx_train)
_SLOT_CTX_RE = re.compile(r"\bn_ctx_slot = (\d+)|\bnew slot, n_ctx = (\d+)")


def _is_host_buffer(name: str) -> bool:
    """Compute buffers in host memory: "CPU" (and CPU_* types) and "<backend>_Host" (pinned)."""
    return name == "CPU" or name.startswith("CPU_") or name.endswith("_Host")


@dataclass(frozen=True)
class ServerFeatures:
    cache_ram_flag: bool
    context_shift_flag: str | None
    no_cache_prompt_flag: bool = False   # `--no-cache-prompt` exists
    fit_flag: bool = False               # `-fit [on|off]` exists (we pass `off`)
    verbosity_flag: str | None = None    # flag that sets log verbosity, e.g. "-lv"


@dataclass(frozen=True)
class LogInfo:
    k_type: str        # distinct K types across caches, comma-joined if more than one
    v_type: str
    kv_mib: float      # sum over KV caches
    compute_mib: float  # device (GPU) compute buffers, summed over devices
    n_kv_caches: int
    fallback_warning: bool
    host_compute_mib: float = 0.0   # host compute buffers (CUDA_Host, CPU), summed
    n_ctx: int | None = None        # llama_context n_ctx (None: not in the log)
    n_ctx_seq: int | None = None    # llama_context n_ctx_seq
    n_ctx_slot: int | None = None   # server slot context, smallest one logged


def parse_help(text: str) -> ServerFeatures:
    if not re.search(r"--flash-attn \[on\|off", text):
        raise ValueError("llama-server too old: `--flash-attn` does not take on|off")
    if "--no-context-shift" in text:
        shift = "--no-context-shift"
    else:
        shift = None
    if re.search(r"(^|[\s,])-lv,", text, re.MULTILINE):
        verbosity = "-lv"
    elif "--log-verbosity" in text:
        verbosity = "--log-verbosity"
    else:
        verbosity = None
    return ServerFeatures(
        cache_ram_flag=bool(re.search(r"--cache-ram\b", text)),
        context_shift_flag=shift,
        no_cache_prompt_flag="--no-cache-prompt" in text,
        fit_flag=bool(re.search(r"--fit \[on\|off", text)),
        verbosity_flag=verbosity,
    )


def server_env(environ: Mapping[str, str] | None = None, gpus: tuple[int, ...] = (),
               uuids: Sequence[str] = ()) -> dict[str, str]:
    """A copy of `environ` (default: os.environ) without any LLAMA_ARG_* variable. With
    `gpus` (nvidia-smi GPU numbers) CUDA sees only those GPUs: CUDA_DEVICE_ORDER=PCI_BUS_ID
    (CUDA's default order may differ from nvidia-smi's) and CUDA_VISIBLE_DEVICES=<gpus>, or
    the GPUs' `uuids` (same order) when given, replacing any value of these two in
    `environ`. ValueError when `uuids` are given but not one per GPU."""
    if uuids and len(uuids) != len(gpus):
        raise ValueError(f"{len(uuids)} GPU uuid(s) for {len(gpus)} GPU(s) {tuple(gpus)}: "
                         "one uuid per GPU")
    src = os.environ if environ is None else environ
    env = {k: v for k, v in src.items() if not k.startswith("LLAMA_ARG_")}
    if gpus:
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = ",".join(uuids) if uuids else ",".join(map(str, gpus))
    return env


def probe_features(binary: Path) -> ServerFeatures:
    out = subprocess.run([str(binary), "--help"], capture_output=True, text=True, timeout=60,
                         env=server_env())
    return parse_help(out.stdout + out.stderr)


def server_command(binary: Path, model_path: Path, kv: KVSpec, ctx: int, port: int,
                   feats: ServerFeatures, gpus: tuple[int, ...] = ()) -> list[str]:
    """The llama-server command line. With two or more `gpus` (run with server_env(gpus=...)),
    the layers are split evenly over them; --main-gpu counts within CUDA_VISIBLE_DEVICES."""
    cmd = [
        str(binary),
        "-m", str(model_path),
        "-c", str(ctx),
        "-ctk", kv.k,
        "-ctv", kv.v,
        "-fa", "on",
        "--parallel", "1",
        "-ngl", "999",
        "--port", str(port),
    ]
    if len(gpus) >= 2:
        cmd += ["-sm", "layer", "-ts", ",".join("1" for _ in gpus), "--main-gpu", "0"]
    if feats.cache_ram_flag:
        cmd += ["--cache-ram", "0"]
    if feats.context_shift_flag:
        cmd.append(feats.context_shift_flag)
    if feats.no_cache_prompt_flag:
        cmd.append("--no-cache-prompt")
    if feats.fit_flag:
        cmd += ["-fit", "off"]  # never let llama.cpp shrink/move anything to fit memory
    if feats.verbosity_flag:
        cmd += [feats.verbosity_flag, str(LOG_VERBOSITY)]
    return cmd


def _join_distinct(values: list[str]) -> str:
    return ",".join(dict.fromkeys(values))


def parse_server_log(text: str) -> LogInfo:
    caches = _KV_SIZE_RE.findall(text)
    if not caches:
        raise LogParseError("no 'llama_kv_cache: size = ...' line in server log "
                            f"(is log verbosity >= {LOG_VERBOSITY}?)")
    compute: dict[str, float] = {}
    for dev, mib in _COMPUTE_RE.findall(text):
        compute[dev] = float(mib)  # a re-reserve reprints; keep the last value per device
    slots = [int(a or b) for a, b in _SLOT_CTX_RE.findall(text)]
    return LogInfo(
        k_type=_join_distinct([k for _, k, _ in caches]),
        v_type=_join_distinct([v for _, _, v in caches]),
        kv_mib=sum(float(size) for size, _, _ in caches),
        compute_mib=sum(mib for dev, mib in compute.items() if not _is_host_buffer(dev)),
        n_kv_caches=len(caches),
        fallback_warning=any(FALLBACK_RE.search(line) for line in text.splitlines()),
        host_compute_mib=sum(mib for dev, mib in compute.items() if _is_host_buffer(dev)),
        n_ctx=_last_int(_N_CTX_RE, text),
        n_ctx_seq=_last_int(_N_CTX_SEQ_RE, text),
        n_ctx_slot=min(slots) if slots else None,
    )


def _last_int(rx: re.Pattern[str], text: str) -> int | None:
    found = rx.findall(text)
    return int(found[-1]) if found else None


def check_kv(info: LogInfo, kv: KVSpec) -> None:
    if info.k_type != kv.k or info.v_type != kv.v:
        raise KVMismatch(f"requested K/V {kv.label}, log shows K={info.k_type} V={info.v_type}")
    if info.fallback_warning:
        raise KVMismatch(f"fallback warning in server log for {kv.label}")


def check_ctx(info: LogInfo, ctx: int) -> None:
    """Raise CtxMismatch unless the server slot holds `ctx` tokens (the requested -c).
    llama.cpp caps the slot (e.g. at the model's training context) with only a warning,
    and a slot context missing from the log cannot be confirmed either."""
    if info.n_ctx_slot is None:
        raise CtxMismatch(f"n_ctx mismatch: requested ctx {ctx}, but the server log has no slot "
                          "context line ('n_ctx_slot = ...'); cannot confirm the effective context")
    if info.n_ctx_slot < ctx:
        raise CtxMismatch(f"n_ctx mismatch: requested ctx {ctx}, the server slot holds only "
                          f"{info.n_ctx_slot} tokens (log: n_ctx {info.n_ctx}, n_ctx_seq "
                          f"{info.n_ctx_seq}, n_ctx_slot {info.n_ctx_slot}); llama.cpp capped it, "
                          "e.g. at the model's training context")


def _is_oom(text: str) -> bool:
    low = text.lower()
    return any(m in low for m in OOM_MARKERS)


class LlamaServer:
    """Run llama-server with stdout+stderr in `log_path`; use as a context manager.
    `env` is its environment (default: server_env() at launch)."""

    def __init__(self, cmd: list[str], log_path: Path, port: int, kill_after_s: float = 5.0,
                 env: dict[str, str] | None = None):
        self.cmd = list(cmd)
        self.log_path = Path(log_path)
        self.port = port
        self.kill_after_s = kill_after_s
        self.env = None if env is None else dict(env)
        self.proc: subprocess.Popen | None = None
        self._log_file: IO[bytes] | None = None

    def __enter__(self) -> LlamaServer:
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def _launch(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = open(self.log_path, "wb")
        self.proc = subprocess.Popen(self.cmd, stdout=self._log_file, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, start_new_session=True,
                                     env=server_env() if self.env is None else self.env)

    def read_log(self) -> str:
        try:
            return self.log_path.read_text(errors="replace")
        except FileNotFoundError:
            return ""

    def exited(self) -> bool:
        """True once the started llama-server process has ended (e.g. died out of memory)."""
        return self.proc is not None and self.proc.poll() is not None

    def _tail(self, n: int = 30) -> str:
        return "\n".join(self.read_log().splitlines()[-n:])

    def start(self, timeout_s: float = 600) -> LogInfo:
        self._launch()
        url = f"http://127.0.0.1:{self.port}/health"
        deadline = time.monotonic() + timeout_s
        try:
            while True:
                if self.proc.poll() is not None:
                    text = self.read_log()
                    msg = (f"llama-server exited with code {self.proc.returncode} before ready; "
                           f"log tail:\n{self._tail()}")
                    raise (ServerOOM if _is_oom(text) else ServerStartError)(msg)
                try:
                    if LOCAL_HTTP.get(url, timeout=2).status_code == 200:
                        break
                except requests.RequestException:
                    pass  # not listening yet
                if time.monotonic() > deadline:
                    raise ServerStartError(f"llama-server not ready after {timeout_s}s; "
                                           f"log tail:\n{self._tail()}")
                time.sleep(0.5)
            return parse_server_log(self.read_log())
        except BaseException:
            self.stop()
            raise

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
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None
