import json
import time
from dataclasses import fields
from pathlib import Path

import pytest
import requests

from memcliff import memory
from memcliff.config import KVSpec
from memcliff.memory import (
    GpuSample,
    GpuSampler,
    MemPoint,
    measure_memory_curve,
    nvidia_smi_available,
    other_gpu_processes,
    parse_gpu_csv,
)
from memcliff.server import (
    LogInfo,
    LogParseError,
    ServerFeatures,
    ServerOOM,
    ServerStartError,
    parse_server_log,
)

FIXTURES = Path(__file__).parent / "fixtures"
NO_FEATS = ServerFeatures(False, None)


def test_parse_gpu_csv():
    s = parse_gpu_csv(FIXTURES.joinpath("nvidia_smi_gpu.csv").read_text())
    assert s[0].used_mib > 0 and s[0].total_mib >= s[0].used_mib


def test_parse_gpu_csv_skips_comments_and_blanks():
    s = parse_gpu_csv(FIXTURES.joinpath("nvidia_smi_gpu.csv").read_text())
    assert s == [
        GpuSample("2026/11/13 10:00:00.123", 1234, 24564, 5),
        GpuSample("2026/11/13 10:00:01.124", 9876, 24564, 87),
        GpuSample("2026/11/13 10:00:02.125", 10240, 24564, 99),
    ]


def test_other_processes_excludes_own(monkeypatch):
    monkeypatch.setattr(memory, "_run_smi_apps", lambda: FIXTURES.joinpath("nvidia_smi_apps.csv").read_text())
    procs = other_gpu_processes(own_pids={1234})
    assert all(pid != 1234 for pid, _, _ in procs)


def test_other_processes_parses_na_and_commas(monkeypatch):
    monkeypatch.setattr(memory, "_run_smi_apps", lambda: FIXTURES.joinpath("nvidia_smi_apps.csv").read_text())
    procs = other_gpu_processes(own_pids={1234})
    assert procs == [
        (4321, "/usr/bin/python3", 3000),
        (5555, "/opt/app/worker, with comma", 512),
        (6666, "/usr/bin/Xorg", 0),
    ]


def test_other_processes_empty(monkeypatch):
    monkeypatch.setattr(memory, "_run_smi_apps", lambda: "\n")
    assert other_gpu_processes(own_pids=set()) == []


def test_run_smi_apps_uses_query(monkeypatch):
    seen = []
    monkeypatch.setattr(memory, "_run_smi", lambda args: seen.append(args) or "")
    memory._run_smi_apps()
    assert seen == [["--query-compute-apps=pid,process_name,used_memory",
                     "--format=csv,noheader,nounits"]]


def test_used_mib_reads_gpu0(monkeypatch):
    seen = []

    def fake(args):
        seen.append(args)
        return "# comment\n2345\n6789\n"
    monkeypatch.setattr(memory, "_run_smi", fake)
    assert memory._used_mib() == 2345
    assert seen == [["--query-gpu=memory.used", "--format=csv,noheader,nounits"]]


def _startup_log(ctx: int, k: str, v: str) -> str:
    kv_mib = ctx / 8
    return (f"I llama_kv_cache: size = {kv_mib:.2f} MiB ({ctx} cells,  24 layers,  1/1 seqs), "
            f"K ({k}): {kv_mib / 2:.2f} MiB, V ({v}): {kv_mib / 2:.2f} MiB\n"
            "I sched_reserve:      CUDA0 compute buffer size =   300.00 MiB\n")


FALLBACK_LINE = "W ggml_cuda: unsupported K/V types, converting K and V to f16 instead (slow)\n"


def _fake_server_class(fail: dict[int, BaseException] | None = None, seen: list | None = None,
                       log_types: tuple[str, str] | None = None, after_warmup: str = "",
                       post_error: BaseException | None = None):
    """Fake LlamaServer. `FakeServer.post` is the matching fake warm-up request: it appends
    `after_warmup` to the most recently started server's log (or raises `post_error`)."""
    fail = fail or {}

    class FakeServer:
        last = None
        posts: list = []

        def __init__(self, cmd, log_path, port):
            self.ctx = int(cmd[cmd.index("-c") + 1])
            self.k, self.v = cmd[cmd.index("-ctk") + 1], cmd[cmd.index("-ctv") + 1]
            self.log = ""
            if seen is not None:
                seen.append((cmd, Path(log_path), port))

        def start(self, timeout_s=600):
            if self.ctx in fail:
                raise fail[self.ctx]
            self.log = _startup_log(self.ctx, *(log_types or (self.k, self.v)))
            FakeServer.last = self
            return parse_server_log(self.log)

        def read_log(self):
            return self.log

        def stop(self):
            pass

        @classmethod
        def post(cls, url, json, timeout):
            cls.posts.append((url, json, timeout))
            if post_error is not None:
                raise post_error
            cls.last.log += after_warmup
            return _OkResponse()
    FakeServer.posts = []
    return FakeServer


def NO_SLEEP(_s):
    pass


class _OkResponse:
    def raise_for_status(self):
        pass


def _ok_post(url, json, timeout):
    return _OkResponse()


def test_memory_curve_marks_oom(monkeypatch, tmp_path):
    class FakeServer:
        def __init__(self, cmd, log_path, port): self.ctx = int(cmd[cmd.index("-c") + 1])
        def start(self, timeout_s=600):
            if self.ctx == 131072: raise ServerOOM("out of memory")
            return LogInfo("f16", "f16", self.ctx / 8, 300.0, 1, False)
        def read_log(self): return _startup_log(self.ctx, "f16", "f16")
        def stop(self): pass
    monkeypatch.setattr(memory, "LlamaServer", FakeServer)
    monkeypatch.setattr(memory, "_used_mib", lambda: 1000)
    pts = measure_memory_curve(Path("bin"), "C1", Path("m.gguf"), (KVSpec("f16", "f16"),), (65536, 131072),
                               tmp_path / "mem.jsonl", feats=NO_FEATS, post=_ok_post, sleep=NO_SLEEP)
    assert [(p.ctx, p.status) for p in pts] == [(65536, "ok"), (131072, "oom")]


def test_memory_curve_records_values_and_jsonl(monkeypatch, tmp_path):
    seen = []
    server_cls = _fake_server_class(fail={131072: ServerOOM("oom")}, seen=seen)
    monkeypatch.setattr(memory, "LlamaServer", server_cls)
    # idle, three loaded readings (max is taken), idle (oom → no loaded reads)
    readings = iter([1000, 4800, 5000, 4900, 1100, 9999])
    monkeypatch.setattr(memory, "_used_mib", lambda: next(readings))
    sleeps = []
    out = tmp_path / "sub" / "mem.jsonl"
    kv = KVSpec("q8_0", "q4_0")
    pts = measure_memory_curve(Path("bin"), "C2", Path("m.gguf"), (kv,), (65536, 131072), out,
                               feats=NO_FEATS, port=9001, post=server_cls.post, sleep=sleeps.append)
    assert pts == [
        MemPoint("C2", "q8_0-q4_0", 65536, 1000, 5000, 8192.0, 300.0, "ok", 0.0),
        MemPoint("C2", "q8_0-q4_0", 131072, 1100, 1100, 0.0, 0.0, "oom", 0.0),
    ]
    assert sleeps == [0.5, 0.5]
    assert server_cls.posts == [("http://127.0.0.1:9001/completion",
                                 {"prompt": "Hello", "n_predict": 1, "temperature": 0.0,
                                  "cache_prompt": False}, 600)]
    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert lines == [
        {"combo_id": "C2", "kv": "q8_0-q4_0", "ctx": 65536, "idle_mib": 1000, "loaded_mib": 5000,
         "kv_mib": 8192.0, "compute_mib": 300.0, "status": "ok", "host_compute_mib": 0.0,
         "shared_gpu": None},
        {"combo_id": "C2", "kv": "q8_0-q4_0", "ctx": 131072, "idle_mib": 1100, "loaded_mib": 1100,
         "kv_mib": 0.0, "compute_mib": 0.0, "status": "oom", "host_compute_mib": 0.0,
         "shared_gpu": None},
    ]
    # server command, port, and one log file per kv×ctx in out_path.parent/memory_logs
    cmds = [c for c, _, _ in seen]
    assert all(c[c.index("-ctk") + 1] == "q8_0" and c[c.index("-ctv") + 1] == "q4_0" for c in cmds)
    assert {p for _, _, p in seen} == {9001}
    logs = [lp for _, lp, _ in seen]
    assert len(set(logs)) == 2
    assert all(lp.parent == out.parent / "memory_logs" for lp in logs)


@pytest.mark.parametrize("exc", [ServerStartError("boom"), LogParseError("no kv line")])
def test_memory_curve_marks_error(monkeypatch, tmp_path, exc):
    server_cls = _fake_server_class(fail={4096: exc})
    monkeypatch.setattr(memory, "LlamaServer", server_cls)
    monkeypatch.setattr(memory, "_used_mib", lambda: 700)
    pts = measure_memory_curve(Path("bin"), "C1", Path("m.gguf"),
                               (KVSpec("f16", "f16"), KVSpec("q4_0", "q4_0")), (4096, 16384),
                               tmp_path / "mem.jsonl", feats=NO_FEATS, log_dir=tmp_path / "logs",
                               post=server_cls.post, sleep=NO_SLEEP)
    assert [(p.kv, p.ctx, p.status) for p in pts] == [
        ("f16-f16", 4096, "error"), ("f16-f16", 16384, "ok"),
        ("q4_0-q4_0", 4096, "error"), ("q4_0-q4_0", 16384, "ok"),
    ]
    assert pts[0].kv_mib == 0.0 and pts[0].loaded_mib == 700


def test_memory_curve_probes_only_without_feats(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(memory, "probe_features", lambda b: calls.append(b) or NO_FEATS)
    server_cls = _fake_server_class()
    monkeypatch.setattr(memory, "LlamaServer", server_cls)
    monkeypatch.setattr(memory, "_used_mib", lambda: 1)
    fast = dict(post=server_cls.post, sleep=NO_SLEEP)
    measure_memory_curve(Path("bin"), "C1", Path("m.gguf"), (KVSpec("f16", "f16"),), (4096,),
                         tmp_path / "a.jsonl", feats=NO_FEATS, **fast)
    assert calls == []
    measure_memory_curve(Path("bin"), "C1", Path("m.gguf"), (KVSpec("f16", "f16"),), (4096,),
                         tmp_path / "b.jsonl", **fast)
    assert calls == [Path("bin")]


def _curve(monkeypatch, tmp_path, server_cls, readings=(1000, 2000, 2000, 2000)):
    monkeypatch.setattr(memory, "LlamaServer", server_cls)
    it = iter(readings)
    monkeypatch.setattr(memory, "_used_mib", lambda: next(it))
    return measure_memory_curve(Path("bin"), "C1", Path("m.gguf"), (KVSpec("q4_0", "q4_0"),),
                                (4096,), tmp_path / "mem.jsonl", feats=NO_FEATS,
                                post=server_cls.post, sleep=NO_SLEEP)


def test_memory_curve_kv_mismatch_at_startup(monkeypatch, tmp_path):
    # llama.cpp substituted f16 for the requested q4_0 cache; measured values are kept
    server_cls = _fake_server_class(log_types=("f16", "f16"))
    pts = _curve(monkeypatch, tmp_path, server_cls)
    assert pts == [MemPoint("C1", "q4_0-q4_0", 4096, 1000, 2000, 512.0, 300.0, "kv_mismatch", 0.0)]
    assert len(server_cls.posts) == 1  # still warmed up and measured


def test_memory_curve_fallback_only_after_warmup(monkeypatch, tmp_path):
    # the FlashAttention fallback warning appears only at the first kernel call;
    # the warm-up re-parse also picks up the re-reserved compute buffer
    server_cls = _fake_server_class(
        after_warmup=FALLBACK_LINE + "I sched_reserve: CUDA0 compute buffer size = 350.00 MiB\n")
    pts = _curve(monkeypatch, tmp_path, server_cls)
    assert pts == [MemPoint("C1", "q4_0-q4_0", 4096, 1000, 2000, 512.0, 350.0, "kv_mismatch", 0.0)]


def test_memory_curve_records_device_and_host_compute(monkeypatch, tmp_path):
    server_cls = _fake_server_class(
        after_warmup="I sched_reserve:  CUDA_Host compute buffer size =    20.00 MiB\n")
    (p,) = _curve(monkeypatch, tmp_path, server_cls)
    assert (p.compute_mib, p.host_compute_mib, p.status) == (300.0, 20.0, "ok")


def test_memory_curve_checks_gpu_processes_right_before_each_point(monkeypatch, tmp_path):
    events = []
    base = _fake_server_class()

    class Server(base):
        def start(self, timeout_s=600):
            events.append(("start", self.ctx))
            return super().start(timeout_s)

    monkeypatch.setattr(memory, "LlamaServer", Server)
    monkeypatch.setattr(memory, "_used_mib", lambda: 1000)
    found = iter([[], [(7, "blender", 900)], None])     # alone, shared, unknown

    def gpu_procs():
        events.append(("check", None))
        return next(found)

    out = tmp_path / "mem.jsonl"
    pts = measure_memory_curve(Path("bin"), "C1", Path("m.gguf"), (KVSpec("f16", "f16"),),
                               (4096, 16384, 32768), out, feats=NO_FEATS, post=Server.post,
                               sleep=NO_SLEEP, gpu_procs=gpu_procs)
    assert [p.shared_gpu for p in pts] == [False, True, None]
    assert events == [("check", None), ("start", 4096), ("check", None), ("start", 16384),
                      ("check", None), ("start", 32768)]
    assert [json.loads(line)["shared_gpu"] for line in out.read_text().splitlines()] == [
        False, True, None]


def test_memory_curve_without_gpu_check_is_unknown(monkeypatch, tmp_path):
    (p,) = _curve(monkeypatch, tmp_path, _fake_server_class())
    assert p.shared_gpu is None


def test_memory_point_positional_fields_unchanged():
    p = MemPoint("C1", "f16-f16", 4096, 1, 2, 3.0, 4.0, "ok")
    assert (p.host_compute_mib, p.shared_gpu) == (None, None)
    assert [f.name for f in fields(MemPoint)][-1] == "shared_gpu"


def test_memory_curve_warmup_failure_is_error(monkeypatch, tmp_path):
    server_cls = _fake_server_class(post_error=requests.ConnectionError("refused"))
    pts = _curve(monkeypatch, tmp_path, server_cls)
    assert pts == [MemPoint("C1", "q4_0-q4_0", 4096, 1000, 1000, 0.0, 0.0, "error", 0.0)]


def test_memory_curve_loaded_is_max_of_readings(monkeypatch, tmp_path):
    pts = _curve(monkeypatch, tmp_path, _fake_server_class(), readings=(1000, 3000, 3500, 3200))
    assert pts[0].loaded_mib == 3500 and pts[0].status == "ok"


def test_memory_curve_used_mib_override_skips_nvidia_smi(monkeypatch, tmp_path):
    # GPU-less sanity run (cli memory-curve --allow-no-gpu): readings come from `used_mib`
    server_cls = _fake_server_class()
    monkeypatch.setattr(memory, "LlamaServer", server_cls)

    def no_smi():
        raise AssertionError("nvidia-smi must not be read")

    monkeypatch.setattr(memory, "_used_mib", no_smi)
    pts = measure_memory_curve(Path("bin"), "C1", Path("m.gguf"), (KVSpec("f16", "f16"),), (4096,),
                               tmp_path / "mem.jsonl", feats=NO_FEATS, post=server_cls.post,
                               sleep=NO_SLEEP, used_mib=lambda: 0)
    assert pts == [MemPoint("C1", "f16-f16", 4096, 0, 0, 512.0, 300.0, "ok", 0.0)]


def _fake_smi_on_path(tmp_path: Path, monkeypatch) -> Path:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    args_file = tmp_path / "args.txt"
    smi = bindir / "nvidia-smi"
    smi.write_text(
        "#!/bin/sh\n"
        f'echo "$@" > "{args_file}"\n'
        "while true; do echo '2026/11/13 10:00:00.123, 1234, 24564, 5'; sleep 0.05; done\n")
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}:/usr/bin:/bin")
    return args_file


def test_sampler_writes_and_stops(monkeypatch, tmp_path):
    args_file = _fake_smi_on_path(tmp_path, monkeypatch)
    assert nvidia_smi_available()
    out = tmp_path / "gpu.csv"
    sampler = GpuSampler(out, interval_ms=250)
    with sampler:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not parse_gpu_csv(out.read_text()):
            time.sleep(0.05)
    assert sampler.proc.poll() is not None  # terminated
    sampler.stop()  # idempotent
    assert parse_gpu_csv(out.read_text())[0].used_mib == 1234
    args = args_file.read_text().split()
    assert args == ["--query-gpu=timestamp,memory.used,memory.total,utilization.gpu",
                    "--format=csv,noheader,nounits", "-lms", "250"]


def test_sampler_unavailable(monkeypatch, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    assert not nvidia_smi_available()
    with pytest.raises(RuntimeError, match="nvidia-smi"):
        with GpuSampler(tmp_path / "gpu.csv"):
            pass
