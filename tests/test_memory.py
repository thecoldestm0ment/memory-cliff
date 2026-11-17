import inspect
import json
import subprocess
import time
from contextlib import contextmanager
from dataclasses import fields
from pathlib import Path

import pytest
import requests

from memcliff import memory
from memcliff.config import MEMORY_CURVE_CTXS, KVSpec
from memcliff.runner import REQUEST_TIMEOUT_S, run_condition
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
    assert all(x.gpu_index is None for x in s)          # older 4-column files: no GPU number


def test_parse_gpu_csv_reads_the_gpu_number():
    # GPU_QUERY rows of a pair sampled with -i 2,3: one row per GPU per sample
    text = ("# SYNTHETIC\n2026/11/16 10:00:00.100, 2, 7000, 16384, 91\n"
            "2026/11/16 10:00:00.100, 3, 6500, 16384, [N/A]\n")
    assert parse_gpu_csv(text) == [
        GpuSample("2026/11/16 10:00:00.100", 7000, 16384, 91, 2),
        GpuSample("2026/11/16 10:00:00.100", 6500, 16384, 0, 3),
    ]
    assert memory.GPU_QUERY == ("--query-gpu=timestamp,index,memory.used,memory.total,"
                                "utilization.gpu")
    with pytest.raises(ValueError):
        parse_gpu_csv("2026/11/16 10:00:00.100, 7000, 16384\n")


def test_gpu_sample_index_is_the_last_field():
    assert [f.name for f in fields(GpuSample)][-1] == "gpu_index"
    assert GpuSample("t", 1, 2, 3).gpu_index is None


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
    assert seen == [["--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                     "--format=csv,noheader,nounits"]]


# a 4-GPU server (synthetic): GPU number -> memory.used, name
SMI_USED = "# comment\n0, 1000\n1, 2000\n2, 4000\n3, 8000\n"
SMI_NAMES = ("0, Tesla V100-SXM2-16GB\n1, Tesla V100-SXM2-16GB\n2, Tesla V100-SXM2-16GB\n"
             "3, Tesla V100-SXM2-16GB\n")


def _fake_smi(monkeypatch, apps: str = "nvidia_smi_apps_uuid.csv") -> list:
    """nvidia-smi on a 4-GPU server; returns the list of argument lists it was called with."""
    outputs = {"--query-gpu=index,uuid": FIXTURES.joinpath("nvidia_smi_gpus_uuid.csv").read_text(),
               "--query-gpu=index,memory.used": SMI_USED,
               "--query-gpu=index,name": SMI_NAMES,
               memory.APPS_QUERY: FIXTURES.joinpath(apps).read_text()}
    seen = []

    def fake(args):
        seen.append(args)
        return outputs[args[0]]
    monkeypatch.setattr(memory, "_run_smi", fake)
    monkeypatch.setattr(memory, "nvidia_smi_available", lambda: True)
    return seen


def test_used_mib_reads_gpu0(monkeypatch):
    seen = _fake_smi(monkeypatch)
    assert memory._used_mib() == 1000
    assert seen == [["--query-gpu=index,memory.used", "--format=csv,noheader,nounits"]]


def test_used_mib_sums_selected(monkeypatch):   # fixture rows: "0, 1000" "1, 2000" "2, 4000" "3, 8000"
    _fake_smi(monkeypatch)
    assert memory._used_mib((0, 1)) == 3000 and memory._used_mib((3,)) == 8000
    assert memory._used_mib((2, 3)) == 12000


def test_used_mib_of_an_unlisted_gpu_fails(monkeypatch):
    _fake_smi(monkeypatch)
    with pytest.raises(RuntimeError, match="GPU 4"):
        memory._used_mib((3, 4))


def test_gpu_uuid_map_and_visible_gpus(monkeypatch):
    _fake_smi(monkeypatch)
    uuids = memory.gpu_uuid_map()
    assert sorted(uuids.values()) == [0, 1, 2, 3]
    assert uuids["GPU-6b1c3f0e-2a4d-4c55-9e10-7f00000000a3"] == 3
    assert memory.visible_gpus() == [0, 1, 2, 3]


def test_gpu_names_of_selected_gpus(monkeypatch):
    seen = _fake_smi(monkeypatch)
    assert memory.gpu_names((2, 3)) == ["Tesla V100-SXM2-16GB"] * 2
    assert seen == [["--query-gpu=index,name", "--format=csv,noheader,nounits"]]
    assert memory.gpu_names(()) == [] and len(seen) == 1     # nothing selected: no call
    with pytest.raises(ValueError, match="GPU 7"):
        memory.gpu_names((0, 7))


def test_gpu_names_without_nvidia_smi_is_empty(monkeypatch):
    monkeypatch.setattr(memory, "nvidia_smi_available", lambda: False)
    monkeypatch.setattr(memory, "_run_smi", lambda args: pytest.fail("no nvidia-smi to call"))
    assert memory.gpu_names((0, 1)) == []


UUID_0 = "GPU-6b1c3f0e-2a4d-4c55-9e10-7f00000000a0"   # tests/fixtures/nvidia_smi_gpus_uuid.csv
UUID_2 = "GPU-6b1c3f0e-2a4d-4c55-9e10-7f00000000a2"


def test_gpu_uuids_in_selected_order(monkeypatch):        # fixture nvidia_smi_gpus_uuid.csv
    seen = _fake_smi(monkeypatch)
    assert memory.gpu_uuids((2, 0)) == [UUID_2, UUID_0]
    assert seen == [["--query-gpu=index,uuid", "--format=csv,noheader,nounits"]]
    assert memory.gpu_uuids(()) == [] and len(seen) == 1     # nothing selected: no call
    with pytest.raises(ValueError, match="GPU 7"):
        memory.gpu_uuids((0, 7))


def test_gpu_uuids_without_nvidia_smi_is_empty(monkeypatch):
    monkeypatch.setattr(memory, "nvidia_smi_available", lambda: False)
    monkeypatch.setattr(memory, "_run_smi", lambda args: pytest.fail("no nvidia-smi to call"))
    assert memory.gpu_uuids((0, 1)) == []


def test_gpu_peaks_per_gpu():
    # a 200 ms sampler on a pair: rows of GPU 0 and 1 interleaved, one row per GPU per sample
    samples = parse_gpu_csv("# SYNTHETIC\n"
                            "2026/11/20 10:00:00.000, 0, 900, 16384, 0\n"
                            "2026/11/20 10:00:00.000, 1, 800, 16384, 0\n"
                            "2026/11/20 10:00:00.200, 0, 9100, 16384, 40\n"
                            "2026/11/20 10:00:00.200, 1, 15100, 16384, 90\n"
                            "2026/11/20 10:00:00.400, 0, 12200, 16384, 99\n"
                            "2026/11/20 10:00:00.400, 1, 14000, 16384, 99\n"
                            "2026/11/20 10:00:00.600, 7000, 32768, 5\n")   # no GPU number: ignored
    assert memory.gpu_peaks(samples) == {0: (900, 12200, 16384), 1: (800, 15100, 16384)}
    assert memory.gpu_peaks([]) == {}


def test_read_gpu_csv_counts_cut_off_rows(tmp_path):
    # nvidia-smi stopped mid-write (GpuSampler.stop): the last row is cut off
    good = ("# SYNTHETIC\n"
            "2026/11/20 10:00:00.000, 0, 900, 16384, 0\n"
            "2026/11/20 10:00:00.000, 1, 800, 16384, 0\n")
    for cut in ("2026/11/20 10:00:00.200, 0, 91",            # fewer fields: does not parse
                "2026/11/20 10:00:00.200, 0, 9100, 163",     # parses as an old row without GPU
                "2026/11/20 10:0"):
        path = tmp_path / "gpu.csv"
        path.write_text(good + cut)
        samples, bad = memory.read_gpu_csv(path)
        assert bad == 1 and [(s.gpu_index, s.used_mib) for s in samples] == [(0, 900), (1, 800)]
    with pytest.raises(ValueError):
        parse_gpu_csv(good + "2026/11/20 10:00:00.200, 0, 91")      # parse_gpu_csv stays strict
    # a file written before the GPU number column still reads, without bad rows
    old = tmp_path / "old.csv"
    old.write_text(FIXTURES.joinpath("nvidia_smi_gpu.csv").read_text())
    samples, bad = memory.read_gpu_csv(old)
    assert bad == 0 and len(samples) == 3 and {s.gpu_index for s in samples} == {None}


def test_other_processes_filtered_by_selected_gpus(monkeypatch):
    # apps fixture: one foreign process on GPU uuid of index 3
    _fake_smi(monkeypatch)
    assert memory.other_gpu_processes(set(), indices=(0, 1)) == []
    assert len(memory.other_gpu_processes(set(), indices=(2, 3))) == 1
    assert memory.other_gpu_processes(set(), indices=(3,)) == [
        (8811, "/home/other/venv/bin/python", 9000)]
    assert len(memory.other_gpu_processes(set())) == 1          # no selection: every GPU


def test_other_processes_on_an_unlisted_gpu_are_kept(monkeypatch, tmp_path):
    # a uuid nvidia-smi does not list cannot be placed on another GPU: it is not ruled out
    apps = tmp_path / "apps.csv"
    apps.write_text("GPU-ffffffff-0000-0000-0000-000000000000, 77, ghost, 10\n")
    seen = _fake_smi(monkeypatch)
    monkeypatch.setattr(memory, "_run_smi_apps", lambda: apps.read_text())
    assert memory.other_gpu_processes(set(), indices=(0, 1)) == [(77, "ghost", 10)]
    assert seen == [["--query-gpu=index,uuid", "--format=csv,noheader,nounits"]]


def test_other_processes_on_two_gpus_are_one_entry(monkeypatch, tmp_path):
    # e.g. another user's llama-server split over GPUs 2 and 3: one process, memory summed
    apps = tmp_path / "apps.csv"
    apps.write_text("GPU-6b1c3f0e-2a4d-4c55-9e10-7f00000000a2, 900, llama-server, 7000\n"
                    "GPU-6b1c3f0e-2a4d-4c55-9e10-7f00000000a3, 900, llama-server, 6500\n")
    _fake_smi(monkeypatch)
    monkeypatch.setattr(memory, "_run_smi_apps", lambda: apps.read_text())
    assert memory.other_gpu_processes(set(), indices=(2, 3)) == [(900, "llama-server", 13500)]
    assert memory.other_gpu_processes(set(), indices=(3,)) == [(900, "llama-server", 6500)]


def _startup_log(ctx: int, k: str, v: str) -> str:
    kv_mib = ctx / 8
    return (f"I llama_kv_cache: size = {kv_mib:.2f} MiB ({ctx} cells,  24 layers,  1/1 seqs), "
            f"K ({k}): {kv_mib / 2:.2f} MiB, V ({v}): {kv_mib / 2:.2f} MiB\n"
            "I sched_reserve:      CUDA0 compute buffer size =   300.00 MiB\n")


FALLBACK_LINE = "W ggml_cuda: unsupported K/V types, converting K and V to f16 instead (slow)\n"


def _fake_server_class(fail: dict[int, BaseException] | None = None, seen: list | None = None,
                       log_types: tuple[str, str] | None = None, after_warmup: str = "",
                       post_error: BaseException | None = None, startup_extra: str = ""):
    """Fake LlamaServer. `FakeServer.post` is the matching fake warm-up request: it appends
    `after_warmup` to the most recently started server's log (or raises `post_error`).
    `startup_extra` is appended to every startup log; `dead` makes `exited()` true."""
    fail = fail or {}

    class FakeServer:
        last = None
        posts: list = []
        envs: list = []

        def __init__(self, cmd, log_path, port, kill_after_s=5.0, env=None):
            self.ctx = int(cmd[cmd.index("-c") + 1])
            self.k, self.v = cmd[cmd.index("-ctk") + 1], cmd[cmd.index("-ctv") + 1]
            self.log = ""
            self.dead = False
            FakeServer.envs.append(env)
            if seen is not None:
                seen.append((cmd, Path(log_path), port))

        def start(self, timeout_s=600):
            if self.ctx in fail:
                raise fail[self.ctx]
            self.log = _startup_log(self.ctx, *(log_types or (self.k, self.v))) + startup_extra
            FakeServer.last = self
            return parse_server_log(self.log)

        def read_log(self):
            return self.log

        def exited(self):
            return self.dead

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
    FakeServer.envs = []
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
        def __init__(self, cmd, log_path, port, env=None): self.ctx = int(cmd[cmd.index("-c") + 1])
        def start(self, timeout_s=600):
            if self.ctx == 131072: raise ServerOOM("out of memory")
            return LogInfo("f16", "f16", self.ctx / 8, 300.0, 1, False)
        def read_log(self): return _startup_log(self.ctx, "f16", "f16")
        def stop(self): pass
    monkeypatch.setattr(memory, "LlamaServer", FakeServer)
    monkeypatch.setattr(memory, "_used_mib", lambda indices=(0,): 1000)
    pts = measure_memory_curve(Path("bin"), "C1", Path("m.gguf"), (KVSpec("f16", "f16"),), (65536, 131072),
                               tmp_path / "mem.jsonl", feats=NO_FEATS, post=_ok_post, sleep=NO_SLEEP)
    assert [(p.ctx, p.status) for p in pts] == [(65536, "ok"), (131072, "oom")]


def test_memory_curve_records_values_and_jsonl(monkeypatch, tmp_path):
    seen = []
    server_cls = _fake_server_class(fail={131072: ServerOOM("oom")}, seen=seen)
    monkeypatch.setattr(memory, "LlamaServer", server_cls)
    # idle, three loaded readings (max is taken), idle (oom → no loaded reads)
    readings = iter([1000, 4800, 5000, 4900, 1100, 9999])
    monkeypatch.setattr(memory, "_used_mib", lambda indices=(0,): next(readings))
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
    no_long = {"peak_mib": None, "long_status": None, "long_tokens": None, "long_seconds": None}
    assert lines == [
        {"combo_id": "C2", "kv": "q8_0-q4_0", "ctx": 65536, "idle_mib": 1000, "loaded_mib": 5000,
         "kv_mib": 8192.0, "compute_mib": 300.0, "status": "ok", "host_compute_mib": 0.0,
         "shared_gpu": None, **no_long},
        {"combo_id": "C2", "kv": "q8_0-q4_0", "ctx": 131072, "idle_mib": 1100, "loaded_mib": 1100,
         "kv_mib": 0.0, "compute_mib": 0.0, "status": "oom", "host_compute_mib": 0.0,
         "shared_gpu": None, **no_long},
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
    monkeypatch.setattr(memory, "_used_mib", lambda indices=(0,): 700)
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
    monkeypatch.setattr(memory, "_used_mib", lambda indices=(0,): 1)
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
    monkeypatch.setattr(memory, "_used_mib", lambda indices=(0,): next(it))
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
    monkeypatch.setattr(memory, "_used_mib", lambda indices=(0,): 1000)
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
    assert (p.peak_mib, p.long_status, p.long_tokens, p.long_seconds) == (None, None, None, None)
    # the long-request fields come last, so files written before them still load
    assert [f.name for f in fields(MemPoint)][-5:] == [
        "shared_gpu", "peak_mib", "long_status", "long_tokens", "long_seconds"]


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

    def no_smi(indices=(0,)):
        raise AssertionError("nvidia-smi must not be read")

    monkeypatch.setattr(memory, "_used_mib", no_smi)
    pts = measure_memory_curve(Path("bin"), "C1", Path("m.gguf"), (KVSpec("f16", "f16"),), (4096,),
                               tmp_path / "mem.jsonl", feats=NO_FEATS, post=server_cls.post,
                               sleep=NO_SLEEP, used_mib=lambda: 0)
    assert pts == [MemPoint("C1", "f16-f16", 4096, 0, 0, 512.0, 300.0, "ok", 0.0)]


def test_memory_curve_on_one_selected_gpu(monkeypatch, tmp_path):
    # design 12-A: the curve is measured on one GPU; the server sees only it, memory is its own
    seen = []
    server_cls = _fake_server_class(seen=seen)
    monkeypatch.setattr(memory, "LlamaServer", server_cls)
    reads = []
    monkeypatch.setattr(memory, "_used_mib", lambda indices=(0,): reads.append(tuple(indices)) or 900)
    pts = measure_memory_curve(Path("bin"), "C1", Path("m.gguf"), (KVSpec("f16", "f16"),),
                               (4096, 16384), tmp_path / "mem.jsonl", feats=NO_FEATS,
                               post=server_cls.post, sleep=NO_SLEEP, gpus=(2,))
    assert [p.status for p in pts] == ["ok", "ok"]
    assert [env["CUDA_VISIBLE_DEVICES"] for env in server_cls.envs] == ["2", "2"]
    assert {env["CUDA_DEVICE_ORDER"] for env in server_cls.envs} == {"PCI_BUS_ID"}
    assert set(reads) == {(2,)} and len(reads) == 2 * (1 + 3)   # idle + three loaded readings
    assert all("-sm" not in cmd and "-ts" not in cmd for cmd, _, _ in seen)


def test_memory_curve_default_is_gpu_0(monkeypatch, tmp_path):
    server_cls = _fake_server_class()
    monkeypatch.setattr(memory, "LlamaServer", server_cls)
    reads = []
    monkeypatch.setattr(memory, "_used_mib", lambda indices=(0,): reads.append(tuple(indices)) or 1)
    measure_memory_curve(Path("bin"), "C1", Path("m.gguf"), (KVSpec("f16", "f16"),), (4096,),
                         tmp_path / "mem.jsonl", feats=NO_FEATS, post=server_cls.post,
                         sleep=NO_SLEEP)
    assert set(reads) == {(0,)} and server_cls.envs[0]["CUDA_VISIBLE_DEVICES"] == "0"


def test_memory_curve_passes_the_gpu_uuid_to_the_server(monkeypatch, tmp_path):
    server_cls = _fake_server_class()
    monkeypatch.setattr(memory, "LlamaServer", server_cls)
    reads = []
    monkeypatch.setattr(memory, "_used_mib", lambda indices=(0,): reads.append(tuple(indices)) or 1)
    measure_memory_curve(Path("bin"), "C1", Path("m.gguf"), (KVSpec("f16", "f16"),), (4096,),
                         tmp_path / "mem.jsonl", feats=NO_FEATS, post=server_cls.post,
                         sleep=NO_SLEEP, gpus=(2,), uuids=(UUID_2,))
    assert server_cls.envs[0]["CUDA_VISIBLE_DEVICES"] == UUID_2
    assert set(reads) == {(2,)}                 # memory is still read by the nvidia-smi number


def test_memory_curve_server_env_has_no_llama_arg_variables(monkeypatch, tmp_path):
    monkeypatch.setenv("LLAMA_ARG_CTX_SIZE", "512")
    server_cls = _fake_server_class()
    monkeypatch.setattr(memory, "LlamaServer", server_cls)
    _curve(monkeypatch, tmp_path, server_cls)
    assert "LLAMA_ARG_CTX_SIZE" not in server_cls.envs[0]


# ---------------------------------------------------------------- the long request (design 12-B)
F16 = KVSpec("f16", "f16")
LONG = {4096: ("long prompt of 2048 tokens", 2049)}      # ctx -> (prompt, prompt_tokens)
OOM_TEXT = ("ggml_backend_cuda_buffer_type_alloc_buffer: allocating 2048.00 MiB on device 0: "
            "cudaMalloc failed: out of memory\n")


class _JsonResponse:
    def __init__(self, body, status: int = 200):
        self.body, self.status = body, status

    def raise_for_status(self):
        if self.status >= 400:
            raise requests.HTTPError(f"{self.status} Server Error")

    def json(self):
        return self.body


def _answer(tokens: int = 2049):
    """The long request is answered: not truncated, `tokens` prompt tokens evaluated."""
    return lambda server, body: _JsonResponse({"content": "x", "truncated": False,
                                               "tokens_evaluated": tokens})


def _fail(log: str = "", dies: bool = False, status: int | None = None):
    """The long request fails: `log` is appended to the server log and the server exits if
    `dies`; then an HTTP `status` answer, or without one a connection error."""
    def answer(server, body):
        server.log += log
        server.dead = dies
        if status is not None:
            return _JsonResponse({"error": {"code": status}}, status)
        raise requests.ConnectionError("connection reset by peer")
    return answer


def _row(gpu: int, used: int, second: int = 0) -> str:
    return f"2026/11/20 10:00:{second:02d}.000, {gpu}, {used}, 16384, 90\n"


def _long_curve(monkeypatch, tmp_path, answer, rows: str = "", server_cls=None,
                readings=(1000, 3000, 3000, 3000, 5200), ctxs=(4096,), kvs=(F16,),
                long_prompts=LONG):
    """measure_memory_curve with the long requests of `long_prompts`: `answer(server, body)`
    answers each one (a warm-up gets 200); the sampler writes `rows` to its file when it
    starts. Returns (points, every request as (url, body, timeout), the order of events)."""
    server_cls = server_cls or _fake_server_class()
    monkeypatch.setattr(memory, "LlamaServer", server_cls)
    events, posts = [], []
    it = iter(readings)

    def read(indices=(0,)):
        events.append("read")
        return next(it)

    monkeypatch.setattr(memory, "_used_mib", read)

    def post(url, json, timeout):
        posts.append((url, json, timeout))
        if json["prompt"] == "Hello":
            events.append("warm-up")
            return _JsonResponse({})
        events.append("long")
        return answer(server_cls.last, json)

    @contextmanager
    def sampler(path):
        events.append(("sampler on", path))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rows)
        try:
            yield
        finally:
            events.append("sampler off")

    pts = measure_memory_curve(Path("bin"), "C1", Path("m.gguf"), kvs, ctxs,
                               tmp_path / "mem.jsonl", feats=NO_FEATS, log_dir=tmp_path / "logs",
                               post=post, sleep=NO_SLEEP, long_prompts=long_prompts,
                               sampler=sampler)
    return pts, posts, events


def test_memory_curve_ctxs_are_the_ladder():
    # the experiment's server sizes: each document length + CTX_HEADROOM
    assert MEMORY_CURVE_CTXS == (4096, 6144, 10240, 18432, 34816, 67584, 100352, 131072)


def test_long_request_records_peak(monkeypatch, tmp_path):
    # GPU 1 is not the curve GPU; the last row was cut off when the sampler stopped
    rows = (_row(0, 5000, 1) + _row(1, 9999, 1) + _row(0, 7200, 2) + _row(0, 6100, 3)
            + "2026/11/20 10:00:04.000, 0, 91")
    pts, posts, events = _long_curve(monkeypatch, tmp_path, _answer(), rows)
    (p,) = pts
    assert (p.status, p.loaded_mib, p.peak_mib, p.long_status, p.long_tokens) == (
        "ok", 3000, 7200, "ok", 2049)
    assert isinstance(p.long_seconds, float) and p.long_seconds >= 0
    assert posts[1] == ("http://127.0.0.1:8090/completion",
                        {"prompt": "long prompt of 2048 tokens", "n_predict": 8,
                         "temperature": 0.0, "cache_prompt": False}, REQUEST_TIMEOUT_S)
    # one timeout for a trial and for the long request
    assert inspect.signature(run_condition).parameters["timeout_s"].default == REQUEST_TIMEOUT_S
    csv = tmp_path / "logs" / "C1_f16-f16_4096.gpu.csv"
    # after the three loaded readings: sampler on, the request, sampler off, one reading
    assert events == ["read", "warm-up", "read", "read", "read", ("sampler on", csv), "long",
                      "sampler off", "read"]
    line = json.loads((tmp_path / "mem.jsonl").read_text())
    assert {k: line[k] for k in ("peak_mib", "long_status", "long_tokens")} == {
        "peak_mib": 7200, "long_status": "ok", "long_tokens": 2049}


def test_long_request_peak_without_sampler_rows_is_the_reading_after(monkeypatch, tmp_path):
    # no usable row of the curve GPU: the reading right after the request is the peak
    pts, _, _ = _long_curve(monkeypatch, tmp_path, _answer(), _row(1, 9999) + "garbage\n")
    assert (pts[0].peak_mib, pts[0].long_status) == (5200, "ok")
    # a reading after the request above every sampled row is the peak too (another curve: the
    # same file would resume, keeping the point above)
    pts, _, _ = _long_curve(monkeypatch, tmp_path / "b", _answer(), _row(0, 5000),
                            readings=(1000, 3000, 3000, 3000, 5600))
    assert pts[0].peak_mib == 5600


def test_long_request_oom_marks_point(monkeypatch, tmp_path):
    # the server starts, but runs out of memory while it processes the document
    def crash(server, body):
        server.log += "CUDA error: out of memory\n  current device: 0\n"
        raise requests.ConnectionError("connection reset by peer")

    pts, _, _ = _long_curve(monkeypatch, tmp_path, crash, _row(0, 15900) + _row(0, 16200, 1))
    (p,) = pts
    assert (p.status, p.long_status, p.peak_mib, p.long_tokens) == ("ok", "oom", 16200, None)
    assert (p.loaded_mib, p.kv_mib) == (3000, 512.0)          # the start-up values are kept
    assert isinstance(p.long_seconds, float)


SLOT_LINE = "slot update_slots: id  0 | task 1 | prompt processing progress, n_past = 2048\n"


@pytest.mark.parametrize("answer, startup, expected", [
    # the process is gone and nothing explains it (the logger can lose the last lines)
    (_fail(dies=True), "", "oom"),
    (_fail(SLOT_LINE, dies=True), "", "oom"),
    (_fail("CUDA error: out of memory\n", dies=True), "", "oom"),
    (_fail(OOM_TEXT, status=500), "", "oom"),       # still running, answered 500
    # died of a CUDA error that is not out of memory
    (_fail("CUDA error: an illegal memory access was encountered\n  current device: 0\n",
           dies=True), "", "error"),
    (_fail(SLOT_LINE + "CUDA error: invalid configuration argument\n", dies=True), "", "error"),
    (_fail(status=500), "", "error"),               # 500 without a memory message
    (_fail(), "", "error"),                         # no answer (e.g. timeout), still running
    # a memory warning logged at start-up does not make a later failure an out of memory
    (_fail(), "W failed to allocate 512.00 MiB of pinned memory\n", "error"),
], ids=["died", "died-progress-only", "died-oom", "oom-500", "died-illegal-access",
        "died-invalid-configuration", "500", "no-answer", "startup-warning"])
def test_long_request_failures(monkeypatch, tmp_path, answer, startup, expected):
    server_cls = _fake_server_class(startup_extra=startup)
    pts, _, _ = _long_curve(monkeypatch, tmp_path, answer, server_cls=server_cls)
    assert (pts[0].status, pts[0].long_status, pts[0].long_tokens) == ("ok", expected, None)


@pytest.mark.parametrize("body, expected", [
    ({"truncated": True, "tokens_evaluated": 2049}, "error"),
    # tokens_evaluated is checked as for a trial: within ±TOKEN_TOLERANCE (2)
    ({"truncated": False, "tokens_evaluated": 2049 + 3}, "error"),
    ({"truncated": False, "tokens_evaluated": 2049 - 3}, "error"),
    ({"truncated": False, "tokens_evaluated": 2049 + 2}, "ok"),
    ({"truncated": False, "tokens_evaluated": 2049 - 2}, "ok"),
    ({"truncated": False}, "error"),                                  # no token count
    (["not", "an", "object"], "error"),
])
def test_long_request_truncated_is_error(monkeypatch, tmp_path, body, expected):
    pts, _, _ = _long_curve(monkeypatch, tmp_path, lambda server, b: _JsonResponse(body),
                            _row(0, 6000))
    assert (pts[0].status, pts[0].long_status, pts[0].peak_mib) == ("ok", expected, 6000)


def test_long_request_kv_recheck(monkeypatch, tmp_path):
    # the FlashAttention fallback warning first logged while the long document is processed
    def answer(server, body):
        server.log += FALLBACK_LINE
        return _answer()(server, body)

    pts, _, _ = _long_curve(monkeypatch, tmp_path, answer, _row(0, 6000))
    assert (pts[0].status, pts[0].long_status, pts[0].peak_mib) == ("ok", "kv_mismatch", 6000)


def test_no_long_request_when_load_failed(monkeypatch, tmp_path):
    # out of memory at start (6144); no prompt for 10240
    server_cls = _fake_server_class(fail={6144: ServerOOM("out of memory")})
    long_prompts = {4096: ("p4096", 2049), 6144: ("p6144", 4097)}
    pts, posts, _ = _long_curve(monkeypatch, tmp_path, _answer(), server_cls=server_cls,
                                ctxs=(4096, 6144, 10240), long_prompts=long_prompts,
                                readings=(1000, 3000, 3000, 3000, 5200,     # 4096 + long request
                                          1000,                             # 6144: idle only
                                          1000, 3000, 3000, 3000))          # 10240: no request
    assert [(p.ctx, p.status, p.long_status, p.peak_mib) for p in pts] == [
        (4096, "ok", "ok", 5200), (6144, "oom", None, None), (10240, "ok", None, None)]
    assert [body["prompt"] for _, body, _ in posts] == ["Hello", "p4096", "Hello"]
    # K/V types differ at start: no long request either
    pts, posts, _ = _long_curve(monkeypatch, tmp_path, _answer(),
                                server_cls=_fake_server_class(log_types=("f16", "f16")),
                                kvs=(KVSpec("q4_0", "q4_0"),), readings=(1000, 3000, 3000, 3000))
    assert (pts[0].status, pts[0].long_status) == ("kv_mismatch", None)
    assert [body["prompt"] for _, body, _ in posts] == ["Hello"]


def test_long_request_default_sampler(monkeypatch, tmp_path):
    made = []

    class Sampler:      # GpuSampler: rows of GPU 2 only
        def __init__(self, out_csv, interval_ms=1000, kill_after_s=5.0, gpus=()):
            made.append((Path(out_csv), interval_ms, tuple(gpus)))
            self.out_csv = Path(out_csv)

        def __enter__(self):
            self.out_csv.parent.mkdir(parents=True, exist_ok=True)
            self.out_csv.write_text(_row(2, 8000))
            return self

        def __exit__(self, *exc):
            pass

    monkeypatch.setattr(memory, "GpuSampler", Sampler)
    monkeypatch.setattr(memory, "LlamaServer", _fake_server_class())
    reads = []
    monkeypatch.setattr(memory, "_used_mib",
                        lambda indices=(0,): reads.append(tuple(indices)) or 1000)
    args = (Path("bin"), "C1", Path("m.gguf"), (F16,), (4096,))
    common = dict(feats=NO_FEATS, log_dir=tmp_path / "logs", sleep=NO_SLEEP, long_prompts=LONG,
                  post=lambda url, json, timeout: _answer()(None, json))
    (p,) = measure_memory_curve(*args, tmp_path / "a.jsonl", gpus=(2,), **common)
    csv = tmp_path / "logs" / "C1_f16-f16_4096.gpu.csv"
    assert made == [(csv, 200, (2,))]            # the curve GPU every PEAK_SAMPLE_MS
    assert (p.peak_mib, p.long_status) == (8000, "ok") and set(reads) == {(2,)}
    # no NVIDIA GPU (used_mib given: home sanity run): nothing sampled, and the file left by
    # the earlier request is not read as this one's
    (p,) = measure_memory_curve(*args, tmp_path / "b.jsonl", gpus=(2,), used_mib=lambda: 0,
                                **common)
    assert len(made) == 1 and (p.peak_mib, p.long_status) == (0, "ok")
    with pytest.raises(ValueError, match="one GPU"):
        measure_memory_curve(*args, tmp_path / "c.jsonl", gpus=(0, 1), **common)


def _fake_smi_on_path(tmp_path: Path, monkeypatch) -> Path:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    args_file = tmp_path / "args.txt"
    smi = bindir / "nvidia-smi"
    smi.write_text(
        "#!/bin/sh\n"
        f'echo "$@" > "{args_file}"\n'
        "while true; do echo '2026/11/13 10:00:00.123, 0, 1234, 24564, 5'; sleep 0.05; done\n")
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
    assert parse_gpu_csv(out.read_text())[0].gpu_index == 0
    args = args_file.read_text().split()
    assert args == ["--query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu",
                    "--format=csv,noheader,nounits", "-lms", "250"]


def test_sampler_selects_gpus(tmp_path):
    assert "-i" in GpuSampler(tmp_path/"g.csv", gpus=(2, 3)).command()
    cmd = GpuSampler(tmp_path / "g.csv", gpus=(2, 3)).command()
    assert cmd[cmd.index("-i") + 1] == "2,3"
    assert "-i" not in GpuSampler(tmp_path / "g.csv").command()     # no selection: every GPU


def test_sampler_passes_the_selection_to_nvidia_smi(monkeypatch, tmp_path):
    args_file = _fake_smi_on_path(tmp_path, monkeypatch)
    out = tmp_path / "gpu.csv"
    with GpuSampler(out, interval_ms=250, gpus=(2, 3)):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not parse_gpu_csv(out.read_text()):
            time.sleep(0.05)
    args = args_file.read_text().split()
    assert args[args.index("-i") + 1] == "2,3"


def test_sampler_unavailable(monkeypatch, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    assert not nvidia_smi_available()
    with pytest.raises(RuntimeError, match="nvidia-smi"):
        with GpuSampler(tmp_path / "gpu.csv"):
            pass


# --- reading failures and resuming (Task 20) -------------------------------------------

def test_memory_curve_gpu_read_failure_retries_then_marks_the_point(monkeypatch, tmp_path):
    # one failed or hung nvidia-smi read must not end the whole curve: it is retried 3 times,
    # 1 s apart; still failing, the point is recorded as "error" and the next point is measured
    server_cls = _fake_server_class()
    monkeypatch.setattr(memory, "LlamaServer", server_cls)
    hung = subprocess.TimeoutExpired("nvidia-smi", 30)
    reads = iter([hung] * 4                                           # 4096: idle, 1 + 3 retries
                 + [subprocess.CalledProcessError(9, "nvidia-smi"), 1000, 2000, 2000, 2000]
                 + [1000] + [OSError("nvidia-smi: driver not loaded")] * 4)   # 32768: loaded

    def read(indices=(0,)):
        value = next(reads)
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(memory, "_used_mib", read)
    sleeps, notes = [], []
    out = tmp_path / "mem.jsonl"
    pts = measure_memory_curve(Path("bin"), "C1", Path("m.gguf"), (F16,), (4096, 16384, 32768),
                               out, feats=NO_FEATS, post=server_cls.post, sleep=sleeps.append,
                               on_error=notes.append)
    assert [(p.ctx, p.status, p.idle_mib, p.loaded_mib) for p in pts] == [
        (4096, "error", None, None), (16384, "ok", 1000, 2000), (32768, "error", 1000, 1000)]
    assert sleeps == [1.0, 1.0, 1.0,  1.0, 0.5, 0.5,  1.0, 1.0, 1.0]
    assert len(server_cls.posts) == 2               # no server for 4096: its idle reading failed
    assert len(notes) == 2 and "ctx 4096" in notes[0] and "timed out" in notes[0]
    assert "ctx 32768" in notes[1] and "driver not loaded" in notes[1]
    assert all("3 retries" in n and "again" in n for n in notes)
    assert [json.loads(x)["status"] for x in out.read_text().splitlines()] == [
        "error", "ok", "error"]


def test_memory_curve_resume_skips_recorded_points(monkeypatch, tmp_path):
    # the same --run-id again: points recorded "ok" or "oom" are kept, an "error" point is
    # measured again (its earlier server log kept), a line cut off by the interruption dropped
    out, logs = tmp_path / "mem.jsonl", tmp_path / "logs"
    ctxs = (4096, 16384, 32768)
    first = _fake_server_class(fail={16384: ServerOOM("oom"), 32768: ServerStartError("boom")})
    monkeypatch.setattr(memory, "LlamaServer", first)
    monkeypatch.setattr(memory, "_used_mib", lambda indices=(0,): 1000)
    common = dict(feats=NO_FEATS, log_dir=logs, sleep=NO_SLEEP)
    args = (Path("bin"), "C1", Path("m.gguf"), (F16,), ctxs, out)
    pts = measure_memory_curve(*args, post=first.post, **common)
    assert [p.status for p in pts] == ["ok", "oom", "error"]
    logs.mkdir()
    (logs / "C1_f16-f16_32768.log").write_text("the failed start\n")   # LlamaServer writes it
    with open(out, "a") as f:
        f.write('{"combo_id": "C1", "kv": "f16-f16", "ctx": 65')          # cut off
    seen = []
    again = _fake_server_class(seen=seen)
    monkeypatch.setattr(memory, "LlamaServer", again)
    pts = measure_memory_curve(*args, post=again.post, **common)
    assert [(p.ctx, p.status) for p in pts] == [(4096, "ok"), (16384, "oom"), (32768, "ok")]
    assert [(c[c.index("-c") + 1], log.name) for c, log, _ in seen] == [
        ("32768", "C1_f16-f16_32768.1.log")]
    assert (logs / "C1_f16-f16_32768.log").read_text() == "the failed start\n"
    assert [(p["ctx"], p["status"]) for p in map(json.loads, out.read_text().splitlines())] == [
        (4096, "ok"), (16384, "oom"), (32768, "error"), (32768, "ok")]
    # complete: nothing is started again
    seen.clear()
    pts = measure_memory_curve(*args, post=again.post, **common)
    assert seen == [] and [p.status for p in pts] == ["ok", "oom", "ok"]


def test_memory_curve_resume_repeats_a_long_request_that_failed(monkeypatch, tmp_path):
    # status "ok" but the long request ended in "error" (e.g. no answer in time): not settled
    pts, _, _ = _long_curve(monkeypatch, tmp_path, _fail(status=500))
    assert (pts[0].status, pts[0].long_status) == ("ok", "error")
    pts, posts, events = _long_curve(monkeypatch, tmp_path, _answer())
    assert (pts[0].status, pts[0].long_status) == ("ok", "ok") and len(posts) == 2
    assert ("sampler on", tmp_path / "logs" / "C1_f16-f16_4096.1.gpu.csv") in events
    pts, posts, _ = _long_curve(monkeypatch, tmp_path, _answer())
    assert posts == [] and (pts[0].status, pts[0].long_status) == ("ok", "ok")
