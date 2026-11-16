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
                       post_error: BaseException | None = None):
    """Fake LlamaServer. `FakeServer.post` is the matching fake warm-up request: it appends
    `after_warmup` to the most recently started server's log (or raises `post_error`)."""
    fail = fail or {}

    class FakeServer:
        last = None
        posts: list = []
        envs: list = []

        def __init__(self, cmd, log_path, port, kill_after_s=5.0, env=None):
            self.ctx = int(cmd[cmd.index("-c") + 1])
            self.k, self.v = cmd[cmd.index("-ctk") + 1], cmd[cmd.index("-ctv") + 1]
            self.log = ""
            FakeServer.envs.append(env)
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
