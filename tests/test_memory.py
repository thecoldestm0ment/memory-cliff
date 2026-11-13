import json
import time
from pathlib import Path

import pytest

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
from memcliff.server import LogInfo, LogParseError, ServerFeatures, ServerOOM, ServerStartError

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


def _fake_server_class(fail: dict[int, BaseException] | None = None, seen: list | None = None):
    fail = fail or {}

    class FakeServer:
        def __init__(self, cmd, log_path, port):
            self.ctx = int(cmd[cmd.index("-c") + 1])
            if seen is not None:
                seen.append((cmd, Path(log_path), port))

        def start(self, timeout_s=600):
            if self.ctx in fail:
                raise fail[self.ctx]
            return LogInfo("f16", "f16", self.ctx / 8, 300.0, 1, False)

        def stop(self):
            pass
    return FakeServer


def test_memory_curve_marks_oom(monkeypatch, tmp_path):
    class FakeServer:
        def __init__(self, cmd, log_path, port): self.ctx = int(cmd[cmd.index("-c") + 1])
        def start(self, timeout_s=600):
            if self.ctx == 131072: raise ServerOOM("out of memory")
            return LogInfo("f16", "f16", self.ctx / 8, 300.0, 1, False)
        def stop(self): pass
    monkeypatch.setattr(memory, "LlamaServer", FakeServer)
    monkeypatch.setattr(memory, "_used_mib", lambda: 1000)
    pts = measure_memory_curve(Path("bin"), "C1", Path("m.gguf"), (KVSpec("f16", "f16"),), (65536, 131072),
                               tmp_path / "mem.jsonl", feats=NO_FEATS)
    assert [(p.ctx, p.status) for p in pts] == [(65536, "ok"), (131072, "oom")]


def test_memory_curve_records_values_and_jsonl(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(memory, "LlamaServer", _fake_server_class(
        fail={131072: ServerOOM("oom")}, seen=seen))
    readings = iter([1000, 5000, 1100, 9999])  # idle, loaded, idle (oom → no loaded read)
    monkeypatch.setattr(memory, "_used_mib", lambda: next(readings))
    out = tmp_path / "sub" / "mem.jsonl"
    kv = KVSpec("q8_0", "q4_0")
    pts = measure_memory_curve(Path("bin"), "C2", Path("m.gguf"), (kv,), (65536, 131072), out,
                               feats=NO_FEATS, port=9001)
    assert pts == [
        MemPoint("C2", "q8_0-q4_0", 65536, 1000, 5000, 8192.0, 300.0, "ok"),
        MemPoint("C2", "q8_0-q4_0", 131072, 1100, 1100, 0.0, 0.0, "oom"),
    ]
    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert lines == [
        {"combo_id": "C2", "kv": "q8_0-q4_0", "ctx": 65536, "idle_mib": 1000, "loaded_mib": 5000,
         "kv_mib": 8192.0, "compute_mib": 300.0, "status": "ok"},
        {"combo_id": "C2", "kv": "q8_0-q4_0", "ctx": 131072, "idle_mib": 1100, "loaded_mib": 1100,
         "kv_mib": 0.0, "compute_mib": 0.0, "status": "oom"},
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
    monkeypatch.setattr(memory, "LlamaServer", _fake_server_class(fail={4096: exc}))
    monkeypatch.setattr(memory, "_used_mib", lambda: 700)
    pts = measure_memory_curve(Path("bin"), "C1", Path("m.gguf"),
                               (KVSpec("f16", "f16"), KVSpec("q4_0", "q4_0")), (4096, 16384),
                               tmp_path / "mem.jsonl", feats=NO_FEATS, log_dir=tmp_path / "logs")
    assert [(p.kv, p.ctx, p.status) for p in pts] == [
        ("f16-f16", 4096, "error"), ("f16-f16", 16384, "ok"),
        ("q4_0-q4_0", 4096, "error"), ("q4_0-q4_0", 16384, "ok"),
    ]
    assert pts[0].kv_mib == 0.0 and pts[0].loaded_mib == 700


def test_memory_curve_probes_only_without_feats(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(memory, "probe_features", lambda b: calls.append(b) or NO_FEATS)
    monkeypatch.setattr(memory, "LlamaServer", _fake_server_class())
    monkeypatch.setattr(memory, "_used_mib", lambda: 1)
    measure_memory_curve(Path("bin"), "C1", Path("m.gguf"), (KVSpec("f16", "f16"),), (4096,),
                         tmp_path / "a.jsonl", feats=NO_FEATS)
    assert calls == []
    measure_memory_curve(Path("bin"), "C1", Path("m.gguf"), (KVSpec("f16", "f16"),), (4096,),
                         tmp_path / "b.jsonl")
    assert calls == [Path("bin")]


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
