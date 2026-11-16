import os
import time
from pathlib import Path

import pytest

from memcliff.config import KVSpec
from memcliff.server import (
    CtxMismatch,
    KVMismatch,
    LlamaServer,
    LogInfo,
    LogParseError,
    ServerFeatures,
    ServerOOM,
    ServerStartError,
    check_ctx,
    check_kv,
    parse_help,
    parse_server_log,
    server_command,
    server_env,
)

FIXTURES = Path(__file__).parent / "fixtures"
EXPECTED_ISWA_SUM = 8192.00 + 480.00

FULL_FEATS = ServerFeatures(cache_ram_flag=True, context_shift_flag="--no-context-shift")
BIN, MODEL = Path("llama-server"), Path("m.gguf")
KV = KVSpec("f16", "f16")
FEATS = parse_help((FIXTURES / "llama_server_help.txt").read_text())


def _fake(tmp_path: Path, body: str) -> Path:
    fake = tmp_path / "fake_server.sh"
    fake.write_text("#!/bin/sh\n" + body)
    fake.chmod(0o755)
    return fake


# --- command line -----------------------------------------------------------

def test_command_has_required_flags(tmp_path):
    cmd = server_command(Path("llama-server"), Path("m.gguf"), KVSpec("q4_0", "f16"), 131072, 8080,
                         FULL_FEATS)
    s = " ".join(cmd)
    for f in ["-c 131072", "-ctk q4_0", "-ctv f16", "-fa on", "--parallel 1", "--cache-ram 0",
              "--no-context-shift", "-ngl 999", "--port 8080", "-m m.gguf"]:
        assert f in s
    assert cmd[0] == "llama-server"


def test_command_omits_unsupported_flags():
    cmd = server_command(Path("llama-server"), Path("m.gguf"), KVSpec("f16", "f16"), 4096, 8080,
                         ServerFeatures(cache_ram_flag=False, context_shift_flag=None))
    s = " ".join(cmd)
    assert "--cache-ram" not in s and "context-shift" not in s
    assert "-fit" not in s and "-lv" not in s and "--no-cache-prompt" not in s


def test_command_uses_probed_extras():
    feats = parse_help((FIXTURES / "llama_server_help.txt").read_text())
    cmd = server_command(Path("llama-server"), Path("m.gguf"), KVSpec("f16", "f16"), 4096, 8080, feats)
    s = " ".join(cmd)
    for f in ["--cache-ram 0", "--no-context-shift", "--no-cache-prompt", "-fit off", "-lv 4"]:
        assert f in s


# --- GPU selection (design 12-A) -------------------------------------------------

def test_server_command_pair_split():
    cmd = server_command(BIN, MODEL, KVSpec("f16", "f16"), 131072, 8090, FEATS, gpus=(0, 1))
    s = " ".join(cmd)
    assert "-sm layer" in s and "-ts 1,1" in s and "--main-gpu 0" in s
    # the split flags are pairs of tokens, not glued strings
    assert cmd[cmd.index("-sm") + 1] == "layer" and cmd[cmd.index("-ts") + 1] == "1,1"
    assert cmd[cmd.index("--main-gpu") + 1] == "0"


def test_server_command_split_has_one_share_per_gpu():
    cmd = server_command(BIN, MODEL, KV, 4096, 8090, FEATS, gpus=(0, 1, 2, 3))
    assert cmd[cmd.index("-ts") + 1] == "1,1,1,1"
    # --main-gpu counts within CUDA_VISIBLE_DEVICES: the first selected GPU, whatever its number
    cmd = server_command(BIN, MODEL, KV, 4096, 8091, FEATS, gpus=(2, 3))
    assert cmd[cmd.index("--main-gpu") + 1] == "0" and cmd[cmd.index("-ts") + 1] == "1,1"


def test_server_command_single_unchanged():
    assert server_command(BIN, MODEL, KV, 4096, 8090, FEATS) == server_command(BIN, MODEL, KV, 4096, 8090, FEATS, gpus=(0,))
    assert server_command(BIN, MODEL, KV, 4096, 8090, FEATS, gpus=(3,)) == server_command(
        BIN, MODEL, KV, 4096, 8090, FEATS)
    s = " ".join(server_command(BIN, MODEL, KV, 4096, 8090, FEATS))
    assert "-sm" not in s and "-ts" not in s and "--main-gpu" not in s


def test_server_env_sets_visible_devices():
    env = server_env({"LLAMA_ARG_UBATCH": "8", "PATH": "/x"}, gpus=(2, 3))
    assert env["CUDA_VISIBLE_DEVICES"] == "2,3" and env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert "LLAMA_ARG_UBATCH" not in env
    assert env["PATH"] == "/x"


def test_server_env_gpus_override_the_shell_and_none_keep_it():
    shell = {"CUDA_VISIBLE_DEVICES": "0", "CUDA_DEVICE_ORDER": "FASTEST_FIRST", "PATH": "/x"}
    assert server_env(shell, gpus=(1,))["CUDA_VISIBLE_DEVICES"] == "1"
    assert server_env(shell, gpus=(1,))["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert server_env(shell) == shell                    # no GPU selected: unchanged
    assert server_env({"PATH": "/x"}) == {"PATH": "/x"}  # nothing added either


def test_server_env_uses_uuids():
    env = server_env({}, gpus=(0, 1), uuids=("GPU-a", "GPU-b"))
    assert env["CUDA_VISIBLE_DEVICES"] == "GPU-a,GPU-b" and env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    # design 12-B: the uuids name the GPUs whatever order CUDA numbers them in
    shell = {"CUDA_VISIBLE_DEVICES": "0", "PATH": "/x"}
    assert server_env(shell, gpus=(3,), uuids=("GPU-d",))["CUDA_VISIBLE_DEVICES"] == "GPU-d"
    assert server_env(shell, gpus=(3,), uuids=())["CUDA_VISIBLE_DEVICES"] == "3"   # no uuids


def test_server_env_uuid_count_mismatch_raises():
    with pytest.raises(ValueError, match="uuid"):
        server_env({}, gpus=(0, 1), uuids=("GPU-a",))
    with pytest.raises(ValueError, match="uuid"):
        server_env({}, uuids=("GPU-a",))                 # uuids without GPU numbers


def test_server_runs_with_the_given_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("LLAMA_ARG_CTX_SIZE", "512")
    seen = tmp_path / "env.txt"
    fake = _fake(tmp_path, f'env > "{seen}"\n')
    srv = LlamaServer([str(fake)], tmp_path / "log.txt", 9999, env=server_env(gpus=(2, 3)))
    srv._launch()
    srv.proc.wait(timeout=10)
    srv.stop()
    env = dict(line.split("=", 1) for line in seen.read_text().splitlines() if "=" in line)
    assert env["CUDA_VISIBLE_DEVICES"] == "2,3" and env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert "LLAMA_ARG_CTX_SIZE" not in env


# --- --help probing -----------------------------------------------------------

def test_parse_real_help():
    feats = parse_help((FIXTURES / "llama_server_help.txt").read_text())
    assert feats.cache_ram_flag is True
    assert feats.context_shift_flag == "--no-context-shift"
    assert feats.no_cache_prompt_flag is True
    assert feats.fit_flag is True
    assert feats.verbosity_flag == "-lv"


def test_parse_help_old_version_without_flags():
    text = ("-fa,   --flash-attn [on|off|auto]       set Flash Attention use\n"
            "-c,    --ctx-size N                     size of the prompt context\n")
    feats = parse_help(text)
    assert feats == ServerFeatures(cache_ram_flag=False, context_shift_flag=None)


def test_parse_help_rejects_boolean_fa():
    with pytest.raises(ValueError):
        parse_help("-fa,   --flash-attn                     enable Flash Attention (default: disabled)\n")


# --- log parsing ----------------------------------------------------------------

def test_parse_real_cpu_log():
    info = parse_server_log((FIXTURES / "server_log_llama_cpu.txt").read_text())
    assert info.k_type == "f16" and info.v_type == "f16" and info.kv_mib > 0 and not info.fallback_warning
    assert info.kv_mib == pytest.approx(48.00)
    # "CPU compute buffer" is a host buffer: no device (GPU) compute buffer in a CPU build
    assert info.compute_mib == 0.0
    assert info.host_compute_mib == pytest.approx(41.27)
    assert info.n_kv_caches == 1
    assert (info.n_ctx, info.n_ctx_seq, info.n_ctx_slot) == (4096, 4096, 4096)


def test_parse_real_log_with_capped_slot_context():
    # real b12342 CPU log: -c 65536 for a model trained on 32768 tokens; llama.cpp keeps
    # n_ctx / n_ctx_seq but caps the server slot ("... exceeds the training context ... capping")
    info = parse_server_log((FIXTURES / "server_log_cpu_ctx_capped.txt").read_text())
    assert (info.n_ctx, info.n_ctx_seq, info.n_ctx_slot) == (65536, 65536, 32768)
    with pytest.raises(CtxMismatch, match="n_ctx mismatch") as e:
        check_ctx(info, 65536)
    assert "65536" in str(e.value) and "32768" in str(e.value)
    assert isinstance(e.value, ServerStartError)
    check_ctx(info, 32768)


def test_check_ctx_on_real_log():
    info = parse_server_log((FIXTURES / "server_log_llama_cpu.txt").read_text())
    check_ctx(info, 4096)
    with pytest.raises(CtxMismatch, match="n_ctx mismatch"):
        check_ctx(info, 8192)


def test_check_ctx_without_slot_line_fails():
    with pytest.raises(CtxMismatch, match="n_ctx mismatch"):
        check_ctx(LogInfo("f16", "f16", 1, 1, 1, False), 4096)


def test_parse_real_cpu_log_q4_0_f16():
    info = parse_server_log((FIXTURES / "server_log_cpu_q4_0_f16.txt").read_text())
    assert (info.k_type, info.v_type) == ("q4_0", "f16")
    assert info.kv_mib == pytest.approx(30.75)
    check_kv(info, KVSpec("q4_0", "f16"))


def test_parse_two_kv_caches_sums():
    info = parse_server_log((FIXTURES / "server_log_iswa.txt").read_text())
    assert info.n_kv_caches == 2 and info.kv_mib == pytest.approx(EXPECTED_ISWA_SUM)
    assert info.compute_mib == pytest.approx(519.62)          # CUDA0: the device
    assert info.host_compute_mib == pytest.approx(266.52)     # CUDA_Host: pinned host memory
    assert (info.n_ctx, info.n_ctx_slot) == (131072, 131072)
    check_kv(info, KVSpec("f16", "f16"))


def test_inconsistent_types_across_caches_is_mismatch():
    text = (FIXTURES / "server_log_iswa.txt").read_text().replace(
        "K (f16):  240.00 MiB", "K (q4_0):  240.00 MiB")
    info = parse_server_log(text)
    with pytest.raises(KVMismatch):
        check_kv(info, KVSpec("f16", "f16"))
    with pytest.raises(KVMismatch):
        check_kv(info, KVSpec("q4_0", "f16"))


def test_log_without_kv_lines_raises():
    # default verbosity (-lv 3) of b12342 prints no KV cache lines
    text = ("0.00.758.515 I srv    load_model: initializing, n_slots = 1, n_ctx_slot = 4096\n"
            "0.00.768.355 I srv  server_run_i: model loaded\n")
    with pytest.raises(LogParseError):
        parse_server_log(text)


def test_compute_buffer_reprinted_counts_last_value_per_device():
    text = (FIXTURES / "server_log_llama_cpu.txt").read_text()
    text += "0.00.700.000 I sched_reserve:        CPU compute buffer size =    50.00 MiB\n"
    assert parse_server_log(text).host_compute_mib == pytest.approx(50.00)
    text += ("0.00.700.001 I sched_reserve:      CUDA0 compute buffer size =   300.00 MiB\n"
             "0.00.700.002 I sched_reserve:      CUDA1 compute buffer size =    20.00 MiB\n")
    info = parse_server_log(text)
    assert info.compute_mib == pytest.approx(320.00) and info.host_compute_mib == pytest.approx(50.0)


@pytest.mark.parametrize("line", [
    "W ggml_cuda: falling back to f16 for this K/V type combination",
    "warning: Fallback kernel selected",
    # format string from ggml/src/ggml-cuda/fattn.cu at b12342
    "W ggml_cuda_flash_attn_ext_vec: no FlashAttention vector kernel compiled for K/V types "
    "q8_0-q4_0, converting K and V to f16 instead (slow). Add \"q8_0-q4_0\" to GGML_CUDA_FA_QUANTS "
    "to compile it.",
])
def test_fallback_warning_detected(line):
    text = (FIXTURES / "server_log_llama_cpu.txt").read_text() + line + "\n"
    assert parse_server_log(text).fallback_warning


def test_kv_type_mismatch_aborts():
    with pytest.raises(KVMismatch):
        check_kv(LogInfo("f16", "f16", 1, 1, 1, False), KVSpec("q4_0", "f16"))


def test_fallback_warning_aborts():
    with pytest.raises(KVMismatch):
        check_kv(LogInfo("q4_0", "f16", 1, 1, 1, True), KVSpec("q4_0", "f16"))


# --- process control -------------------------------------------------------------

def test_start_failure_recorded_as_oom(tmp_path):
    fake = _fake(tmp_path, 'echo "cudaMalloc failed: out of memory" >&2\nexit 1\n')
    with pytest.raises(ServerOOM):
        LlamaServer([str(fake)], tmp_path / "log.txt", 9999).start(timeout_s=5)


def test_start_failure_without_oom_is_generic(tmp_path):
    fake = _fake(tmp_path, 'echo "model file not found" >&2\nexit 1\n')
    with pytest.raises(ServerStartError) as e:
        LlamaServer([str(fake)], tmp_path / "log.txt", 9999).start(timeout_s=5)
    assert not isinstance(e.value, ServerOOM)
    assert "model file not found" in str(e.value)


def test_start_timeout_stops_process(tmp_path):
    fake = _fake(tmp_path, "exec sleep 60\n")
    srv = LlamaServer([str(fake)], tmp_path / "log.txt", 9999)
    t0 = time.monotonic()
    with pytest.raises(ServerStartError):
        srv.start(timeout_s=1)
    assert time.monotonic() - t0 < 10
    assert srv.proc is not None and srv.proc.poll() is not None


def test_start_ready_returns_log_info(tmp_path, requests_mock):
    log_src = FIXTURES / "server_log_cpu_q4_0_f16.txt"
    fake = _fake(tmp_path, f'cat "{log_src}"\nexec sleep 60\n')
    requests_mock.get("http://127.0.0.1:9999/health",
                      [{"status_code": 503}, {"status_code": 200, "json": {"status": "ok"}}])
    log_path = tmp_path / "log.txt"
    with LlamaServer([str(fake)], log_path, 9999) as srv:
        info = srv.start(timeout_s=10)
        assert (info.k_type, info.v_type) == ("q4_0", "f16")
        proc = srv.proc
    assert proc.poll() is not None


def test_server_runs_without_llama_arg_variables(tmp_path, monkeypatch):
    # llama-server reads LLAMA_ARG_* as defaults for its options: none may reach it
    monkeypatch.setenv("LLAMA_ARG_CTX_SIZE", "512")
    monkeypatch.setenv("LLAMA_ARG_N_GPU_LAYERS", "0")
    monkeypatch.setenv("LLAMA_CACHE", "/tmp/cache")
    monkeypatch.setenv("GGML_SOMETHING", "1")
    seen = tmp_path / "env.txt"
    fake = _fake(tmp_path, f'env > "{seen}"\n')
    srv = LlamaServer([str(fake)], tmp_path / "log.txt", 9999)
    srv._launch()
    srv.proc.wait(timeout=10)
    srv.stop()
    names = {line.split("=", 1)[0] for line in seen.read_text().splitlines() if "=" in line}
    assert not {n for n in names if n.startswith("LLAMA_ARG_")}
    assert {"LLAMA_CACHE", "GGML_SOMETHING", "PATH"} <= names
    assert server_env({"LLAMA_ARG_X": "1", "LLAMA_Y": "2"}) == {"LLAMA_Y": "2"}


def test_exited_once_the_process_has_ended(tmp_path):
    srv = LlamaServer([str(_fake(tmp_path, "exec sleep 60\n"))], tmp_path / "log.txt", 9999)
    assert not srv.exited()                   # not started
    srv._launch()
    assert not srv.exited()                   # running
    srv.proc.kill()                           # e.g. aborted by a CUDA out-of-memory error
    srv.proc.wait(timeout=10)
    assert srv.exited()
    srv.stop()


def test_stop_is_idempotent_and_kills_stubborn_process(tmp_path):
    fake = _fake(tmp_path, "trap '' TERM\nwhile true; do sleep 0.1; done\n")
    srv = LlamaServer([str(fake)], tmp_path / "log.txt", 9999, kill_after_s=1)
    srv.stop()  # before start: no-op
    srv._launch()
    srv.stop()
    assert srv.proc.poll() is not None
    srv.stop()


# --- opt-in integration ------------------------------------------------------------

@pytest.mark.integration
@pytest.mark.skipif(not (os.environ.get("MEMCLIFF_LLAMA_SERVER") and os.environ.get("MEMCLIFF_TEST_MODEL")),
                    reason="set MEMCLIFF_LLAMA_SERVER and MEMCLIFF_TEST_MODEL to run")
def test_real_server_q4_0_f16(tmp_path):
    from memcliff.server import probe_features

    binary = Path(os.environ["MEMCLIFF_LLAMA_SERVER"])
    model = Path(os.environ["MEMCLIFF_TEST_MODEL"])
    kv = KVSpec("q4_0", "f16")
    port = 18765
    cmd = server_command(binary, model, kv, 4096, port, probe_features(binary))
    with LlamaServer(cmd, tmp_path / "server.log", port) as srv:
        info = srv.start(timeout_s=120)
    check_kv(info, kv)
    check_ctx(info, 4096)
    assert info.kv_mib > 0 and info.compute_mib + info.host_compute_mib > 0
    assert info.n_kv_caches == 1
