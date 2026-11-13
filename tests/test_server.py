import os
import time
from pathlib import Path

import pytest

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
    parse_help,
    parse_server_log,
    server_command,
)

FIXTURES = Path(__file__).parent / "fixtures"
EXPECTED_ISWA_SUM = 8192.00 + 480.00

FULL_FEATS = ServerFeatures(cache_ram_flag=True, context_shift_flag="--no-context-shift")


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
    assert info.compute_mib == pytest.approx(41.27)
    assert info.n_kv_caches == 1


def test_parse_real_cpu_log_q4_0_f16():
    info = parse_server_log((FIXTURES / "server_log_cpu_q4_0_f16.txt").read_text())
    assert (info.k_type, info.v_type) == ("q4_0", "f16")
    assert info.kv_mib == pytest.approx(30.75)
    check_kv(info, KVSpec("q4_0", "f16"))


def test_parse_two_kv_caches_sums():
    info = parse_server_log((FIXTURES / "server_log_iswa.txt").read_text())
    assert info.n_kv_caches == 2 and info.kv_mib == pytest.approx(EXPECTED_ISWA_SUM)
    assert info.compute_mib == pytest.approx(519.62 + 266.52)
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
    assert parse_server_log(text).compute_mib == pytest.approx(50.00)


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
    assert info.kv_mib > 0 and info.compute_mib > 0 and info.n_kv_caches == 1
