"""Tests for the shell scripts (scripts/setup_server_env.sh, scripts/build_llamacpp.sh, and the
sysmon target of scripts/fetch_data.sh).

conda, nvidia-smi, compilers, cmake and curl are fakes in temporary directories on PATH:
nothing is installed or downloaded and llama.cpp is never built.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

from memcliff import sysmon

REPO = Path(__file__).resolve().parent.parent
SETUP = REPO / "scripts" / "setup_server_env.sh"
BUILD = REPO / "scripts" / "build_llamacpp.sh"
FETCH = REPO / "scripts" / "fetch_data.sh"
BASH = shutil.which("bash")


def _exe(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n" + body + "\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _run(args: list[str], path: list[Path], env_extra: dict[str, str] | None = None,
         cwd: Path | None = None) -> subprocess.CompletedProcess:
    _assert_hermetic(path)
    env = {"HOME": os.environ.get("HOME", "/tmp"), "PATH": os.pathsep.join(map(str, path))}
    env.update(env_extra or {})
    return subprocess.run([BASH, *args], env=env, cwd=cwd, capture_output=True, text=True,
                          timeout=60)


def _out(proc: subprocess.CompletedProcess) -> str:
    return proc.stdout + proc.stderr


# Tools that the scripts (and the fake tools) run besides shell builtins. Only these are on
# PATH, as symlinks in a temp dir: a real nvidia-smi or conda (on the GPU server the driver
# puts nvidia-smi in /usr/bin) can never be found.
TOOLS = ("dirname", "tr", "nproc", "head", "mkdir", "chmod", "touch")
GUARDED = ("nvidia-smi", "conda", "git")


def _tools(tmp_path: Path, names: tuple[str, ...] = TOOLS) -> Path:
    d = tmp_path / "tools"
    d.mkdir(exist_ok=True)
    for name in names:
        target = shutil.which(name)
        assert target, f"{name} is needed by the tests"
        if not (d / name).exists():
            os.symlink(target, d / name)
    return d


def _assert_hermetic(path: list[Path]) -> None:
    """Every nvidia-smi, conda or git on a test PATH must be one of our fakes (fake-<name>)."""
    for d in path:
        for name in GUARDED:
            if (Path(d) / name).exists() and Path(d).name != f"fake-{name}":
                raise AssertionError(f"test PATH is not hermetic: {Path(d) / name}")


def _fake_repo(tmp_path: Path, conda_gcc: bool = True) -> Path:
    """A copy of the build script in a repository layout with a conda-like .venv."""
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    shutil.copy(BUILD, repo / "scripts" / "build_llamacpp.sh")
    (repo / "memcliff").mkdir()
    shutil.copy(REPO / "memcliff" / "LLAMA_CPP_VERSION", repo / "memcliff" / "LLAMA_CPP_VERSION")
    venv_bin = repo / ".venv" / "bin"
    _exe(venv_bin / "python", "exit 0")
    _exe(venv_bin / "cmake", f'touch "{tmp_path}/cmake-was-called"; exit 0')
    if conda_gcc:
        _exe(venv_bin / "powerpc64le-conda-linux-gnu-g++", "echo 'g++ (conda-forge gcc 12.4.0) 12.4.0'")
        _exe(venv_bin / "powerpc64le-conda-linux-gnu-gcc", "echo 'gcc (conda-forge gcc 12.4.0) 12.4.0'")
    return repo


def _fake_bin(tmp_path: Path, name: str, body: str) -> Path:
    d = tmp_path / f"fake-{name}"
    _exe(d / name, body)
    return d


def _print_config(tmp_path: Path, repo: Path, extra_dirs: list[Path],
                  env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    return _run([str(repo / "scripts" / "build_llamacpp.sh"), "--print-config"],
                [*extra_dirs, _tools(tmp_path)], env_extra)


# --- the test PATH itself ---------------------------------------------------------------

def test_test_path_is_hermetic(tmp_path):
    tools = _tools(tmp_path)
    assert sorted(p.name for p in tools.iterdir()) == sorted(TOOLS)
    _assert_hermetic([tools, _fake_bin(tmp_path, "nvidia-smi", "exit 0"),
                      _fake_bin(tmp_path, "conda", "exit 0")])
    for name in GUARDED:                       # e.g. the driver's /usr/bin/nvidia-smi
        system_dir = tmp_path / f"system-{name}"
        _exe(system_dir / name, "exit 0")
        with pytest.raises(AssertionError, match="not hermetic"):
            _run(["-c", "true"], [tools, system_dir])


# --- both scripts ---------------------------------------------------------------------

def test_scripts_parse():
    for script in (SETUP, BUILD):
        proc = subprocess.run([BASH, "-n", str(script)], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr
        assert "set -euo pipefail" in script.read_text()
        assert b"\r" not in script.read_bytes()


def test_no_sudo_or_system_package_managers():
    for script in (SETUP, BUILD):
        words = re.findall(r"\b(sudo|apt|yum|dnf)\b", script.read_text(), flags=re.IGNORECASE)
        assert words == [], f"{script.name}: {words}"


# --- build_llamacpp.sh --print-config -----------------------------------------------------

def test_print_config_uses_env_compiler_and_detected_arch(tmp_path):
    repo = _fake_repo(tmp_path)
    smi = _fake_bin(tmp_path, "nvidia-smi", 'echo "7.0"; echo "7.0"')
    proc = _print_config(tmp_path, repo, [smi])
    out = _out(proc)
    assert proc.returncode == 0, out
    assert "CUDA_ARCHITECTURES=70" in out
    venv_bin = repo / ".venv" / "bin"
    assert f"CXX={venv_bin}/powerpc64le-conda-linux-gnu-g++" in out
    assert f"CUDA_HOST_COMPILER={venv_bin}/powerpc64le-conda-linux-gnu-g++" in out
    assert f"CC={venv_bin}/powerpc64le-conda-linux-gnu-gcc" in out
    assert f"CMAKE={venv_bin}/cmake" in out
    assert "NVCC=" in out
    assert "/usr/bin/g++" not in out
    assert not (tmp_path / "cmake-was-called").exists()


def test_print_config_plain_gxx_in_env(tmp_path):
    repo = _fake_repo(tmp_path, conda_gcc=False)
    venv_bin = repo / ".venv" / "bin"
    _exe(venv_bin / "g++", "exit 0")
    _exe(venv_bin / "gcc", "exit 0")
    proc = _print_config(tmp_path, repo, [], {"CUDA_ARCHITECTURES": "70"})
    out = _out(proc)
    assert proc.returncode == 0, out
    assert f"CXX={venv_bin}/g++" in out and f"CC={venv_bin}/gcc" in out


def test_print_config_system_compiler_without_env_gcc(tmp_path):
    repo = _fake_repo(tmp_path, conda_gcc=False)
    proc = _print_config(tmp_path, repo, [], {"CUDA_ARCHITECTURES": "70"})
    out = _out(proc)
    assert proc.returncode == 0, out
    assert "CXX=system default" in out and str(repo / ".venv") not in out.split("CXX=")[1].split("\n")[0]


def test_print_config_falls_back_to_86_without_nvidia_smi(tmp_path):
    repo = _fake_repo(tmp_path)
    proc = _print_config(tmp_path, repo, [])
    out = _out(proc)
    assert proc.returncode == 0, out
    assert "CUDA_ARCHITECTURES=86" in out
    assert "no nvidia-smi: defaulting to 86" in out


def test_print_config_env_arch_wins(tmp_path):
    repo = _fake_repo(tmp_path)
    smi = _fake_bin(tmp_path, "nvidia-smi", 'echo "8.6"')
    proc = _print_config(tmp_path, repo, [smi], {"CUDA_ARCHITECTURES": "70"})
    out = _out(proc)
    assert proc.returncode == 0, out
    assert "CUDA_ARCHITECTURES=70" in out and "CUDA_ARCHITECTURES=86" not in out


@pytest.mark.parametrize("body", ["exit 0", "exit 1", 'echo "[N/A]"', 'echo ""', 'echo "7"'],
                         ids=["empty", "fails", "not-a-number", "blank-line", "no-dot"])
def test_print_config_fails_when_nvidia_smi_gives_no_cap(tmp_path, body):
    repo = _fake_repo(tmp_path)
    smi = _fake_bin(tmp_path, "nvidia-smi", body)
    proc = _print_config(tmp_path, repo, [smi])
    out = _out(proc)
    assert proc.returncode == 1, out
    assert "could not read the GPU compute capability; set CUDA_ARCHITECTURES (V100: 70)" in out
    assert "=86" not in out


# --- build_llamacpp.sh: building ------------------------------------------------------------

def test_build_without_git_says_activate(tmp_path):
    repo = _fake_repo(tmp_path)
    tools = _tools(tmp_path, ("dirname", "tr", "nproc"))
    proc = _run([str(repo / "scripts" / "build_llamacpp.sh"), str(tmp_path / "llama.cpp")],
                [tools], {"CUDA_ARCHITECTURES": "70"})
    out = _out(proc)
    assert proc.returncode == 1, out
    assert 'conda activate "$PWD/.venv"' in out
    assert not (tmp_path / "cmake-was-called").exists()
    assert not (tmp_path / "llama.cpp").exists()


FAKE_GIT = r'''
if [ "$1" = "-C" ]; then shift 2; fi
case "$1" in
  clone) for last; do :; done; mkdir -p "$last/.git" ;;
  describe) echo "$FAKE_TAG" ;;
  *) : ;;
esac
'''

# Logs each argument on its own line; --build makes a llama-server that prints a version.
FAKE_CMAKE = r'''
for a in "$@"; do printf '%s\n' "$a"; done >> "$CMAKE_LOG"
if [ "$1" = "--build" ]; then
  mkdir -p "$2/bin"
  printf '#!/bin/sh\necho "version: 1 (fake)"\n' > "$2/bin/llama-server"
  chmod +x "$2/bin/llama-server"
  touch "$2/CMakeCache.txt"
fi
'''


def _build(tmp_path: Path, repo: Path) -> tuple[subprocess.CompletedProcess, list[str]]:
    _exe(repo / ".venv" / "bin" / "cmake", FAKE_CMAKE)
    nvcc = _exe(tmp_path / "cuda" / "nvcc", "echo 'Cuda compilation tools, release 12.4, V12.4.131'")
    tools = _tools(tmp_path, TOOLS + ("grep", "sed", "rm"))
    tag = (REPO / "memcliff" / "LLAMA_CPP_VERSION").read_text().strip()
    log = tmp_path / "cmake.log"
    proc = _run([str(repo / "scripts" / "build_llamacpp.sh"), str(tmp_path / "llama.cpp")],
                [_fake_bin(tmp_path, "git", FAKE_GIT), tools],
                {"CUDA_ARCHITECTURES": "70", "CUDACXX": str(nvcc), "FAKE_TAG": tag,
                 "CMAKE_LOG": str(log)})
    return proc, (log.read_text().splitlines() if log.exists() else [])


def test_build_with_env_compiler_links_against_env_libs(tmp_path):
    # The env's gcc 12 needs the env's libstdc++ and libgomp at link and run time; the
    # conda linker does not search <env>/lib for libggml-cpu.so's libgomp.so.1 by itself.
    repo = _fake_repo(tmp_path)
    proc, args = _build(tmp_path, repo)
    assert proc.returncode == 0, _out(proc)
    env_lib = repo / ".venv" / "lib"
    link = f"-Wl,-rpath,{env_lib} -Wl,-rpath-link,{env_lib}"
    assert f"-DCMAKE_EXE_LINKER_FLAGS={link}" in args
    assert f"-DCMAKE_SHARED_LINKER_FLAGS={link}" in args
    assert f"-DCMAKE_CXX_COMPILER={repo}/.venv/bin/powerpc64le-conda-linux-gnu-g++" in args
    assert "GGML_CUDA_FA_QUANTS" in " ".join(args)


def test_build_with_system_compiler_adds_no_linker_flags(tmp_path):
    repo = _fake_repo(tmp_path, conda_gcc=False)
    proc, args = _build(tmp_path, repo)
    assert proc.returncode == 0, _out(proc)
    assert not any("LINKER_FLAGS" in a for a in args), args
    assert not any(a.startswith("-DCMAKE_CXX_COMPILER=") for a in args), args


# --- setup_server_env.sh ------------------------------------------------------------------

FAKE_CONDA = r'''
echo "conda $*" >> "$CONDA_LOG"
prefix=""
while [ $# -gt 0 ]; do
  if [ "$1" = "-p" ]; then prefix="$2"; fi
  shift
done
mkdir -p "$prefix/bin"
for tool in python git cmake powerpc64le-conda-linux-gnu-g++; do
  printf '#!/bin/sh\necho "%s fake 1.0"\n' "$tool" > "$prefix/bin/$tool"
  chmod +x "$prefix/bin/$tool"
done
'''


def _setup(tmp_path: Path, args: list[str], with_conda: bool = True,
           env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    dirs = [_fake_bin(tmp_path, "conda", FAKE_CONDA)] if with_conda else []
    env = {"CONDA_LOG": str(tmp_path / "conda.log"), **(env_extra or {})}
    return _run([str(SETUP), *args], [*dirs, _tools(tmp_path)], env, cwd=tmp_path)


def _conda_calls(tmp_path: Path) -> list[str]:
    log = tmp_path / "conda.log"
    return log.read_text().splitlines() if log.exists() else []


def test_setup_refuses_existing_env_without_update(tmp_path):
    env_dir = tmp_path / "env"
    env_dir.mkdir()
    proc = _setup(tmp_path, ["--env-dir", str(env_dir)])
    out = _out(proc)
    assert proc.returncode != 0, out
    assert "--update" in out and str(env_dir) in out
    assert "failed partway" in out and "remove" in out
    assert _conda_calls(tmp_path) == []


def test_setup_update_installs_into_existing_env(tmp_path):
    env_dir = tmp_path / "env"
    env_dir.mkdir()
    proc = _setup(tmp_path, ["--env-dir", str(env_dir), "--update"])
    assert proc.returncode == 0, _out(proc)
    (call,) = _conda_calls(tmp_path)
    assert call.startswith(f"conda install -y -p {env_dir} ")


def test_setup_prints_activate_line(tmp_path):
    env_dir = tmp_path / "env"
    proc = _setup(tmp_path, ["--env-dir", str(env_dir)])
    out = _out(proc)
    assert proc.returncode == 0, out
    (call,) = _conda_calls(tmp_path)
    assert call == (f"conda create -y -p {env_dir} -c conda-forge --override-channels "
                    "python=3.11 git cmake>=3.24 make gxx=12 numpy pandas scipy matplotlib "
                    "requests pytest requests-mock pip")
    assert "git fake 1.0" in out and "cmake fake 1.0" in out
    assert "powerpc64le-conda-linux-gnu-g++ fake 1.0" in out
    assert out.rstrip().splitlines()[-1].strip() == f'conda activate "{env_dir}"'


def test_setup_default_env_dir_is_repo_venv_and_env_var(tmp_path):
    env_dir = tmp_path / "from-env-var"
    proc = _setup(tmp_path, [], env_extra={"ENV_DIR": str(env_dir)})
    assert proc.returncode == 0, _out(proc)
    assert f'conda activate "{env_dir}"' in _out(proc)
    assert "ENV_DIR:-$REPO_ROOT/.venv" in SETUP.read_text()


def test_setup_relative_env_dir_made_absolute(tmp_path):
    proc = _setup(tmp_path, ["--env-dir", "rel-env"])
    assert proc.returncode == 0, _out(proc)
    assert f'conda activate "{tmp_path / "rel-env"}"' in _out(proc)


def test_setup_without_conda_says_so(tmp_path):
    proc = _setup(tmp_path, ["--env-dir", str(tmp_path / "env")], with_conda=False)
    out = _out(proc)
    assert proc.returncode != 0
    assert "conda" in out and "not found" in out
    assert not (tmp_path / "env").exists()


# --- fetch_data.sh sysmon (S8, post-hoc batch 5) ----------------------------------------------

# Logs its arguments and writes $FAKE_DOWNLOAD to the -o file: no network.
FAKE_CURL = r'''
echo "curl $*" >> "$CURL_LOG"
out=""
while [ $# -gt 0 ]; do
  if [ "$1" = "-o" ]; then out="$2"; fi
  shift
done
cp "$FAKE_DOWNLOAD" "$out"
'''
FETCH_TOOLS = ("dirname", "mktemp", "rm", "mkdir", "wc", "tr", "sha256sum", "cut", "mv", "cat",
               "sed", "cp")
DOWNLOAD = b",EventID,Image\n0,1,C:\\Tools\\made-up.exe\n"   # stands in for the real CSV


def _fetch_repo(tmp_path: Path, pin_size: bool = True, pin_sha: bool = True) -> Path:
    """A copy of fetch_data.sh in a repository layout, its pinned sysmon size and/or sha256
    replaced by those of DOWNLOAD (the fake curl's download)."""
    text = FETCH.read_text()
    swaps = []
    if pin_size:
        swaps.append((f"SYSMON_BYTES={sysmon.SYSMON_BYTES}\n", f"SYSMON_BYTES={len(DOWNLOAD)}\n"))
    if pin_sha:
        swaps.append((f'SYSMON_SHA256="{sysmon.SYSMON_SHA256}"',
                      f'SYSMON_SHA256="{hashlib.sha256(DOWNLOAD).hexdigest()}"'))
    for old, new in swaps:
        assert text.count(old) == 1
        text = text.replace(old, new)
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True, exist_ok=True)
    (repo / "scripts" / "fetch_data.sh").write_text(text)
    return repo


def _fetch(tmp_path: Path, repo: Path, *args: str) -> subprocess.CompletedProcess:
    src = tmp_path / "download.bin"
    src.write_bytes(DOWNLOAD)
    return _run([str(repo / "scripts" / "fetch_data.sh"), *args],
                [_fake_bin(tmp_path, "curl", FAKE_CURL), _tools(tmp_path, FETCH_TOOLS)],
                {"CURL_LOG": str(tmp_path / "curl.log"), "FAKE_DOWNLOAD": str(src)})


def _curl_calls(tmp_path: Path) -> list[str]:
    log = tmp_path / "curl.log"
    return log.read_text().splitlines() if log.exists() else []


def test_fetch_script_parses_and_pins_the_sysmon_file():
    proc = subprocess.run([BASH, "-n", str(FETCH)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    text = FETCH.read_text()
    assert "set -euo pipefail" in text and b"\r" not in FETCH.read_bytes()
    # the same file as memcliff/sysmon.py, at the same place
    assert f'SYSMON_URL="{sysmon.SYSMON_URL}"' in text
    assert f"SYSMON_BYTES={sysmon.SYSMON_BYTES}\n" in text
    assert f'SYSMON_SHA256="{sysmon.SYSMON_SHA256}"' in text
    assert f'"$REPO_ROOT/{sysmon.SYSMON_PATH}"' in text
    assert "  all) fetch_essays; fetch_logs; fetch_sysmon ;;" in text


def test_fetch_usage_names_sysmon(tmp_path):
    repo = _fetch_repo(tmp_path)
    proc = _fetch(tmp_path, repo, "-h")
    out = _out(proc)
    assert proc.returncode == 0, out
    assert "Usage: scripts/fetch_data.sh [essays|logs|sysmon|all]" in out
    assert "sysmon  " in out and "EVTX-ATTACK-SAMPLES" in out and "GPL-3.0" in out
    assert "set -euo" not in out                       # the comment block only
    proc = _fetch(tmp_path, repo, "nonsense")
    assert proc.returncode != 0 and "[essays|logs|sysmon|all]" in _out(proc)
    assert _curl_calls(tmp_path) == []


def test_fetch_sysmon_downloads_checks_and_keeps_the_file(tmp_path):
    repo = _fetch_repo(tmp_path)
    dest = repo / sysmon.SYSMON_PATH
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"half a file")            # a stale file is replaced
    proc = _fetch(tmp_path, repo, "sysmon")
    out = _out(proc)
    assert proc.returncode == 0, out
    assert dest.read_bytes() == DOWNLOAD
    # the notice (source, license, nothing committed) comes before the download
    (call,) = _curl_calls(tmp_path)
    assert call.startswith("curl -fL --retry 3 -o ") and call.endswith(f" {sysmon.SYSMON_URL}")
    notice = out[out.index("NOTICE"):out.index(f"sysmon: {dest} (")]
    assert sysmon.SYSMON_URL in notice and "EVTX-ATTACK-SAMPLES" in notice
    assert "GPL-3.0" in notice and "not committed" in notice
    sha = hashlib.sha256(DOWNLOAD).hexdigest()
    assert f"sysmon: {dest} ({len(DOWNLOAD)} bytes, sha256 {sha})" in out
    # a second run finds the file complete and downloads nothing
    proc = _fetch(tmp_path, repo, "sysmon")
    assert proc.returncode == 0, _out(proc)
    assert f"sysmon: {dest} is already complete" in _out(proc)
    assert len(_curl_calls(tmp_path)) == 1 and dest.read_bytes() == DOWNLOAD


@pytest.mark.parametrize("pin_size, what", [(False, "bytes"), (True, "sha256")])
@pytest.mark.parametrize("stale", [False, True])
def test_fetch_sysmon_stops_on_a_wrong_download(tmp_path, pin_size, what, stale):
    # the real pinned values (pin_size=False: size and sha256; True: sha256 only) against the
    # fake download: the script stops and leaves nothing at the destination (a stale file
    # that does not match either is removed first)
    repo = _fetch_repo(tmp_path, pin_size=pin_size, pin_sha=False)
    dest = repo / sysmon.SYSMON_PATH
    if stale:
        dest.parent.mkdir(parents=True)
        dest.write_bytes(b"half a file")
    proc = _fetch(tmp_path, repo, "sysmon")
    out = _out(proc)
    assert proc.returncode != 0 and "error: sysmon:" in out and what in out
    if what == "sha256":
        assert hashlib.sha256(DOWNLOAD).hexdigest() in out and sysmon.SYSMON_SHA256 in out
    else:
        assert f"{len(DOWNLOAD)} bytes" in out and str(sysmon.SYSMON_BYTES) in out
    assert len(_curl_calls(tmp_path)) == 1
    assert not dest.exists()
