#!/usr/bin/env bash
# Build llama-server at the llama.cpp tag pinned in memcliff/LLAMA_CPP_VERSION.
#
# Usage: scripts/build_llamacpp.sh [--cpu] [--clean] [--jobs N] [--print-config] [DIR] [-- CMAKE_ARGS...]
#   DIR       llama.cpp checkout to create or reuse (default: $HOME/llama.cpp)
#   --cpu     CPU-only build (home check). Default: the CUDA build
#   --clean   delete DIR/build first (after switching between CPU and CUDA builds)
#   --jobs N  parallel compile jobs (default: number of CPUs)
#   --print-config  print the chosen GPU architecture, cmake, compilers and nvcc; build nothing
#   after --  extra arguments for the cmake configure step, e.g. -DCUDAToolkit_ROOT=...
#
# The CUDA build compiles every FlashAttention K/V combination of the experiment
# (GGML_CUDA_FA_QUANTS; a missing one makes llama.cpp silently convert K/V to f16,
# design 6-5), for one GPU architecture (keeps the build short): $CUDA_ARCHITECTURES
# if set (V100: 70), else the compute capability nvidia-smi reports; 86 only without
# nvidia-smi (home check). On the GPU server run it after: conda activate "$PWD/.venv"
# (scripts/setup_server_env.sh); the env's gcc 12 then compiles the host code.
# No administrator rights needed; nvcc must already exist (docs/runbook.md step 0).
# The last line printed is the llama-server path.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TAG="$(tr -d '[:space:]' < "$REPO_ROOT/memcliff/LLAMA_CPP_VERSION")"
URL="https://github.com/ggml-org/llama.cpp"
FA_QUANTS="f16-f16;q8_0-q8_0;q4_0-q4_0;q4_0-f16;f16-q4_0;q8_0-q4_0"
VENV_BIN="$REPO_ROOT/.venv/bin"

die() { echo "error: $*" >&2; exit 1; }

cpu=0
clean=0
print_config=0
jobs="$(nproc 2>/dev/null || echo 4)"
dir="$HOME/llama.cpp"
extra=()
while [ $# -gt 0 ]; do
  case "$1" in
    --cpu) cpu=1 ;;
    --clean) clean=1 ;;
    --print-config) print_config=1 ;;
    --jobs) [ $# -ge 2 ] || die "--jobs needs a number"; jobs="$2"; shift ;;
    --) shift; extra=("$@"); break ;;
    -h|--help) sed -n '2,19p' "$0"; exit 0 ;;
    -*) die "unknown option: $1" ;;
    *) dir="$1" ;;
  esac
  shift
done

# 0. git first: on the server it comes only from the conda env
if [ "$print_config" -eq 0 ] && ! command -v git >/dev/null 2>&1; then
  die "git not found. Activate the conda env first (scripts/setup_server_env.sh), from the repository:
       conda activate \"\$PWD/.venv\""
fi

# GPU architecture: $CUDA_ARCHITECTURES, else nvidia-smi's compute capability (7.0 -> 70),
# else 86 when there is no nvidia-smi at all. Never guess when nvidia-smi is present.
arch_note=""
detect_arch() {
  if [ -n "${CUDA_ARCHITECTURES:-}" ]; then
    arch_note="from CUDA_ARCHITECTURES"
    return
  fi
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "no nvidia-smi: defaulting to 86" >&2
    CUDA_ARCHITECTURES=86
    arch_note="default, no nvidia-smi"
    return
  fi
  local out cap
  out="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null)" || out=""
  cap="${out%%$'\n'*}"
  cap="${cap//[[:space:]]/}"
  if ! [[ "$cap" =~ ^[0-9]+\.[0-9]+$ ]]; then
    die "could not read the GPU compute capability; set CUDA_ARCHITECTURES (V100: 70)"
  fi
  CUDA_ARCHITECTURES="${cap//./}"
  arch_note="from nvidia-smi compute_cap $cap"
}

find_nvcc() {
  local nvcc="${CUDACXX:-}" candidate
  [ -n "$nvcc" ] || nvcc="$(command -v nvcc || true)"
  if [ -z "$nvcc" ] && [ -n "${CONDA_PREFIX:-}" ] && [ -x "$CONDA_PREFIX/bin/nvcc" ]; then
    nvcc="$CONDA_PREFIX/bin/nvcc"
  fi
  for candidate in /usr/local/cuda/bin/nvcc /usr/local/cuda-12.4/bin/nvcc; do
    if [ -z "$nvcc" ] && [ -x "$candidate" ]; then
      nvcc="$candidate"
    fi
  done
  echo "$nvcc"
}

# The conda env's gcc (12) when present; otherwise cmake's default (system) compilers.
first_exe() {
  local f
  for f in "$@"; do
    if [ -x "$f" ]; then echo "$f"; return; fi
  done
}
CXX_ENV="$(first_exe "$VENV_BIN"/*-conda-linux-gnu-g++ "$VENV_BIN/g++")"
CC_ENV="$(first_exe "$VENV_BIN"/*-conda-linux-gnu-gcc "$VENV_BIN/gcc")"
CMAKE="$VENV_BIN/cmake"

if [ "$cpu" -eq 0 ]; then
  detect_arch
fi

if [ "$print_config" -eq 1 ]; then
  if [ "$cpu" -eq 1 ]; then
    echo "CUDA_ARCHITECTURES=none (--cpu)"
  else
    echo "CUDA_ARCHITECTURES=$CUDA_ARCHITECTURES"
  fi
  echo "CMAKE=$CMAKE"
  echo "CC=${CC_ENV:-system default}"
  echo "CXX=${CXX_ENV:-system default}"
  echo "CUDA_HOST_COMPILER=${CXX_ENV:-system default}"
  nvcc="$(find_nvcc)"
  echo "NVCC=${nvcc:-not found}"
  exit 0
fi

# 1. nvcc first: a missing CUDA toolkit should fail here, not deep inside cmake
if [ "$cpu" -eq 0 ]; then
  nvcc="$(find_nvcc)"
  if [ -z "$nvcc" ] || [ ! -x "$nvcc" ]; then
    die "nvcc (the CUDA compiler) was not found. See docs/runbook.md step 0: ask for the
       CUDA toolkit, or activate the Miniforge env with cuda-nvcc, or set CUDACXX=/path/to/nvcc.
       (--cpu builds without CUDA, for the home check only.)"
  fi
  export CUDACXX="$nvcc"
  PATH="$(dirname "$nvcc"):$PATH"
  export PATH
  echo "nvcc: $nvcc ($("$nvcc" --version | grep -o 'release [0-9.]*' || echo 'version unknown'))"
  echo "CUDA architectures: $CUDA_ARCHITECTURES ($arch_note)"
fi
echo "C++ compiler: ${CXX_ENV:-system default}"

# 2. cmake from the repository venv (the conda env already has it; pip only otherwise)
PY="$VENV_BIN/python"
[ -x "$PY" ] || die "$PY not found: create the venv first (docs/runbook.md)"
if [ ! -x "$CMAKE" ]; then
  "$PY" -m pip install cmake
fi

# 3. source at the pinned tag
if [ -d "$dir/.git" ]; then
  git -C "$dir" fetch --depth 1 origin tag "$TAG"
  git -C "$dir" checkout --detach "$TAG"
else
  git clone --depth 1 --branch "$TAG" "$URL" "$dir"
fi
have="$(git -C "$dir" describe --tags --exact-match HEAD 2>/dev/null || true)"
[ "$have" = "$TAG" ] || die "$dir is at '${have:-an untagged commit}', expected $TAG"
[ -z "$(git -C "$dir" status --porcelain --untracked-files=no)" ] \
  || die "$dir has local changes; use a clean checkout"

# 4. configure and build
if [ "$clean" -eq 1 ]; then
  rm -rf "$dir/build"
fi
compilers=()
[ -z "$CC_ENV" ] || compilers+=("-DCMAKE_C_COMPILER=$CC_ENV")
[ -z "$CXX_ENV" ] || compilers+=("-DCMAKE_CXX_COMPILER=$CXX_ENV")
if [ "$cpu" -eq 1 ]; then
  flags=(-DGGML_CUDA=OFF)
else
  flags=(-DGGML_CUDA=ON "-DGGML_CUDA_FA_QUANTS=$FA_QUANTS"
         "-DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCHITECTURES")
  [ -z "$CXX_ENV" ] || flags+=("-DCMAKE_CUDA_HOST_COMPILER=$CXX_ENV")
fi
# The env's gcc 12 links against the env's libstdc++ and libgomp (OpenMP of the CPU backend);
# the system ones are gcc 8's. The conda linker does not look in <env>/lib for the libraries
# that libggml-cpu.so needs (llama-server failed with "libgomp.so.1 ... not found"), and the
# loader would not either: -rpath-link for linking, -rpath for running.
if [ -n "$CXX_ENV" ]; then
  env_lib="$REPO_ROOT/.venv/lib"
  link="-Wl,-rpath,$env_lib -Wl,-rpath-link,$env_lib"
  flags+=("-DCMAKE_EXE_LINKER_FLAGS=$link" "-DCMAKE_SHARED_LINKER_FLAGS=$link")
fi
"$CMAKE" -S "$dir" -B "$dir/build" -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release \
  ${compilers[@]+"${compilers[@]}"} "${flags[@]}" ${extra[@]+"${extra[@]}"}
"$CMAKE" --build "$dir/build" --target llama-server -j "$jobs"

bin="$dir/build/bin/llama-server"
[ -x "$bin" ] || die "the build finished but $bin is missing"
echo "build options:"
grep -E '^(GGML_CUDA|GGML_CUDA_FA_QUANTS|CMAKE_CUDA_ARCHITECTURES|CMAKE_BUILD_TYPE|CMAKE_CXX_COMPILER|CMAKE_CUDA_HOST_COMPILER):' \
  "$dir/build/CMakeCache.txt" | sed 's/^/  /' || true
"$bin" --version 2>&1 | head -n 2 || true
echo "$bin"
