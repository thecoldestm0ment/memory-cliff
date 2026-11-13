#!/usr/bin/env bash
# Build llama-server at the llama.cpp tag pinned in memcliff/LLAMA_CPP_VERSION.
#
# Usage: scripts/build_llamacpp.sh [--cpu] [--clean] [--jobs N] [DIR] [-- CMAKE_ARGS...]
#   DIR       llama.cpp checkout to create or reuse (default: $HOME/llama.cpp)
#   --cpu     CPU-only build (home check). Default: the CUDA build
#   --clean   delete DIR/build first (after switching between CPU and CUDA builds)
#   --jobs N  parallel compile jobs (default: number of CPUs)
#   after --  extra arguments for the cmake configure step, e.g. -DCUDAToolkit_ROOT=...
#
# The CUDA build compiles every FlashAttention K/V combination of the experiment
# (GGML_CUDA_FA_QUANTS; a missing one makes llama.cpp silently convert K/V to f16,
# design 6-5), for the GPU architecture in $CUDA_ARCHITECTURES (default 86 = RTX 3090;
# compiling one architecture keeps the build short).
# No sudo, no apt: cmake comes from the repository's .venv (pip); nvcc must already
# exist (system CUDA toolkit or a conda env, docs/runbook.md step 0).
# The last line printed is the llama-server path.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TAG="$(tr -d '[:space:]' < "$REPO_ROOT/memcliff/LLAMA_CPP_VERSION")"
URL="https://github.com/ggml-org/llama.cpp"
FA_QUANTS="f16-f16;q8_0-q8_0;q4_0-q4_0;q4_0-f16;f16-q4_0;q8_0-q4_0"
CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES:-86}"

die() { echo "error: $*" >&2; exit 1; }

cpu=0
clean=0
jobs="$(nproc 2>/dev/null || echo 4)"
dir="$HOME/llama.cpp"
extra=()
while [ $# -gt 0 ]; do
  case "$1" in
    --cpu) cpu=1 ;;
    --clean) clean=1 ;;
    --jobs) [ $# -ge 2 ] || die "--jobs needs a number"; jobs="$2"; shift ;;
    --) shift; extra=("$@"); break ;;
    -h|--help) sed -n '2,19p' "$0"; exit 0 ;;
    -*) die "unknown option: $1" ;;
    *) dir="$1" ;;
  esac
  shift
done

# 1. nvcc first: a missing CUDA toolkit should fail here, not deep inside cmake
if [ "$cpu" -eq 0 ]; then
  nvcc="${CUDACXX:-}"
  [ -n "$nvcc" ] || nvcc="$(command -v nvcc || true)"
  if [ -z "$nvcc" ] && [ -n "${CONDA_PREFIX:-}" ] && [ -x "$CONDA_PREFIX/bin/nvcc" ]; then
    nvcc="$CONDA_PREFIX/bin/nvcc"
  fi
  if [ -z "$nvcc" ] && [ -x /usr/local/cuda/bin/nvcc ]; then
    nvcc=/usr/local/cuda/bin/nvcc
  fi
  if [ -z "$nvcc" ] || [ ! -x "$nvcc" ]; then
    die "nvcc (the CUDA compiler) was not found. See docs/runbook.md step 0: ask for the
       CUDA toolkit, or activate the Miniforge env with cuda-nvcc, or set CUDACXX=/path/to/nvcc.
       (--cpu builds without CUDA, for the home check only.)"
  fi
  export CUDACXX="$nvcc"
  PATH="$(dirname "$nvcc"):$PATH"
  export PATH
  echo "nvcc: $nvcc ($("$nvcc" --version | grep -o 'release [0-9.]*' || echo 'version unknown'))"
  echo "CUDA architectures: $CUDA_ARCHITECTURES"
fi

# 2. cmake from the repository venv
PY="$REPO_ROOT/.venv/bin/python"
CMAKE="$REPO_ROOT/.venv/bin/cmake"
[ -x "$PY" ] || die "$PY not found: create the venv first (docs/runbook.md)"
if [ ! -x "$CMAKE" ]; then
  "$PY" -m pip install cmake
fi
command -v git >/dev/null || die "git not found"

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
if [ "$cpu" -eq 1 ]; then
  flags=(-DGGML_CUDA=OFF)
else
  flags=(-DGGML_CUDA=ON "-DGGML_CUDA_FA_QUANTS=$FA_QUANTS"
         "-DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCHITECTURES")
fi
"$CMAKE" -S "$dir" -B "$dir/build" -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release \
  "${flags[@]}" ${extra[@]+"${extra[@]}"}
"$CMAKE" --build "$dir/build" --target llama-server -j "$jobs"

bin="$dir/build/bin/llama-server"
[ -x "$bin" ] || die "the build finished but $bin is missing"
echo "build options:"
grep -E '^(GGML_CUDA|GGML_CUDA_FA_QUANTS|CMAKE_CUDA_ARCHITECTURES|CMAKE_BUILD_TYPE):' \
  "$dir/build/CMakeCache.txt" | sed 's/^/  /' || true
"$bin" --version 2>&1 | head -n 2 || true
echo "$bin"
