#!/usr/bin/env bash
# Create the conda environment for the GPU server (IBM POWER, no administrator rights).
#
# Usage: scripts/setup_server_env.sh [--env-dir DIR] [--update]
#   --env-dir DIR  where to create the environment (default: $ENV_DIR, else <repo>/.venv)
#   --update       the environment already exists: install/upgrade the packages into it
#
# Everything comes from conda-forge into DIR (Python 3.11, git, cmake, make, gcc 12 and
# the analysis packages), so the runbook's ".venv/bin/python" commands work unchanged.
# The last line printed is the command to type next: conda activate "<DIR>".
# Every later server command (build, check, runs) runs inside that activated env.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PACKAGES=(python=3.11 git "cmake>=3.24" make "gxx=12" numpy pandas scipy matplotlib
          requests pytest requests-mock pip)

die() { echo "error: $*" >&2; exit 1; }

env_dir="${ENV_DIR:-$REPO_ROOT/.venv}"
update=0
while [ $# -gt 0 ]; do
  case "$1" in
    --env-dir) [ $# -ge 2 ] || die "--env-dir needs a directory"; env_dir="$2"; shift ;;
    --update) update=1 ;;
    -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
  shift
done
case "$env_dir" in
  /*) ;;
  *) env_dir="$PWD/$env_dir" ;;
esac

command -v conda >/dev/null 2>&1 || die "conda not found on PATH. Load it first, e.g.
       source <conda install dir>/etc/profile.d/conda.sh   (or: module load conda)
       then run this script again."

# 1. create (or, with --update, fill) the environment
if [ -e "$env_dir" ]; then
  [ "$update" -eq 1 ] || die "$env_dir already exists. Pass --update to install the packages
       into it, or choose another place with --env-dir.
       If a previous create failed partway, remove $env_dir and run this script again."
  echo "installing into the existing environment $env_dir"
  conda install -y -p "$env_dir" -c conda-forge --override-channels "${PACKAGES[@]}"
else
  echo "creating the environment $env_dir"
  conda create -y -p "$env_dir" -c conda-forge --override-channels "${PACKAGES[@]}"
fi

# 2. check what the build and the experiment need
bin="$env_dir/bin"
"$bin/python" -c "import numpy, pandas, scipy, matplotlib, requests" \
  || die "the Python packages do not import in $env_dir"
"$bin/git" --version
"$bin/cmake" --version | head -n 1
gxx=""
for f in "$bin"/*-conda-linux-gnu-g++ "$bin/g++"; do
  if [ -x "$f" ]; then gxx="$f"; break; fi
done
[ -n "$gxx" ] || die "no g++ in $bin (package gxx=12)"
"$gxx" --version | head -n 1

echo "environment ready: $env_dir"
echo "next, type:"
echo "  conda activate \"$env_dir\""
