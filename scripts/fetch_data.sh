#!/usr/bin/env bash
# Download the experiment's text data into data/ (data/ is not committed).
#
# Usage: scripts/fetch_data.sh [essays|logs|all]      (default: all)
#
#   essays  Paul Graham essays, the haystack of the needle-in-a-haystack tests, from
#           github.com/gkamradt/needle-in-a-haystack (formerly LLMTest_NeedleInAHaystack),
#           folder needlehaystack/PaulGrahamEssays at a pinned commit -> data/essays/*.txt.
#           The number of files and their contents are checked against pinned values.
#   logs    a public OpenSSH server log for S6 -> data/logs/openssh.log.
#           Default source: the Loghub "SSH" dataset on Zenodo (a .tar.gz with SSH.log).
#           Override with MEMCLIFF_LOGS_URL=<url of a .log, .gz or .tar.gz file>.
#           Confirm the dataset's usage terms before using it (printed below).
#
# Needs only curl, tar, gzip and sha256sum. No sudo, no apt.
set -euo pipefail
export LC_ALL=C   # fixed file order for the digest

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

ESSAYS_REPO="gkamradt/needle-in-a-haystack"
ESSAYS_COMMIT="021385d68d3202e37893e9d3cd29011c569abe30"
ESSAYS_DIR_IN_REPO="needlehaystack/PaulGrahamEssays"
ESSAYS_FILES=49
# sha256 of the output of `sha256sum *.txt` in that folder (C locale order)
ESSAYS_SHA256="448488d48eb2ed441385ae9fa1df4e0e081f674ec593cfed252a9ababefbe4e4"

LOGS_URL="${MEMCLIFF_LOGS_URL:-https://zenodo.org/records/8196385/files/SSH.tar.gz?download=1}"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

die() { echo "error: $*" >&2; exit 1; }

essays_digest() { (cd "$1" && sha256sum -- *.txt | sha256sum | cut -d' ' -f1); }

count_txt() { find "$1" -maxdepth 1 -type f -name '*.txt' | wc -l; }

fetch_essays() {
  local dest="$REPO_ROOT/data/essays"
  if [ -d "$dest" ] && [ "$(count_txt "$dest")" -eq "$ESSAYS_FILES" ] \
      && [ "$(essays_digest "$dest")" = "$ESSAYS_SHA256" ]; then
    echo "essays: $dest is already complete ($ESSAYS_FILES files)"
    return
  fi
  local url="https://codeload.github.com/$ESSAYS_REPO/tar.gz/$ESSAYS_COMMIT"
  echo "essays: downloading $url"
  mkdir -p "$TMP/essays"
  curl -fsSL --retry 3 -o "$TMP/essays/src.tar.gz" "$url"
  tar -xzf "$TMP/essays/src.tar.gz" -C "$TMP/essays" --no-same-owner \
      --wildcards "*/$ESSAYS_DIR_IN_REPO/*.txt"
  local src
  src="$(find "$TMP/essays" -type d -path "*/$ESSAYS_DIR_IN_REPO" | head -n 1)"
  [ -n "$src" ] || die "no $ESSAYS_DIR_IN_REPO folder in the download"
  local n digest
  n="$(count_txt "$src")"
  [ "$n" -eq "$ESSAYS_FILES" ] || die "expected $ESSAYS_FILES essays, got $n"
  digest="$(essays_digest "$src")"
  [ "$digest" = "$ESSAYS_SHA256" ] || die "essays digest $digest differs from the pinned $ESSAYS_SHA256"
  mkdir -p "$dest"
  find "$dest" -maxdepth 1 -type f -name '*.txt' -delete
  cp "$src"/*.txt "$dest"/
  echo "essays: $n files in $dest (digest $digest, commit $ESSAYS_COMMIT)"
}

fetch_logs() {
  local dest="$REPO_ROOT/data/logs/openssh.log"
  cat <<EOF
NOTICE (S6 log data): source $LOGS_URL
  Default = Loghub "SSH" dataset (an OpenSSH server log), https://github.com/logpai/loghub
  and its Zenodo record. Before using the log, read the dataset's license / usage terms on
  those pages, confirm that research use and quoting short excerpts are allowed, and note
  the citation they ask for (design section 11: still an open item).
EOF
  if [ -s "$dest" ]; then
    echo "logs: $dest exists ($(wc -l < "$dest") lines); delete it to download again"
    return
  fi
  mkdir -p "$TMP/logs"
  curl -fL --retry 3 -o "$TMP/logs/download" "$LOGS_URL"
  local f=""
  case "$LOGS_URL" in
    *.tar.gz*|*.tgz*)
      tar -xzf "$TMP/logs/download" -C "$TMP/logs" --no-same-owner
      f="$(find "$TMP/logs" -type f -name '*.log' -printf '%s %p\n' | sort -nr | head -n 1 | cut -d' ' -f2-)"
      ;;
    *.gz*)
      gzip -dc "$TMP/logs/download" > "$TMP/logs/unpacked.log"
      f="$TMP/logs/unpacked.log"
      ;;
    *)
      f="$TMP/logs/download"
      ;;
  esac
  [ -n "$f" ] && [ -s "$f" ] || die "no non-empty .log file in the download"
  mkdir -p "$(dirname "$dest")"
  mv "$f" "$dest"
  echo "logs: $dest ($(wc -l < "$dest") lines, sha256 $(sha256sum "$dest" | cut -d' ' -f1))"
  echo "      write the source URL and this sha256 into your notes"
}

case "${1:-all}" in
  essays) fetch_essays ;;
  logs) fetch_logs ;;
  all) fetch_essays; fetch_logs ;;
  -h|--help) sed -n '2,16p' "$0" ;;
  *) die "usage: $0 [essays|logs|all]" ;;
esac
