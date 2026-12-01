#!/bin/bash
# R10 -- self-play at all four depths, appended into one transcript.
#
# The file is truncated first: the aggregate reads it as one family, and an append onto a previous run
# would mix depths from two engines under one name. Each depth gets its own process and cache because
# `@njit` freezes the depth at compile time.
set -eu
cd "$(dirname "$0")/../.."

if [ ! -x .venv/bin/python ]; then
  echo "refusing to run: .venv/bin/python is missing; run from the project checkout" >&2
  exit 1
fi

mkdir -p results/blocks .numba_cache
: > results/blocks/r10_selfplay.txt

for d in 1 2 3 4; do
  cache=".numba_cache/remeasure_self_$d"
  rm -rf "$cache"
  echo "--- self-play depth $d"
  DURAK_SEARCH_DEPTH="$d" NUMBA_CACHE_DIR="$cache" \
    timeout 7200 .venv/bin/python _selfplay.py "$d" \
    >> results/blocks/r10_selfplay.txt 2>&1
done

echo "=== self-play done (depths 1-4) ==="
