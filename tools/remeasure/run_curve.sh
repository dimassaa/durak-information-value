#!/bin/bash
# R1 -- the depth curve, one clean compile per depth.
#
# `@njit` freezes module globals at compile time and numba's disk cache does not invalidate when a
# global changes, so a warm cache makes every depth silently run the first one compiled and the curve
# comes out flat -- which reads as a finding. Each depth therefore gets its own cache directory and the
# depth arrives in the environment BEFORE the process starts.
#
# Games per depth fall with depth because cost grows by the branching factor (measured mean 4.80) per
# ply. The counts buy the sign at every depth and cost precision at the deep ones; the interval is
# printed per depth rather than assumed narrow.
set -eu
cd "$(dirname "$0")/../.."

if [ ! -x .venv/bin/python ]; then
  echo "refusing to run: .venv/bin/python is missing; run from the project checkout" >&2
  exit 1
fi

mkdir -p results/curves .numba_cache
rm -f results/curves/curve_pooled_d*.txt

for spec in "1 8000" "2 4000" "3 2000" "4 1000"; do
  set -- $spec
  d=$1
  g=$2
  rm -rf durak/__pycache__ durak/strategies/__pycache__
  cache=".numba_cache/remeasure_curve_$d"
  rm -rf "$cache"
  echo "--- depth $d, $g games per direction"
  # The memory horizon is part of the instrument, so the curve pins it rather than inheriting whatever
  # a calling shell exported. An inherited finite horizon would silently change every point.
  DURAK_SEARCH_DEPTH="$d" DURAK_MEMORY_PLY=1000000 NUMBA_CACHE_DIR="$cache" \
    timeout 5400 .venv/bin/python _depth_curve.py "$d" "$g" \
    > "results/curves/curve_pooled_d${d}.txt" 2>&1
done

echo "=== depth curve done (4 depths) ==="
