#!/bin/bash
# R5 and R9 -- the memory horizon and seed robustness, at the depth the depth curve chose.
#
# Both re-run the same head-to-head with one parameter moved, so both must run at the depth the project
# actually uses. Taking the depth as an argument rather than a default keeps the two from drifting:
# Task 13 invokes `run_memory_seeds.sh 2 4000`.
#
# One process and one private cache per value. The memory horizon is a module global the compiled
# opponent reads, so a shared cache makes every value after the first silently play the first one's
# horizon and the sweep comes out flat, which reads as "memory does not matter".
set -eu
cd "$(dirname "$0")/../.."

DEPTH="${1:?usage: $0 DEPTH [GAMES_PER_ARM]}"
GAMES="${2:-4000}"

if [ ! -x .venv/bin/python ]; then
  echo "refusing to run: .venv/bin/python is missing; run from the project checkout" >&2
  exit 1
fi

rm -rf results/memory results/seeds
mkdir -p results/memory results/seeds .numba_cache

echo "=== R5 memory horizon at depth $DEPTH, $GAMES games per arm ==="
for m in 0 2 4 8 16 1000000; do
  cache=".numba_cache/remeasure_mem_$m"
  rm -rf "$cache"
  echo "--- M=$m"
  DURAK_MEMORY_PLY="$m" DURAK_SEARCH_DEPTH="$DEPTH" NUMBA_CACHE_DIR="$cache" \
    timeout 7200 .venv/bin/python _depth_curve.py "$DEPTH" "$GAMES" 1 \
    > "results/memory/M${m}.txt" 2>&1
done

echo "=== R9 seed robustness at depth $DEPTH, unbounded memory ==="
for seed in 1 2 3 4 5; do
  cache=".numba_cache/remeasure_seed_$seed"
  rm -rf "$cache"
  echo "--- seed $seed"
  # Unbounded memory explicitly, so a finite horizon exported by the memory loop above -- or by the
  # caller -- cannot leak into the seed comparison.
  DURAK_SEARCH_DEPTH="$DEPTH" DURAK_MEMORY_PLY=1000000 NUMBA_CACHE_DIR="$cache" \
    timeout 7200 .venv/bin/python _depth_curve.py "$DEPTH" "$GAMES" "$seed" \
    > "results/seeds/seed${seed}.txt" 2>&1
done

echo "=== memory and seeds done ==="
