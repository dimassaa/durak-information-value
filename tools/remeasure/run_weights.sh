#!/bin/bash
# R3 -- the twelve evaluation-weight rays, one process and one numba cache each.
#
# The separation is not tidiness. `@njit` freezes module globals at compile time and numba's on-disk
# cache does not invalidate when a global changes, so two vectors sharing a process or a cache means
# every vector after the first silently plays the FIRST one's weights -- and the sweep returns the
# same number twelve times under twelve names, which reads as a flat result and is a broken
# measurement.
#
# Games are fixed here rather than inherited from the harness defaults: the published selection was
# made at 10,000 games per opponent with the delta at 4,000, and a re-measurement at another scale
# would not be comparable with it. The delta is recorded per vector and is never the criterion.
set -eu
cd "$(dirname "$0")/../.."

if [ ! -x .venv/bin/python ]; then
  echo "refusing to run: .venv/bin/python is missing; run from the project checkout" >&2
  exit 1
fi

export SWEEP_GAMES=10000
export SWEEP_DELTA_GAMES=4000
export SWEEP_PROBE=30
export SWEEP_WORKERS="${SWEEP_WORKERS:-8}"
export SWEEP_SEED=1

# A stale transcript from an earlier engine would otherwise sit beside the new ones and be ranked as
# a v3 measurement.
rm -rf results/weights
mkdir -p results/weights .numba_cache

# label:cards,trumps,high,role,deck -- the order `durak.evaluation.evaluate` consumes them.
VARIANTS=(
  "incumbent:1.0,2.0,0.5,0.3,1.5"
  "cards_3x:3.0,2.0,0.5,0.3,1.5"
  "cards_5x:5.0,2.0,0.5,0.3,1.5"
  "trumps_half:1.0,1.0,0.5,0.3,1.5"
  "trumps_off:1.0,0.0,0.5,0.3,1.5"
  "trumps_3x:1.0,6.0,0.5,0.3,1.5"
  "high_4x:1.0,2.0,2.0,0.3,1.5"
  "role_off:1.0,2.0,0.5,0.0,1.5"
  "deck_3x:1.0,2.0,0.5,0.3,4.5"
  "cards_up_trumps_down:3.0,1.0,0.5,0.3,1.5"
  "cards_down_trumps_up:1.0,4.0,0.5,0.3,1.5"
  "cards_only:1.0,0.0,0.0,0.0,0.0"
)

echo "=== weight rays: ${#VARIANTS[@]} vectors, $SWEEP_GAMES games/opponent, $SWEEP_WORKERS workers ==="
for spec in "${VARIANTS[@]}"; do
  label="${spec%%:*}"
  weights="${spec#*:}"
  cache=".numba_cache/remeasure_weights_$label"
  rm -rf "$cache"
  echo "--- $label ($weights)"
  SWEEP_LABEL="$label" NUMBA_CACHE_DIR="$cache" DURAK_EVAL_WEIGHTS="$weights" \
    timeout 7200 .venv/bin/python _weight_sweep.py > "results/weights/$label.txt" 2>&1
done

echo "=== weight rays done; rank them with tools/remeasure/select.py screen ==="
