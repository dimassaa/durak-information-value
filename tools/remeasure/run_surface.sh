#!/bin/bash
# R4 -- the weight surface around the ray winner, at 3,000 games per opponent and a 1,500-game delta.
#
# The scale is deliberate and smaller than the ray sweep's 10,000/4,000: the surface exists to show the
# SHAPE of the dependence around the winner, so its panel rates carry wider intervals, which the
# aggregate records rather than hiding. One process and one private numba cache per point, for the same
# reason as the rays.
set -eu
cd "$(dirname "$0")/../.."

if [ ! -x .venv/bin/python ]; then
  echo "refusing to run: .venv/bin/python is missing; run from the project checkout" >&2
  exit 1
fi

export SWEEP_GAMES=3000
export SWEEP_DELTA_GAMES=1500
export SWEEP_PROBE=30
export SWEEP_WORKERS="${SWEEP_WORKERS:-8}"
export SWEEP_SEED=1

rm -rf results/surface
mkdir -p results/surface .numba_cache

# label:cards,trumps,high,role,deck
VARIANTS=(
  "ray_cards_2.0:2.0,2.0,0.5,0.3,1.5"
  "ray_cards_2.5:2.5,2.0,0.5,0.3,1.5"
  "ray_cards_3.5:3.5,2.0,0.5,0.3,1.5"
  "ray_cards_4.0:4.0,2.0,0.5,0.3,1.5"
  "grid_trumps_1.0:3.0,1.0,0.5,0.3,1.5"
  "grid_trumps_3.0:3.0,3.0,0.5,0.3,1.5"
  "grid_deck_0.5:3.0,2.0,0.5,0.3,0.5"
  "random_a:2.2,2.7,0.9,0.2,2.3"
  "random_b:3.4,1.4,0.7,0.4,0.9"
)

echo "=== weight surface: ${#VARIANTS[@]} points, $SWEEP_GAMES games/opponent ==="
for spec in "${VARIANTS[@]}"; do
  label="${spec%%:*}"
  weights="${spec#*:}"
  cache=".numba_cache/remeasure_surface_$label"
  rm -rf "$cache"
  echo "--- $label ($weights)"
  SWEEP_LABEL="$label" NUMBA_CACHE_DIR="$cache" DURAK_EVAL_WEIGHTS="$weights" \
    timeout 7200 .venv/bin/python _weight_sweep.py > "results/surface/$label.txt" 2>&1
done

echo "=== weight surface done; rank it with tools/remeasure/select.py screen ==="
