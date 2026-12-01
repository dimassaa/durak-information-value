#!/bin/bash
# R3/R4 finalists -- two or three vectors, re-measured head to head at the ray sweep's scale.
#
# The caller is `tools/remeasure/select.py screen`, which prints this exact command: the top two by
# panel_mean plus the frozen vector when it is not one of them. Three finalists is the maximum because
# the decision needs the candidate and the frozen vector, and the third is the runner-up recorded for
# context; more would spend hours to change no decision.
#
# The output directory is cleared first. A stale v2 finalist cannot be told from a v3 one by its name,
# and `check.py` fails the tree on it rather than letting `select.py decide` average two engines.
set -eu
cd "$(dirname "$0")/../.."

if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
  echo "usage: $0 label:weights label:weights [label:weights]" >&2
  echo "  run: .venv/bin/python tools/remeasure/select.py screen --root results" >&2
  exit 2
fi

if [ ! -x .venv/bin/python ]; then
  echo "refusing to run: .venv/bin/python is missing; run from the project checkout" >&2
  exit 1
fi

export SWEEP_GAMES=10000
export SWEEP_DELTA_GAMES=4000
export SWEEP_PROBE=30
export SWEEP_WORKERS="${SWEEP_WORKERS:-8}"
export SWEEP_SEED=1

rm -rf results/headtohead
mkdir -p results/headtohead .numba_cache

echo "=== finalists: $# vectors, $SWEEP_GAMES games/opponent ==="
for spec in "$@"; do
  label="${spec%%:*}"
  weights="${spec#*:}"
  case "$spec" in
    *:*) ;;
    *) echo "not label:weights: $spec" >&2; exit 2 ;;
  esac
  if [ -z "$label" ] || [ -z "$weights" ]; then
    echo "empty label or weights in: $spec" >&2
    exit 2
  fi
  case "$label" in
    */*|*..*) echo "label must be a plain filename component: $label" >&2; exit 2 ;;
  esac

  cache=".numba_cache/remeasure_finalist_$label"
  rm -rf "$cache"
  echo "--- $label ($weights)"
  SWEEP_LABEL="$label" NUMBA_CACHE_DIR="$cache" DURAK_EVAL_WEIGHTS="$weights" \
    timeout 7200 .venv/bin/python _weight_sweep.py > "results/headtohead/$label.txt" 2>&1
done

echo "=== finalists done; apply the rule with tools/remeasure/select.py decide ==="
