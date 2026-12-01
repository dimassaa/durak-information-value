#!/bin/bash
# R2 -- the oracle ceiling at two oracle depths, both with the shared search at depth 2.
#
# The comparison that matters is ORACLE against ORACLE_UNIFORM at ONE depth: both arms are the same
# class, the belief is the only difference, and the ceiling bounds the headline without confounding
# "does knowledge pay" with "does depth pay". The depth-2 reading is the one beside the corrected
# headline; the depth-4 reading is the wider ceiling.
#
# Every value arrives on the command line of its own process, with its own cache. The old harness read
# some of them from whichever run had exported them last, so a depth-4 run could inherit a depth-2
# search or another run's game count and print a perfectly plausible, wrong ceiling.
set -eu
cd "$(dirname "$0")/../.."

if [ ! -x .venv/bin/python ]; then
  echo "refusing to run: .venv/bin/python is missing; run from the project checkout" >&2
  exit 1
fi

mkdir -p results/blocks .numba_cache
rm -f results/blocks/r2_oracle*.txt

cache=".numba_cache/remeasure_oracle_depth2"
rm -rf "$cache"
echo "--- oracle depth 2, search depth 2, 20000 games per direction"
# The depth is `DURAK_ORACLE_DEPTH`, not `ORACLE_DEPTH`: `oracle.py` reads exactly that name, and a
# prefix-matching variable is silently ignored, which would leave this artifact playing the depth-4
# default while its filename says depth 2.
DURAK_ORACLE_DEPTH=2 DURAK_SEARCH_DEPTH=2 ORACLE_GAMES=20000 NUMBA_CACHE_DIR="$cache" \
  timeout 21600 .venv/bin/python _oracle_ceiling.py \
  > results/blocks/r2_oracle_depth2.txt 2>&1

cache=".numba_cache/remeasure_oracle_depth4"
rm -rf "$cache"
echo "--- oracle depth 4, search depth 2, 20000 games per direction"
DURAK_ORACLE_DEPTH=4 DURAK_SEARCH_DEPTH=2 ORACLE_GAMES=20000 NUMBA_CACHE_DIR="$cache" \
  timeout 21600 .venv/bin/python _oracle_ceiling.py \
  > results/blocks/r2_oracle.txt 2>&1

echo "=== oracle ceiling done (depths 2 and 4) ==="
