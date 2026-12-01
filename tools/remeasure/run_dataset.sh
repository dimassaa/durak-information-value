#!/bin/bash
# R12/R13 -- the two publication datasets, at the published scale and on engine 3.
#
# One deck per dataset. `_dataset.py` refuses a mixed deck list now, because the old code recorded its
# own defaults (`deck_size: 36`, `seed: 0`) instead of the run values, so the deck-52 manifest named the
# wrong deck and seed. The scale is 26,512 games per pairing: 43 pairings x 26,512 = 1,140,016 games,
# the count the published aggregate was built from.
#
# The old datasets are removed first. A v2 row surviving beside a v3 one is the mixed state the
# correction exists to prevent, and the pre-fix data stays reproducible from the pre-fix commit.
set -eu
cd "$(dirname "$0")/../.."

if [ ! -x .venv/bin/python ]; then
  echo "refusing to run: .venv/bin/python is missing; run from the project checkout" >&2
  exit 1
fi

rm -rf datasets/primary datasets/deck52
mkdir -p results/rebuild

DATASET_NAME=primary DATASET_GAMES_PER_PAIRING=26512 DATASET_DECKS=36 \
  DURAK_WORKERS="${DURAK_WORKERS:-8}" timeout 43200 .venv/bin/python _dataset.py \
  > results/rebuild/dataset_36.txt 2>&1
DATASET_NAME=deck52 DATASET_GAMES_PER_PAIRING=26512 DATASET_DECKS=52 \
  DURAK_WORKERS="${DURAK_WORKERS:-8}" timeout 43200 .venv/bin/python _dataset.py \
  > results/rebuild/dataset_52.txt 2>&1

echo "=== datasets rebuilt; verify manifests with tools/remeasure/check.py ==="
