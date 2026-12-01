#!/bin/bash
# Rebuild every aggregate and every rendered report from the corrected runs.
#
# The order is the dependency order, not a preference: the dataset aggregates come from the Parquet
# trees, the run families come from the transcripts, and the reports and figures read both. Running the
# families before both datasets exist would publish a report whose dataset numbers are null.
set -eu
cd "$(dirname "$0")/../.."

if [ ! -x .venv/bin/python ]; then
  echo "refusing to run: .venv/bin/python is missing; run from the project checkout" >&2
  exit 1
fi

for dataset in datasets/primary datasets/deck52; do
  if [ ! -d "$dataset" ]; then
    echo "refusing to aggregate: $dataset is missing; run tools/remeasure/run_dataset.sh first" >&2
    exit 1
  fi
done

echo "=== aggregates: deck 36 -> analysis/data ==="
.venv/bin/python -c "from analysis.queries import build_all; \
build_all('datasets/primary', 'analysis/data', deck_size=36)"

echo "=== aggregates: deck 52 -> analysis/data_deck52 ==="
.venv/bin/python -c "from analysis.queries import build_all; \
build_all('datasets/deck52', 'analysis/data_deck52', deck_size=52)"

echo "=== run families -> analysis/data ==="
.venv/bin/python -c "from analysis.runs import build_run_aggregates; \
build_run_aggregates('results', 'analysis/data')"

echo "=== reports and figures ==="
.venv/bin/python -m reports.build analysis/data reports/out

echo "=== aggregate done ==="
