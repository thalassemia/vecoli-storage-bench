#!/usr/bin/env bash
# Compaction benchmark: compact finished staging-layout cells into each target.
#   ./scripts/run_compact.sh [cells_glob] [reps]
set -euo pipefail
cd "$(dirname "$0")/.."
GLOB=${1:-"data/datasets/zarr-sharded/bench/history_zarr/experiment_id=bench/variant=0/lineage_seed=0/*/*.zarr"}
REPS=${2:-2}
RESULTS=${RESULTS:-results/compact.jsonl}
for rep in $(seq "$REPS"); do
  for c in $GLOB; do
    for st in zip icechunk dir; do
      for w in 1 4; do
        uv run python -W ignore -m bench.compact_bench --src "$c" --store "$st" --workers "$w" --results "$RESULTS" 2>>results/compact_run.log | grep '^{' || echo "FAIL $c $st $w"
      done
    done
    uv run python -W ignore -m bench.compact_bench --src "$c" --store zip --workers 1 --pipeline default --results "$RESULTS" 2>>results/compact_run.log | grep '^{' || echo "FAIL default $c"
  done
done
