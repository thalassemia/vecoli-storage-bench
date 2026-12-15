#!/usr/bin/env bash
# Full write benchmark: every emitter, both source cells, threaded and blocking.
set -euo pipefail
cd "$(dirname "$0")/.."
REPS=${REPS:-2}
for rep in $(seq "$REPS"); do
  for src in 0 1; do
    for e in parquet zarr-sharded zarr-sharded-zarrs zarr-chunked zarr-chunked-zarrs zarr-sharded-blosc-zarrs xarray-sharded-zarrs; do
      for th in 1 0; do
        uv run python -W ignore -m bench.write_bench --emitter "$e" --source "$src" --threaded "$th"
      done
    done
  done
done
