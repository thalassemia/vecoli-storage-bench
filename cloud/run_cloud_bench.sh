#!/usr/bin/env bash
# Cloud benchmark: every phase reads/writes the bucket in BUCKET_URI.
#
#   BUCKET_URI=gs://my-bucket/vecoli-bench VECOLI_OUT=~/vecoli-bench/sources ./cloud/run_cloud_bench.sh
#
# Optional env:
#   PHASES="probe write compact build read"   phases to run (add "scale" for 128 cells)
#   RUN_ID=<name>         default: <provider>-<instance type>-<UTC timestamp>
#   REPS=2                write/compact repetitions;  READ_REPS=3
#   DATASETS_URI=<uri>    reuse datasets built by an earlier run (skips "build")
#   STAGING_DIR=/mnt/ssd  local scratch for emitter staging (default: /tmp)
#   KEEP_DATA=1           keep benchmark objects in the bucket afterwards
#   PROBE_MB=1024         size of the large-object probe
#   WRITE_EMITTERS="parquet zarr-sharded zarr-compact-zip zarr-compact-icechunk zarr-compact-icechunk-native zarr-compact-dir"
#   BUILD_ARGS="--variants 2 --seeds 2 --gens 4"   experiment shape for "build"
#
# Output: results/cloud/$RUN_ID/ and results/cloud/$RUN_ID.tar.gz (also copied
# to $BUCKET_URI/results/). Copy the tarball back and untar it into results/cloud/.
set -uo pipefail
cd "$(dirname "$0")/.."
# uv's installer puts it in ~/.local/bin (older versions: ~/.cargo/bin), which a
# fresh login shell may not have on PATH yet
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
command -v uv >/dev/null || { echo "uv not found: run cloud/setup_instance.sh first" >&2; exit 1; }
# Always run with the optional extras: a plain `uv sync` elsewhere drops
# gcsfs/s3fs/obstore/zarrs, and `uv run --extra ...` puts them back.
UVR=(uv run --extra zarrs --extra cloud)
"${UVR[@]}" python -c "import gcsfs, s3fs, obstore, zarrs, icechunk" \
  || { echo "cloud dependencies missing and could not be installed (see above)" >&2; exit 1; }
BUCKET_URI=${BUCKET_URI:?set BUCKET_URI}; BUCKET_URI=${BUCKET_URI%/}
export VECOLI_OUT=${VECOLI_OUT:?set VECOLI_OUT to the extracted sources directory}
PHASES=${PHASES:-"probe write compact build read"}
REPS=${REPS:-2}; READ_REPS=${READ_REPS:-3}
export STAGING_DIR=${STAGING_DIR:-/tmp/vecoli_staging}
export RUST_LOG=${RUST_LOG:-error}
PROBE_MB=${PROBE_MB:-1024}
WRITE_EMITTERS=${WRITE_EMITTERS:-"parquet zarr-sharded zarr-compact-zip zarr-compact-icechunk zarr-compact-icechunk-native zarr-compact-dir"}
BUILD_ARGS=${BUILD_ARGS:-"--variants 2 --seeds 2 --gens 4"}
mkdir -p "$STAGING_DIR"

ENV_JSON=$("${UVR[@]}" python cloud/collect_env.py --bucket "$BUCKET_URI" --print-id)
RUN_ID=${RUN_ID:-$ENV_JSON}
OUT=results/cloud/$RUN_ID
mkdir -p "$OUT/logs"
"${UVR[@]}" python cloud/collect_env.py --bucket "$BUCKET_URI" --phases "$PHASES" > "$OUT/run.json"
RUN_URI=$BUCKET_URI/runs/$RUN_ID
DATASETS_URI=${DATASETS_URI:-$RUN_URI/datasets}
echo "run $RUN_ID -> $OUT ; bucket objects under $RUN_URI"

has() { [[ " $PHASES " == *" $1 "* ]]; }
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/logs/progress.log"; }
py() { "${UVR[@]}" python -W ignore "$@"; }

if has probe; then
  log "probe: bucket throughput / latency"
  py cloud/cloud_probe.py --uri "$RUN_URI/probe" --results "$OUT/probe.jsonl" --big-mb "$PROBE_MB" >> "$OUT/logs/probe.log" 2>&1 || log "probe FAILED (see logs/probe.log)"
fi

if has write; then
  log "write: emitters writing one real cell to the bucket"
  for rep in $(seq "$REPS"); do for src in 0 1; do
    for e in $WRITE_EMITTERS; do
      py -m bench.write_bench --emitter "$e" --source "$src" --threaded 1 \
         --out "$RUN_URI/write" --staging-dir "$STAGING_DIR" --results "$OUT/write.jsonl" \
         >> "$OUT/logs/write.log" 2>&1 || log "write FAILED $e src=$src (see logs/write.log)"
    done
  done; done
fi

if has compact; then
  # Scenario: compaction as a separate (Nextflow) task. The sim wrote its
  # staging store straight to the bucket; the task reads it, writes the
  # compacted cell back, as a different VM would.
  log "compact: bucket staging -> bucket compacted"
  STAGE=$RUN_URI/compact_src
  py -m bench.write_bench --emitter zarr-sharded --source 0 --out "$STAGE" --keep \
     --results "$OUT/logs/compact_src_write.jsonl" >> "$OUT/logs/compact.log" 2>&1
  SRC=$(py cloud/find_cells.py "$STAGE/zarr-sharded-t1-s0" | head -1)
  [[ -n "$SRC" ]] || log "compact: no staging cell found under $STAGE (see logs/compact.log)"
  for rep in $(seq "$REPS"); do for st in zip icechunk dir; do for w in 1 4; do
    py -m bench.compact_bench --src "$SRC" --store "$st" --workers "$w" --out "$RUN_URI/compact_dst" \
       --results "$OUT/compact.jsonl" >> "$OUT/logs/compact.log" 2>&1 || log "compact FAILED $st w=$w"
  done; done; done
fi

if has build && [[ "$DATASETS_URI" == "$RUN_URI/datasets" ]]; then
  log "build: experiment ($BUILD_ARGS) in 5 formats"
  py -m bench.build_datasets $BUILD_ARGS --out "$DATASETS_URI" --staging-dir "$STAGING_DIR" \
     --formats parquet,zarr-sharded,zarr-compact-zip,zarr-compact-icechunk,zarr-compact-icechunk-native >> "$OUT/logs/build.log" 2>&1 \
     || log "build FAILED (see logs/build.log)"
  py cloud/find_cells.py "$DATASETS_URI" --summary > "$OUT/datasets.json" 2>> "$OUT/logs/build.log"
fi

COMBOS=duckdb:parquet,polars:parquet,zarr:zarr-sharded,zarr:zarr-compact-zip,zarr:zarr-compact-icechunk,zarr:zarr-compact-icechunk-native,xarray:zarr-compact-zip,xarray:zarr-compact-icechunk
if has read; then
  log "read: 11 access patterns x 8 engine/format combos"
  py scripts/run_read.py --root "$DATASETS_URI" --combos "$COMBOS" --reps "$READ_REPS" --timeout 1800 \
     --results "$OUT/read.jsonl" > "$OUT/logs/read.log" 2>&1 || log "read FAILED (see logs/read.log)"
  log "read: same zarr reads through fsspec (gcsfs/s3fs) instead of obstore"
  BENCH_REMOTE_IO=fsspec py scripts/run_read.py --root "$DATASETS_URI" --reps "$READ_REPS" --timeout 1800 \
     --combos zarr:zarr-sharded,zarr:zarr-compact-zip --results "$OUT/read_fsspec.jsonl" \
     > "$OUT/logs/read_fsspec.log" 2>&1 || log "read_fsspec FAILED (see logs/read_fsspec.log)"
fi

if has scale; then
  log "scale: server-side copies to 128 cells, then read"
  py cloud/scale_dataset.py --src "$DATASETS_URI" --dst "$RUN_URI/datasets_scaled" --variants 16 \
     --formats parquet,zarr-compact-zip,zarr-compact-icechunk >> "$OUT/logs/scale.log" 2>&1
  py scripts/run_read.py --root "$RUN_URI/datasets_scaled" --reps 2 --timeout 3600 \
     --combos duckdb:parquet,polars:parquet,zarr:zarr-compact-zip,zarr:zarr-compact-icechunk,xarray:zarr-compact-zip \
     --results "$OUT/read_scaled.jsonl" > "$OUT/logs/read_scaled.log" 2>&1 || log "scale read FAILED"
fi

log "summarize"
py scripts/summarize.py --dir "$OUT" > "$OUT/summary.md" 2>> "$OUT/logs/summarize.log"
"${UVR[@]}" python cloud/collect_env.py --bucket "$BUCKET_URI" --phases "$PHASES" --finish "$OUT/run.json" >/dev/null
tar czf "results/cloud/$RUN_ID.tar.gz" -C results/cloud "$RUN_ID"
py -c "import sys; from bench import fsutil; fsutil.put(sys.argv[1], sys.argv[2])" \
   "results/cloud/$RUN_ID.tar.gz" "$BUCKET_URI/results/$RUN_ID.tar.gz" || log "tarball upload FAILED"
if [[ "${KEEP_DATA:-0}" != 1 ]]; then
  log "cleanup: deleting $RUN_URI (set KEEP_DATA=1 to keep)"
  py -c "import sys; from bench import fsutil; fsutil.rm(sys.argv[1])" "$RUN_URI" || log "cleanup FAILED"
fi
log "done: results/cloud/$RUN_ID.tar.gz (copy: $BUCKET_URI/results/$RUN_ID.tar.gz)"
