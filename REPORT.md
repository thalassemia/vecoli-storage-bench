# Findings (summary)

The full report, with charts, is the shared doc "vEcoli simulation output
storage benchmark". This file has the short version plus the raw tables in
`results/`.

**Bottom line.** Move the wide, 2-D and ragged listeners (~95% of bytes) to
Zarr v3: the sim writes the sharded layout to local staging, and a separate
Nextflow task (gates analyses, not the next generation) compacts each cell
into **one indexed zip** (`ZIP_STORED`, scalars packed per dtype, all
`zarr.json` at the tail, `.zipindex.json` + archive-comment pointer). Read it
with `bench.zipstore.IndexedZipStore` (lock-free `pread` locally, obstore
ranged GETs in a bucket). Upgrade to Polars 2.2 regardless, fix two bugs in
the current ParquetEmitter now, and confirm bucket latency with `cloud/`.

## Writes
- With the background writer included, Zarr (zarrs pipeline) is 2.5-2.7 s/cell
  vs 5.7-5.9 s/cell for the Parquet emitter on Polars 1.38 and **2.8 s/cell on
  Polars 2.2**. Main-thread cost is the same (~0.7 ms/step, <1% of a ~200 s
  sim). Sizes are equal. -> `results/write_summary.md`, `results/write_polars_*.jsonl`
- Xarray `to_zarr(append_dim=...)` is the slowest writer (6.2 s).
- `layout="sized"` (buffer each field until a shard reaches ~10 MiB
  compressed): 715 vs 1,162 files/cell, writer 3.7 s vs 2.5 s, 180 MB buffer.
  Useful only if the sim must write straight to a bucket with no compaction.
  -> `results/write_sized.jsonl`, `results/read_sized.jsonl`

## File count / compaction
- Compaction (scalars packed per dtype, shards spanning the whole run):
  ~3 s/cell with 4 workers, 1,162 objects -> 1 zip (or Icechunk repo / ~350
  file dir). -> `results/compact*.jsonl`
- **128 cells, compacted zip is level with or faster than DuckDB on 9 of 10
  queries**; reading every scalar is 2.4x slower (0.94 vs 0.40 s). Icechunk is
  close to zip; compacted dir is fastest locally. -> `results/read_scaled_compact_v2.jsonl`
- Nextflow: `nextflow/compact_cell.nf` — `compactCell` consumes the sim's
  `metadata` channel; analyses consume `compactCell`'s output; `nextGen*`
  are untouched, so it never delays the lineage.

## Icechunk vs zip vs compacted dir (second pass)
16 cells, best s; compaction = one cell, 4 workers. -> `results/read_ic_c*.jsonl`,
`results/read_zipstore_*.jsonl`, `results/compact_layouts.jsonl`

| | compacted dir | indexed zip | Icechunk (sharded) | Icechunk native 4 MiB |
| --- | --- | --- | --- | --- |
| objects/cell | 535 | **1** | 430 | 1,087 |
| compaction s / peak RSS | 2.1 s / 1.6 GB | 2.5 s / 1.7 GB | 1.8 s / 0.8 GB | **1.7 s / 0.7 GB** |
| tf_slice / final_bulk | 0.86 / 0.10 | 0.87 / 0.10 | 0.94 / 0.10 | **0.57 / 0.05** |
| monomer_mean / single_cell | **0.095 / 0.082** | 0.20 / 0.17 | 0.25 / 0.18 | 0.16 / 0.12 |
| bulk_idx / all_scalars | **0.14 / 0.05** | 0.15 / 0.10 | 0.17 / 0.11 | 0.33 / 0.11 |

- Icechunk's Rust covers storage I/O only; zarr-python (Python) still runs the
  codecs, and zarrs accelerates only local `LocalStore` dirs. Zarr sharding
  inside Icechunk adds a shard-index read + Python sharding codec; the
  unsharded ("native") layout fixes that (1.6x tf_slice) but triples objects.
- Compacted dir's local lead is half zarrs (monomer_mean 0.095 zarrs vs 0.18
  Python pipeline) and half per-cell open cost; neither exists in a bucket,
  where every store uses the Python pipeline.
- zarr's `ZipStore` serialises all reads behind one lock; `IndexedZipStore`
  (pread + index) is 1.1-1.6x faster and opens a cell in 0.17 ms vs 1.0 ms.
- zarr `async.concurrency` 64 vs 10: no gain on local disk (tf_slice worse).
  (The `zarr-zip-idx` rows in `read_ic_c64.jsonl` mix the old and new zip
  stores mid-run; use `read_zipstore_*.jsonl` for zip.)

## Remote zip and obstore (S3 mock)
- Old remote zip open = one ranged GET per member local header (538/cell):
  ~20 s/cell on the mock. The index cuts that to one tail GET (central dir,
  index and every `zarr.json`), so opening arrays needs no more round trips.
- obstore (Rust `object_store`) vs fsspec on a dir cell: open 28 vs 210-230 ms,
  small reads ~2x faster, full reads equal. Remote zip: 4 scalars 170 -> 38 ms.
- zarrs *does* engage on obstore-backed `ObjectStore`, but sets up a client per
  array (~85 ms each on the mock; full `bulk` 0.61 s vs 0.13 s with the Python
  pipeline), so bucket reads switch to zarr-python's pipeline
  (`fsutil.use_python_pipeline_for_remote`).
- The mock copies the whole object per range request (1 KiB range of a
  450 MB object = 32 ms vs 1 ms on a 0.5 MB object), so absolute remote-zip
  latency must come from the real-cloud run; the request count per read is now
  the same as for a dir store (1 metadata GET + data GETs).

## Cloud results (GCP, one run, 16 cells)
n4d-standard-16 (us-west1-c), US multi-region bucket, commit `3795fec`;
only parquet + zarr-compact-zip built (other Zarr writes ~10x slower).
-> `results/cloud/gcp-n4d-standard-16-20261215T063656Z/`
- Writes: Parquet emitter 9.7 s writer/cell, 3.1 ms/step main thread, stalls
  up to 1 s; zip (local staging + compaction + one PUT) 3.3 s writer,
  1.5 ms/step, 0.1 s stalls, +5.5-7.7 s compaction at cell end. Uncompacted
  Zarr straight to the bucket: 143 s/cell (1,137 objects, 158 ms PUT p50).
- Reads (median): Polars 2.2 fastest on 9/11; zip 1.1-1.7x behind on most
  (2.8x on tf_slice), ahead on monomer_mean and ragged_len, beats DuckDB on
  9/11 (all_scalars 0.68 vs 8.72 s), least memory on most queries.
- Zarr's local lead was Rust decoding (zarrs); bucket reads use Python
  decoding. tf_slice: 6.7 GB uncompressed / 36 MB stored -> ~5 KB chunks.
- fsspec beat obstore on 8/11 zip queries -> fsspec is the default again.
- Next: same-region bucket, `scale` phase (128 cells),
  `ZARR_ASYNC__CONCURRENCY=64`, compressed-size-aware chunking.

## Reads (128 cells, 57 GB/format)
- Zarr is 2.9-16.8x faster than DuckDB on wide-vector, ragged and
  point-in-time queries and uses 3-30x less memory; level on scalar time series.
- **Polars 2.2** is 2-5x faster than 1.38 on list columns and now beats DuckDB
  on tf_slice (11.2 vs 20.9 s), bulk_idx (3.0 vs 5.2 s), final_bulk and
  single_cell. monomer_mean rewritten as a pure streaming Polars plan
  (`int_ranges` + `explode` + `group_by`): 4.6 s / 1.4 GB vs 7.8 s / 6.3 GB
  for the NumPy-loop version (DuckDB 4.4 s / 0.6 GB). DuckDB still wins on
  all_scalars. -> `results/read_scaled_polars_*.jsonl`
- Open overhead: `xr.open_zarr` 0.2 s/cell; `LazyCell` / `open_experiment_fast`
  in `bench/zarr_reader.py` opens only needed arrays (~5 ms/cell for zip).

## Bugs found in existing vEcoli Parquet output
1. int->float truncation: dtype is fixed by a cell's first value, so
   `process_state__polypeptide_elongation__gtp_to_hydrolyze` is int64 and
   truncated in the gen-2 cell (0% non-integer vs 79% in gen 1);
2. a field that is `None` on the first step goes through the Polars fallback
   and is written as a fixed-size list with a null row that pyarrow cannot
   read; column order also differs between cells.

## Cloud
`cloud/` runs every phase (probe, write, compact, build, read, optional
128-cell scale) against `gs://` or `s3://` from a GCE/EC2 VM and produces
`results/cloud/<run>.tar.gz` with `summary.md` + JSONL. Tested end to end
against an S3 mock (moto) and once on GCP (above). Remote reads use
fsspec by default (`BENCH_REMOTE_IO=obstore` to compare; the runner does an
obstore pass too). See `cloud/README.md`.

Caveats: local SSD only so far, single machine (M4, 16 GB), page-cache
"cold" runs approximate (no root `purge`), 128-cell set built from APFS clones
of 16 real-data cells. zarrs only accelerates local directory stores.
