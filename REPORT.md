# Findings (summary)

The full report, with charts, is the shared doc "vEcoli simulation output
storage benchmark". This file has the short version plus the raw tables in
`results/`.

**Bottom line.** Move the wide, 2-D and ragged listeners (~95% of bytes) to
Zarr v3 (one sharded group per cell, read with zarr/Xarray using lazy openers);
keep scalars and run metadata in Parquet + DuckDB; fix two bugs in the current
ParquetEmitter now; validate object-count behaviour on GCS before switching.

- **Writes:** with the background writer included, Zarr (zarrs pipeline) is
  2.7 s/cell vs 5.7 s/cell for the Parquet emitter. Main-thread cost is the
  same (~0.7 ms/step). Sizes are equal. Zarr writes ~1,160 files/cell vs 10.
  Xarray's `to_zarr(append_dim=...)` is the slowest writer (6.2 s).
  -> `results/write_summary.md`
- **Reads (128 cells, 57 GB/format):** Zarr is 2.9-16.8x faster than DuckDB on
  wide-vector, ragged and point-in-time queries and uses 3-30x less memory.
  It is level on scalar time series and 25x slower reading every scalar
  column (one array per field; packing scalars into one array per dtype fixes
  it: 0.012 s vs DuckDB 0.062 s at 16 cells). Polars is 2-3.5x slower than
  DuckDB on list columns. -> `results/read_scaled.md`, `results/read_*.md`
- **Open overhead:** `xr.open_zarr` costs 0.2 s/cell and `zarr.open_consolidated`
  18 ms/cell; opening only the needed arrays (`bench/zarr_reader.py`
  `LazyCell`, `open_experiment_fast`) is 16x faster.
- **Bugs found in existing vEcoli Parquet output:**
  1. int->float truncation: dtype is fixed by a cell's first value, so
     `process_state__polypeptide_elongation__gtp_to_hydrolyze` is int64 and
     truncated in the gen-2 cell (0% non-integer vs 79% in gen 1);
  2. a field that is `None` on the first step goes through the Polars fallback
     and is written as a fixed-size list with a null row that pyarrow cannot
     read; column order also differs between cells.

Caveats: local SSD only (no GCS/S3), single machine (M4, 16 GB), page-cache
"cold" runs approximate (no root `purge`), 128-cell set built from APFS clones
of 16 real-data cells.
